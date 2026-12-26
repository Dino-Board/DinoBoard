#include "tm_rules.h"

#include <algorithm>
#include <array>

namespace board_ai::terraformingmars {

namespace {

inline std::size_t at(int i) noexcept { return static_cast<std::size_t>(i); }

bool has_own_res_card(const TMStateData& d, int player, TMResType res_type,
                      int min_res = 0, int exclude_card = -1) noexcept {
  for (int c = 0; c < kNumProjectCards; ++c) {
    if (c == exclude_card || d.played_by[at(c)] != player) continue;
    if (kCards[c].holds_res == TMResType::kResNone) continue;
    if (res_type != TMResType::kResNone && kCards[c].holds_res != res_type) continue;
    if (d.card_res[at(c)] >= min_res) return true;
  }
  return false;
}

bool can_remove_card_res(const TMStateData& d, int player, TMResType res_type,
                         int min_res = 1) noexcept {
  for (int c = 0; c < kNumProjectCards; ++c) {
    const int owner = d.played_by[at(c)];
    if (owner < 0 || c == 171) continue;  // #172 Pets animals may not be removed.
    if (kCards[c].holds_res != res_type) continue;
    if (d.card_res[at(c)] < min_res) continue;
    if (owner != player && has_protected_habitats(d, owner) &&
        (res_type == TMResType::kResAnimal || res_type == TMResType::kResMicrobe)) {
      continue;
    }
    return true;
  }
  return false;
}

void clear_draw_peek(TMState& st, int player) {
  auto& d = st.data;
  for (int i = 0; i < kMaxPeekCards; ++i) {
    d.draw_peek[at(player)][at(i)] = -1;
    tm_viz_reset_to_base(st, "draw_peek", {player, i});
  }
  d.draw_peek_count[at(player)] = 0;
}

void begin_card_mc_payment(TMState& st, int player, int card_id, int mc_cost) {
  st.data.active_used[at(card_id)] = 2;
  start_payment(st, player, mc_cost, false, false,
                PendingOp{PendingOpKind::kActivateCard, static_cast<std::int8_t>(player),
                          static_cast<std::int16_t>(card_id), 1, 0, 0});
}

void finish_card_mc_payment(TMState& st, int player, int card_id, std::mt19937_64& rng) {
  auto& d = st.data;
  d.active_used[at(card_id)] = 1;
  switch (card_id) {
    case 4: {  // #005 Search For Life
      const int revealed = draw_raw_card(st, rng);
      if (revealed >= 0) {
        if (kCards[revealed].tag_counts[kTagMicrobe] > 0) ++d.card_res[4];
        discard_card(st, revealed);
      }
      break;
    }
    case 75:  // #076 Space Mirrors
      add_prod(st, player, kStdEnergy, 1);
      break;
    case 122:  // #123 Industrial Center
      add_prod(st, player, kStdSteel, 1);
      break;
    case 198:  // #199 Restricted Area
      draw_cards_to_hand(st, player, 1, rng);
      break;
    case 201:  // #202 Underground Detonations
      add_prod(st, player, kStdHeat, 2);
      break;
    default:
      break;
  }
}

bool has_adj_opp_for_flooding(const TMStateData& d, int player, int ocean_hex, int opp) noexcept {
  if (opp == player || ocean_hex < 0 || ocean_hex >= kNumPlanetHexes) return false;
  const int mid = (d.map_id >= 0 && d.map_id < kNumMaps) ? static_cast<int>(d.map_id) : 0;
  for (int adj : kMaps[at(mid)][at(ocean_hex)].neighbors) {
    if (adj >= 0 && is_real_tile(static_cast<TMTileType>(d.hex_tile[at(adj)])) &&
        !is_ocean_tile(static_cast<TMTileType>(d.hex_tile[at(adj)])) &&
        d.hex_owner[at(adj)] == opp) {
      return true;
    }
  }
  return false;
}

}  // namespace

bool can_activate_card(const TMStateData& d, int player, int card_id) noexcept {
  if (player < 0 || player >= d.num_players || card_id < 0 || card_id >= kNumProjectCards) {
    return false;
  }
  if (d.played_by[at(card_id)] != player || !kCards[card_id].has_action ||
      d.active_used[at(card_id)] != 0) {
    return false;
  }
  const int draw_avail = static_cast<int>(d.deck_size) + static_cast<int>(d.discard_size);
  switch (card_id) {
    case 4:   return can_afford_mc_or_heat(d, player, 1) && draw_avail >= 1;
    case 5:   return draw_avail >= 1;
    case 6:   return d.res[at(player)][kStdEnergy] >= 1;
    case 11:  return can_afford_cost(d, player, 12, false, true);
    case 12:  return d.res[at(player)][kStdSteel] >= 1;
    case 13:  return d.res[at(player)][kStdEnergy] >= 1 && draw_avail >= 1;
    case 14:  return can_reduce_prod(d, player, kStdEnergy, 1);
    case 23:  return can_remove_card_res(d, player, TMResType::kResAnimal, 1);
    case 27:  return d.res[at(player)][kStdTitanium] >= 1;
    case 32:  return true;
    case 33:  return true;
    case 34:  return can_remove_card_res(d, player, TMResType::kResMicrobe, 1);
    case 48:
    case 51:
    case 53:
    case 71:  return true;
    case 68:  return d.res[at(player)][kStdPlant] >= 1 || d.res[at(player)][kStdSteel] >= 1;
    case 75:  return can_afford_mc_or_heat(d, player, 7);
    case 94:  return d.res[at(player)][kStdEnergy] >= 6;
    case 100:
    case 102:
    case 103: return d.res[at(player)][kStdEnergy] >= 4;
    case 109: return draw_avail >= 1;
    case 122: return can_afford_mc_or_heat(d, player, 7);
    case 132:
    case 133: return true;
    case 153: return d.res[at(player)][kStdHeat] >= 8;
    case 156: return true;
    case 176: return d.res[at(player)][kStdEnergy] >= 3;
    case 183: return true;
    case 186: return can_afford_cost(d, player, 8, true, false);
    case 193: return d.res[at(player)][kStdEnergy] >= 1;
    case 198: return can_afford_mc_or_heat(d, player, 2) && draw_avail >= 1;
    case 201: return can_afford_mc_or_heat(d, player, 10);
    case 207: return draw_avail >= 2;
    case 211: return true;  // #P39 Psychrophiles
    default:  return false;
  }
}

void activate_card(TMState& st, int player, int card_id, std::mt19937_64& rng) {
  auto& d = st.data;
  if (player < 0 || player >= d.num_players || card_id < 0 || card_id >= kNumProjectCards) return;
  if (d.active_used[at(card_id)] == 2) {
    finish_card_mc_payment(st, player, card_id, rng);
    return;
  }
  const auto p8 = static_cast<std::int8_t>(player);
  const auto c16 = static_cast<std::int16_t>(card_id);
  switch (card_id) {
    case 4:   begin_card_mc_payment(st, player, card_id, 1); break;   // #005 Search For Life
    case 75:  begin_card_mc_payment(st, player, card_id, 7); break;   // #076 Space Mirrors
    case 122: begin_card_mc_payment(st, player, card_id, 7); break;   // #123 Industrial Center
    case 198: begin_card_mc_payment(st, player, card_id, 2); break;   // #199 Restricted Area
    case 201: begin_card_mc_payment(st, player, card_id, 10); break;  // #202 Underground Detonations
    case 5:                                                           // #006 Inventors' Guild
    case 109:                                                         // #110 Business Network
      if (reveal_draw_peek(st, player, 1, rng) > 0) {
        st.push_op(PendingOp{PendingOpKind::kBuyOrKeepPeek, p8, c16, 1, 1, 0});
      }
      break;
    case 6: {  // #007 Martian Rails
      add_res(st, player, kStdEnergy, -1);
      int mars_cities = 0;
      for (int h = 0; h < kNumPlanetHexes; ++h) {
        if (is_city_tile(static_cast<TMTileType>(d.hex_tile[at(h)]))) ++mars_cities;
      }
      add_res(st, player, kStdMC, mars_cities);
      break;
    }
    case 11:  // #012 Water Import From Europa
      start_payment(st, player, 12, false, true,
                    PendingOp{PendingOpKind::kPlaceOcean, p8, c16, 0, 0, 0});
      break;
    case 12:  // #013 Space Elevator
      add_res(st, player, kStdSteel, -1);
      add_res(st, player, kStdMC, 5);
      break;
    case 13:  // #014 Development Center
      add_res(st, player, kStdEnergy, -1);
      draw_cards_to_hand(st, player, 1, rng);
      break;
    case 14:  // #015 Equatorial Magnetizer
      add_prod(st, player, kStdEnergy, -1);
      gain_tr(st, player, 1);
      break;
    case 23:  // #024 Predators
      st.push_op(PendingOp{PendingOpKind::kRemoveCardRes, p8, c16,
                           static_cast<std::int16_t>(TMResType::kResAnimal), 1,
                           op_flag::kMandatory});
      break;
    case 27:  // #028 Security Fleet
      add_res(st, player, kStdTitanium, -1);
      ++d.card_res[27];
      break;
    case 32:  // #033 Regolith Eaters
      if (d.card_res[32] >= 2) {
        st.push_op(PendingOp{PendingOpKind::kChooseBranch, p8, c16, 0, 0, op_flag::kMandatory});
      } else {
        ++d.card_res[32];
      }
      break;
    case 33:  // #034 GHG Producing Bacteria
      if (d.card_res[33] >= 2) {
        st.push_op(PendingOp{PendingOpKind::kChooseBranch, p8, c16, 0, 0, op_flag::kMandatory});
      } else {
        ++d.card_res[33];
      }
      break;
    case 34:  // #035 Ants
      st.push_op(PendingOp{PendingOpKind::kRemoveCardRes, p8, c16,
                           static_cast<std::int16_t>(TMResType::kResMicrobe), 1,
                           op_flag::kMandatory});
      break;
    case 48:   // #049 Tardigrades
    case 51:   // #052 Fish
    case 53:   // #054 Small Animals
    case 71:   // #072 Birds
    case 183:  // #184 Livestock
      ++d.card_res[at(card_id)];
      break;
    case 68:  // #069 Electro Catapult
      if (d.res[at(player)][kStdPlant] >= 1 && d.res[at(player)][kStdSteel] >= 1) {
        st.push_op(PendingOp{PendingOpKind::kChooseBranch, p8, c16, 0, 0, op_flag::kMandatory});
      } else if (d.res[at(player)][kStdPlant] >= 1) {
        add_res(st, player, kStdPlant, -1);
        add_res(st, player, kStdMC, 7);
      } else if (d.res[at(player)][kStdSteel] >= 1) {
        add_res(st, player, kStdSteel, -1);
        add_res(st, player, kStdMC, 7);
      }
      break;
    case 94:  // #095 Physics Complex
      add_res(st, player, kStdEnergy, -6);
      ++d.card_res[94];
      break;
    case 100:  // #101 Ironworks
      add_res(st, player, kStdEnergy, -4);
      add_res(st, player, kStdSteel, 1);
      increase_oxy(st, player, 1);
      break;
    case 102:  // #103 Steelworks
      add_res(st, player, kStdEnergy, -4);
      add_res(st, player, kStdSteel, 2);
      increase_oxy(st, player, 1);
      break;
    case 103:  // #104 Ore Processor
      add_res(st, player, kStdEnergy, -4);
      add_res(st, player, kStdTitanium, 1);
      increase_oxy(st, player, 1);
      break;
    case 132:  // #133 Symbiotic Fungus
      if (has_own_res_card(d, player, TMResType::kResMicrobe)) {
        st.push_op(PendingOp{PendingOpKind::kAddCardRes, p8, c16,
                             static_cast<std::int16_t>(TMResType::kResMicrobe), 1,
                             op_flag::kMandatory});
      }
      break;
    case 133:  // #134 Extreme-Cold Fungus
      if (has_own_res_card(d, player, TMResType::kResMicrobe, 0, 133)) {
        st.push_op(PendingOp{PendingOpKind::kChooseBranch, p8, c16, 0, 0, op_flag::kMandatory});
      } else {
        add_res(st, player, kStdPlant, 1);
      }
      break;
    case 153:  // #154 Caretaker Contract
      add_res(st, player, kStdHeat, -8);
      gain_tr(st, player, 1);
      break;
    case 156:  // #157 Nitrite Reducing Bacteria
      if (d.card_res[156] >= 3) {
        st.push_op(PendingOp{PendingOpKind::kChooseBranch, p8, c16, 0, 0, op_flag::kMandatory});
      } else {
        ++d.card_res[156];
      }
      break;
    case 176:  // #177 Water Splitting Plant
      add_res(st, player, kStdEnergy, -3);
      increase_oxy(st, player, 1);
      break;
    case 186:  // #187 Aquifer Pumping
      start_payment(st, player, 8, true, false,
                    PendingOp{PendingOpKind::kPlaceOcean, p8, c16, 0, 0, 0});
      break;
    case 193:  // #194 Power Infrastructure
      if (d.res[at(player)][kStdEnergy] > 0) {
        st.push_op(PendingOp{PendingOpKind::kSelectAmount, p8, c16, 1,
                             d.res[at(player)][kStdEnergy], op_flag::kMandatory});
      }
      break;
    case 207:  // #208 AI Central
      draw_cards_to_hand(st, player, 2, rng);
      break;
    case 211:  // #P39 Psychrophiles
      ++d.card_res[211];
      break;
    default:
      break;
  }
}

void legal_actions_pending(const TMState& st, const PendingOp& op,
                           std::vector<ActionId>& out) {
  const auto& d = st.data;
  const int p = op.player;
  if (p < 0 || p >= d.num_players) return;

  switch (op.kind) {
    case PendingOpKind::kOppDeltaProd:
      for (int q = 0; q < d.num_players; ++q) {
        if (can_reduce_prod(d, q, op.param0, -op.param1)) {
          out.push_back(kActTargetPlayerBase + q);
        }
      }
      break;
    case PendingOpKind::kOppDeltaRes:
      for (int q = 0; q < d.num_players; ++q) {
        if (q != p && d.res[at(q)][at(op.param0)] > 0 &&
            (op.param0 != kStdPlant || !has_protected_habitats(d, q))) {
          out.push_back(kActTargetPlayerBase + q);
        }
      }
      if (!out.empty()) out.push_back(kActDecline);
      break;
    case PendingOpKind::kStealRes: {  // #124 Hired Raiders
      const int opp = 1 - p;
      if (d.res[at(opp)][kStdSteel] > 0) out.push_back(kActBranchBase + 0);
      if (d.res[at(opp)][kStdMC] > 0) out.push_back(kActBranchBase + 1);
      if (!out.empty()) out.push_back(kActDecline);
      break;
    }
    case PendingOpKind::kFloodingPenalty: {  // #188 Flooding
      const int ocean_hex = op.param1 - 1;
      for (int q = 0; q < d.num_players; ++q) {
        if (has_adj_opp_for_flooding(d, p, ocean_hex, q)) {
          out.push_back(kActTargetPlayerBase + q);
        }
      }
      if (!out.empty()) out.push_back(kActDecline);
      break;
    }
    case PendingOpKind::kAddCardRes: {
      const auto req_type = static_cast<TMResType>(op.param0);
      const int min_res = (op.param0 == 0 || op.card_id == 148) ? 1 : 0;
      const int excl = (op.card_id == 133) ? 133 : -1;
      for (int c = 0; c < kNumProjectCards; ++c) {
        if (c == excl || d.played_by[at(c)] != p) continue;
        if (kCards[c].holds_res == TMResType::kResNone) continue;
        if (op.param0 != 0 && kCards[c].holds_res != req_type) continue;
        if (d.card_res[at(c)] >= min_res) out.push_back(kActTargetCardBase + c);
      }
      break;
    }
    case PendingOpKind::kRemoveCardRes: {
      const auto req_type = static_cast<TMResType>(op.param0);
      for (int c = 0; c < kNumProjectCards; ++c) {
        const int owner = d.played_by[at(c)];
        if (owner < 0 || c == 171) continue;
        if (kCards[c].holds_res != req_type || d.card_res[at(c)] < 1) continue;
        if (owner != p && has_protected_habitats(d, owner) &&
            (req_type == TMResType::kResAnimal || req_type == TMResType::kResMicrobe)) {
          continue;
        }
        out.push_back(kActTargetCardBase + c);
      }
      if (!out.empty() && !(op.flags & op_flag::kMandatory)) out.push_back(kActDecline);
      break;
    }
    case PendingOpKind::kDiscardHand:
      if (d.hand_count[at(p)] > 0) {
        if (!(op.flags & op_flag::kMandatory)) out.push_back(kActDecline);
        for (int c = 0; c < kNumProjectCards; ++c) {
          if (d.hand[at(p)][at(c)] != 0) out.push_back(kActDiscardCardBase + c);
        }
      }
      break;
    case PendingOpKind::kBuyOrKeepPeek: {
      const int cnt = static_cast<int>(d.draw_peek_count[at(p)]);
      if (op.param1 == 1) {
        if (cnt > 0 && d.draw_peek[at(p)][0] >= 0) {
          out.push_back(kActDecline);
          if (can_afford_mc_or_heat(d, p, 3)) {
            out.push_back(kActAcquireCardBase + d.draw_peek[at(p)][0]);
          }
        }
      } else {
        for (int i = 0; i < cnt && i < kMaxPeekCards; ++i) {
          if (d.draw_peek[at(p)][at(i)] >= 0) {
            out.push_back(kActAcquireCardBase + d.draw_peek[at(p)][at(i)]);
          }
        }
      }
      break;
    }
    case PendingOpKind::kChooseBranch:
      if (op.card_id == -1 && op.param0 == 14) {  // Robinson Industries lowest prod
        int min_p = static_cast<int>(d.prod[at(p)][0]);
        for (int r = 1; r < kNumStdRes; ++r) {
          min_p = std::min(min_p, static_cast<int>(d.prod[at(p)][at(r)]));
        }
        for (int r = 0; r < kNumStdRes; ++r) {
          if (static_cast<int>(d.prod[at(p)][at(r)]) == min_p) {
            out.push_back(kActBranchBase + r);
          }
        }
        break;
      }
      if (op.card_id == -1 && op.param0 == 17) {  // Vitor free award
        if (d.awards_funded_count < kMaxAwardsFunded) {
          for (int aw = 0; aw < kAwardsCount; ++aw) {
            if (d.award_funded_by[at(aw)] < 0) out.push_back(kActAwardBase + aw);
          }
        }
        break;
      }
      switch (op.card_id) {
        case 18:  // #019 Imported Hydrogen
          out.push_back(kActBranchBase + 0);
          if (has_own_res_card(d, p, TMResType::kResMicrobe)) out.push_back(kActBranchBase + 1);
          if (has_own_res_card(d, p, TMResType::kResAnimal)) out.push_back(kActBranchBase + 2);
          break;
        case 49:  // #050 Virus
          if (can_remove_card_res(d, p, TMResType::kResAnimal, 1)) out.push_back(kActBranchBase + 0);
          for (int q = 0; q < d.num_players; ++q) {
            if (q != p && !has_protected_habitats(d, q) && d.res[at(q)][kStdPlant] > 0) {
              out.push_back(kActTargetPlayerBase + q);
            }
          }
          if (!out.empty()) out.push_back(kActDecline);
          break;
        case 114:  // #115 Artificial Photosynthesis
          out.push_back(kActBranchBase + 0);
          out.push_back(kActBranchBase + 1);
          break;
        case 120: {  // #121 Sabotage
          const int opp = 1 - p;
          if (d.res[at(opp)][kStdTitanium] > 0) out.push_back(kActBranchBase + 0);
          if (d.res[at(opp)][kStdSteel] > 0) out.push_back(kActBranchBase + 1);
          if (d.res[at(opp)][kStdMC] > 0) out.push_back(kActBranchBase + 2);
          if (!out.empty()) out.push_back(kActDecline);
          break;
        }
        case 142:  // #143 Large Convoy
        case 189:  // #190 Local Heat Trapping
          out.push_back(kActBranchBase + 0);
          if (has_own_res_card(d, p, TMResType::kResAnimal)) out.push_back(kActBranchBase + 1);
          break;
        case 32:   // #033 Regolith Eaters
          if (d.card_res[32] >= 2) out.push_back(kActBranchBase + 0);
          out.push_back(kActBranchBase + 1);
          break;
        case 33:   // #034 GHG Producing Bacteria
          if (d.card_res[33] >= 2) out.push_back(kActBranchBase + 0);
          out.push_back(kActBranchBase + 1);
          break;
        case 156:  // #157 Nitrite Reducing Bacteria
          if (d.card_res[156] >= 3) out.push_back(kActBranchBase + 0);
          out.push_back(kActBranchBase + 1);
          break;
        case 68:   // #069 Electro Catapult
          if (d.res[at(p)][kStdPlant] >= 1) out.push_back(kActBranchBase + 0);
          if (d.res[at(p)][kStdSteel] >= 1) out.push_back(kActBranchBase + 1);
          break;
        case 133:  // #134 Extreme-Cold Fungus
          out.push_back(kActBranchBase + 0);
          if (has_own_res_card(d, p, TMResType::kResMicrobe, 0, 133)) {
            out.push_back(kActBranchBase + 1);
          }
          break;
        default:
          break;
      }
      break;
    case PendingOpKind::kSelectAmount: {
      const int lo = std::max(1, static_cast<int>(op.param0));
      const int hi = std::min<int>(op.param1, kMaxSelectAmount);
      for (int a = lo; a <= hi; ++a) out.push_back(kActSelectAmountBase + a);
      break;
    }
    case PendingOpKind::kCopyBuildingProd:
      if (d.corp_of[at(p)] == 6) out.push_back(kActCorpBase + 6);    // Mining Guild
      if (d.corp_of[at(p)] == 15) out.push_back(kActCorpBase + 15);  // Cheung Shing MARS
      for (int i = 0; i < d.played_prelude_count[at(p)]; ++i) {
        const int pid = d.played_preludes[at(p)][at(i)];
        if (is_robotic_workforce_prelude_target(d, p, pid)) out.push_back(kActPreludeBase + pid);
      }
      for (int c = 0; c < kNumProjectCards; ++c) {
        if (is_robotic_workforce_target(d, p, c)) out.push_back(kActTargetCardBase + c);
      }
      break;
    case PendingOpKind::kViralEnhancersTrigger:
      out.push_back(kActBranchBase + 0);
      out.push_back(kActBranchBase + 1);
      break;
    case PendingOpKind::kOlympusConfTrigger:
      out.push_back(kActBranchBase + 0);
      if (d.card_res[184] >= 1 &&
          static_cast<int>(d.deck_size) + static_cast<int>(d.discard_size) >= 1) {
        out.push_back(kActBranchBase + 1);
      }
      break;
    case PendingOpKind::kValleyTrustPick:
      for (int i = 0; i < kMaxPreludePeek; ++i) {
        if (d.prelude_peek[at(p)][at(i)] >= 0) {
          out.push_back(kActPreludeBase + d.prelude_peek[at(p)][at(i)]);
        }
      }
      break;
    case PendingOpKind::kPlayPrelude:
      if (op.param0 == 2) {  // P10 Ecology Experts / P11 Eccentric Sponsor project card play
        for (int c = 0; c < kNumProjectCards; ++c) {
          if (d.hand[at(p)][at(c)] != 0 && check_card_req(d, p, c) && can_afford_card(st, p, c)) {
            out.push_back(kActPlayCardBase + c);
          }
        }
      }
      break;
    default:
      break;
  }
}

bool apply_pending_action(TMState& st, const PendingOp& op, ActionId action,
                          std::mt19937_64& rng) {
  auto& d = st.data;
  const int p = op.player;
  const auto p8 = static_cast<std::int8_t>(p);
  switch (op.kind) {
    case PendingOpKind::kOppDeltaProd:
      st.pop_op();
      add_prod(st, action - kActTargetPlayerBase, op.param0, op.param1);
      return true;
    case PendingOpKind::kOppDeltaRes:
      st.pop_op();
      if (action != kActDecline) {
        add_res(st, action - kActTargetPlayerBase, op.param0, op.param1);
      }
      return true;
    case PendingOpKind::kStealRes: {
      st.pop_op();
      const int opp = 1 - p;
      if (action == kActBranchBase + 0) {
        const int amt = std::min<int>(2, d.res[at(opp)][kStdSteel]);
        add_res(st, opp, kStdSteel, -amt);
        add_res(st, p, kStdSteel, amt);
      } else if (action == kActBranchBase + 1) {
        const int amt = std::min<int>(3, d.res[at(opp)][kStdMC]);
        add_res(st, opp, kStdMC, -amt);
        add_res(st, p, kStdMC, amt);
      }
      return true;
    }
    case PendingOpKind::kFloodingPenalty:
      st.pop_op();
      if (action != kActDecline) {
        add_res(st, action - kActTargetPlayerBase, kStdMC, -op.param0);
      }
      return true;
    case PendingOpKind::kAddCardRes:
      st.pop_op();
      if (action != kActDecline) {
        const int tc = action - kActTargetCardBase;
        d.card_res[at(tc)] = static_cast<std::int16_t>(d.card_res[at(tc)] + op.param1);
      }
      return true;
    case PendingOpKind::kRemoveCardRes:
      st.pop_op();
      if (action != kActDecline) {
        const int tc = action - kActTargetCardBase;
        const int taken = std::min<int>(op.param1, d.card_res[at(tc)]);
        d.card_res[at(tc)] = static_cast<std::int16_t>(d.card_res[at(tc)] - taken);
        if (op.card_id == 23 || op.card_id == 34) ++d.card_res[at(op.card_id)];
      }
      return true;
    case PendingOpKind::kDiscardHand:
      st.pop_op();
      if (action != kActDecline && action != kActDone) {
        discard_from_hand(st, p, action - kActDiscardCardBase);
        if (op.param1 > 0) draw_cards_to_hand(st, p, op.param1, rng);
      }
      return true;
    case PendingOpKind::kBuyOrKeepPeek:
      if (op.param1 == 1) {
        const int cid = d.draw_peek[at(p)][0];
        clear_draw_peek(st, p);
        st.pop_op();
        if (action == kActDecline) {
          if (cid >= 0) discard_card(st, cid);
        } else {
          add_card_to_hand(st, p, cid);
          start_payment(st, p, 3, false, false,
                        PendingOp{PendingOpKind::kNone, p8, -1, 0, 0, 0});
        }
        return true;
      } else {
        const int cid = action - kActAcquireCardBase;
        add_card_to_hand(st, p, cid);
        std::array<std::int16_t, kMaxPeekCards> rem{-1, -1, -1, -1};
        int n = 0;
        for (int i = 0; i < d.draw_peek_count[at(p)] && i < kMaxPeekCards; ++i) {
          const int x = d.draw_peek[at(p)][at(i)];
          if (x >= 0 && x != cid) rem[at(n++)] = static_cast<std::int16_t>(x);
        }
        d.draw_peek[at(p)] = rem;
        d.draw_peek_count[at(p)] = static_cast<std::int8_t>(n);
        for (int i = 0; i < kMaxPeekCards; ++i) {
          tm_viz_reset_to_base(st, "draw_peek", {p, i});
          if (rem[at(i)] >= 0) tm_viz_reveal_slot_to(st, "draw_peek", {p, i}, p);
        }
        const int left_keep = --d.op_param0[at(d.op_top - 1)];
        if (left_keep <= 0 || n <= 0) {
          for (int i = 0; i < n; ++i) discard_card(st, rem[at(i)]);
          clear_draw_peek(st, p);
          st.pop_op();
        }
        return true;
      }
    case PendingOpKind::kChooseBranch: {
      st.pop_op();
      if (op.card_id == -1 && op.param0 == 14) {  // Robinson Industries
        add_prod(st, p, action - kActBranchBase, 1);
        return true;
      }
      if (op.card_id == -1 && op.param0 == 17) {  // Vitor free award
        fund_award_free(st, p, action - kActAwardBase);
        return true;
      }
      const int b = action - kActBranchBase;
      switch (op.card_id) {
        case 18:
          if (b == 0) add_res(st, p, kStdPlant, 3);
          else if (b == 1)
            st.push_op(PendingOp{PendingOpKind::kAddCardRes, p8, 18,
                                 static_cast<std::int16_t>(TMResType::kResMicrobe), 3,
                                 op_flag::kMandatory});
          else if (b == 2)
            st.push_op(PendingOp{PendingOpKind::kAddCardRes, p8, 18,
                                 static_cast<std::int16_t>(TMResType::kResAnimal), 2,
                                 op_flag::kMandatory});
          break;
        case 49:
          if (action == kActBranchBase + 0)
            st.push_op(PendingOp{PendingOpKind::kRemoveCardRes, p8, 49,
                                 static_cast<std::int16_t>(TMResType::kResAnimal), 2,
                                 op_flag::kMandatory});
          else if (action >= kActTargetPlayerBase && action < kActSelectAmountBase)
            add_res(st, action - kActTargetPlayerBase, kStdPlant, -5);
          break;
        case 114:
          add_prod(st, p, b == 0 ? kStdPlant : kStdEnergy, b == 0 ? 1 : 2);
          break;
        case 120:
          if (b == 0) add_res(st, 1 - p, kStdTitanium, -3);
          else if (b == 1) add_res(st, 1 - p, kStdSteel, -4);
          else if (b == 2) add_res(st, 1 - p, kStdMC, -7);
          break;
        case 142:
          if (b == 0) add_res(st, p, kStdPlant, 5);
          else st.push_op(PendingOp{PendingOpKind::kAddCardRes, p8, 142,
                                    static_cast<std::int16_t>(TMResType::kResAnimal), 4,
                                    op_flag::kMandatory});
          break;
        case 189:
          if (b == 0) add_res(st, p, kStdPlant, 4);
          else st.push_op(PendingOp{PendingOpKind::kAddCardRes, p8, 189,
                                    static_cast<std::int16_t>(TMResType::kResAnimal), 2,
                                    op_flag::kMandatory});
          break;
        case 32:
          if (b == 0) { d.card_res[32] -= 2; increase_oxy(st, p, 1); }
          else ++d.card_res[32];
          break;
        case 33:
          if (b == 0) { d.card_res[33] -= 2; increase_temp(st, p, 1); }
          else ++d.card_res[33];
          break;
        case 156:
          if (b == 0) { d.card_res[156] -= 3; gain_tr(st, p, 1); }
          else ++d.card_res[156];
          break;
        case 68:
          add_res(st, p, b == 0 ? kStdPlant : kStdSteel, -1);
          add_res(st, p, kStdMC, 7);
          break;
        case 133:
          if (b == 0) add_res(st, p, kStdPlant, 1);
          else st.push_op(PendingOp{PendingOpKind::kAddCardRes, p8, 133,
                                    static_cast<std::int16_t>(TMResType::kResMicrobe), 2,
                                    op_flag::kMandatory});
          break;
        default: break;
      }
      return true;
    }
    case PendingOpKind::kSelectAmount: {
      st.pop_op();
      const int amt = action - kActSelectAmountBase;
      if (op.card_id == 151) {
        add_prod(st, p, kStdHeat, -amt);
        add_prod(st, p, kStdMC, amt);
      } else if (op.card_id == 193) {
        add_res(st, p, kStdEnergy, -amt);
        add_res(st, p, kStdMC, amt);
      }
      return true;
    }
    case PendingOpKind::kCopyBuildingProd:
      st.pop_op();
      if (action >= kActCorpBase && action < kActPreludeBase) {
        const int corp = action - kActCorpBase;
        if (corp == 6 && d.corp_of[at(p)] == 6) {
          add_prod(st, p, kStdSteel, 1);
        } else if (corp == 15 && d.corp_of[at(p)] == 15) {
          add_prod(st, p, kStdMC, 3);
        }
      } else if (action >= kActPreludeBase && action < kActAcquireCardBase) {
        apply_robotic_workforce_copy_prelude(st, p, action - kActPreludeBase);
      } else {
        apply_robotic_workforce_copy(st, p, action - kActTargetCardBase);
      }
      return true;
    case PendingOpKind::kViralEnhancersTrigger:
      st.pop_op();
      if (action == kActBranchBase + 0) add_res(st, p, kStdPlant, 1);
      else if (op.card_id >= 0 && op.card_id < kNumProjectCards) ++d.card_res[at(op.card_id)];
      return true;
    case PendingOpKind::kOlympusConfTrigger:
      st.pop_op();
      if (action == kActBranchBase + 0) {
        ++d.card_res[184];
      } else {
        if (d.card_res[184] > 0) --d.card_res[184];
        draw_cards_to_hand(st, p, 1, rng);
      }
      return true;
    case PendingOpKind::kValleyTrustPick: {
      st.pop_op();
      const int pid = action - kActPreludeBase;
      for (int i = 0; i < kMaxPreludePeek; ++i) {
        d.prelude_peek[at(p)][at(i)] = -1;
        tm_viz_reset_to_base(st, "prelude_peek", {p, i});
      }
      st.push_op(PendingOp{PendingOpKind::kPlayPrelude, p8, static_cast<std::int16_t>(pid), 0, 0,
                           0});
      return true;
    }
    case PendingOpKind::kPlayPrelude:
      if (op.param0 == 2) {
        st.pop_op();
        const int cid = action - kActPlayCardBase;
        const int net =
            std::max(0, static_cast<int>(kCards[cid].cost) - compute_card_discount(d, p, cid));
        const bool allow_microbe = kCards[cid].tag_counts[kTagPlant] > 0 &&
                                   is_card_in_play(d, p, 211) && d.card_res[211] > 0;
        const PendingOp next_op{PendingOpKind::kPlayCard, p8, static_cast<std::int16_t>(cid), 0, 0,
                                0};
        start_payment(st, p, net, kCards[cid].tag_counts[kTagBuilding] > 0,
                      kCards[cid].tag_counts[kTagSpace] > 0, next_op, allow_microbe,
                      cid == 189 ? 5 : 0);
        return true;
      }
      return false;
    default:
      return false;
  }
}

}  // namespace board_ai::terraformingmars
