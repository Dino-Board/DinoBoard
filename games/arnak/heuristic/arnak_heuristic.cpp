#include "games/arnak/heuristic/arnak_heuristic.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <random>
#include <vector>

#include "games/arnak/arnak_data.h"
#include "games/arnak/arnak_state.h"

namespace board_ai::arnak {
namespace {

inline std::size_t at(int idx) { return static_cast<std::size_t>(idx); }

double resource_vec_value(const ResourceVec& v, int round) {
  // Approximate resource values in VP-equivalents; Compass/Coins gain extra utility early.
  const double early = (round <= 2) ? 1.15 : 0.90;
  return 0.55 * early * v[0]   // Coin
       + 0.75 * early * v[1]   // Compass
       + 1.05 * v[2]           // Tablet
       + 1.35 * v[3]           // Arrowhead
       + 1.75 * v[4];          // Jewel
}

double travel_vec_cost_est(const TravelVec& tv) {
  return 0.6 * tv[0] + 1.1 * tv[1] + 1.1 * tv[2] + 1.8 * tv[3];
}

double research_effect_value(ResearchNodeEffect eff, const ResourceVec& res, int round,
                             int owned_assistants, bool has_exilable) {
  const int rounds_left = std::max(1, kNumRounds - round);
  double val = resource_vec_value(res, round);
  switch (eff) {
    case ResearchNodeEffect::kNone: break;
    case ResearchNodeEffect::kGainResources: break;
    case ResearchNodeEffect::kDrawCard: val += 2.6; break;
    case ResearchNodeEffect::kExileCard: val += (has_exilable ? 3.2 : 0.5); break;
    case ResearchNodeEffect::kRecruitSilverAssistant:
      val += (owned_assistants < 2 ? 4.5 + 0.8 * rounds_left : 2.5);
      break;
    case ResearchNodeEffect::kUpgradeAssistant: val += 3.2 + 0.5 * rounds_left; break;
    case ResearchNodeEffect::kRefreshAssistant: val += 2.4; break;
    case ResearchNodeEffect::kRescueAssistant: val += 4.0 + 0.7 * rounds_left; break;
    case ResearchNodeEffect::kFreeArtifact: val += 6.5; break;
    case ResearchNodeEffect::kFreeOvercomeGuardian: val += 6.0; break;
    case ResearchNodeEffect::kGainFearCard: val -= 1.4; break;
    case ResearchNodeEffect::kLostTempleBonusStack: val += 3.5; break;
  }
  return val;
}

double boon_value(GuardianBoon boon) {
  switch (boon) {
    case GuardianBoon::kTravelPlane: return 2.2;
    case GuardianBoon::kTravelCar:
    case GuardianBoon::kTravelBoat: return 1.6;
    case GuardianBoon::kFreeExile: return 2.5;
    case GuardianBoon::kFreeDraw: return 2.4;
    case GuardianBoon::kFreeUpgrade: return 2.2;
  }
  return 1.5;
}

double assistant_side_value(const AssistantSideSpec& side, int round) {
  double val = resource_vec_value(side.res_gain, round) - 0.55 * side.coin_cost;
  switch (side.effect) {
    case AssistantEffect::kUpgradeResource: val += 2.6; break;
    case AssistantEffect::kGainResources: val += 1.2; break;
    case AssistantEffect::kBootToArrowhead: val += 1.5; break;
    case AssistantEffect::kCoinToArrowOrJewel: val += 2.5; break;
    case AssistantEffect::kExileCard: val += 2.8; break;
    case AssistantEffect::kLootOrDraw: val += 2.6; break;
    case AssistantEffect::kResOrTravel: val += 2.3; break;
    case AssistantEffect::kBuyDiscount: val += 2.0 + 0.6 * side.buy_discount; break;
  }
  return val;
}

double card_play_priority(const CardDesignSpec& spec, const ArnakStateData& d, int me) {
  double score = 0.0;
  if (spec.has_free_effect) score += 3.8;  // Free action: high tempo!
  switch (spec.kind) {
    case CardKind::kBasic:
      // Funding / Exploration give coins, compass, or draw.
      score += (d.round <= 2) ? 3.2 : 2.6;
      break;
    case CardKind::kFear:
      score -= 2.0;  // Fear is normally only played/used for boot travel, not primary.
      break;
    case CardKind::kItem:
      score += 3.8 + (spec.exiles_self_on_play ? 1.8 : 0.4) + (d.round <= 2 ? 0.6 : 0.2);
      break;
    case CardKind::kArtifact:
      // Playing an Artifact from hand costs 1 Tablet but triggers strong effects.
      score += 4.8 + (spec.exiles_self_on_play ? 1.5 : 0.5);
      if (d.resources[at(me)][static_cast<int>(Resource::kTablet)] <= 0) score -= 2.0;
      break;
  }
  return score;
}

double card_keep_value(const CardDesignSpec& spec, int round) {
  if (spec.kind == CardKind::kFear) return -6.0;
  if (spec.kind == CardKind::kBasic) return (round <= 2) ? 0.5 : 0.0;
  double travel_sum = spec.travel[0] + 1.5 * (spec.travel[1] + spec.travel[2]) + 2.5 * spec.travel[3];
  return 2.0 + 1.8 * spec.vp + 0.4 * travel_sum + (spec.has_free_effect ? 1.2 : 0.0);
}

bool player_has_exilable_junk(const ArnakStateData& d, int me) {
  if (d.temple_id == static_cast<int>(TempleId::kSnake) && d.fear_tiles[at(me)] > 0) return true;
  for (int i = 0; i < d.hand_count[at(me)]; ++i) {
    int inst = d.hand[at(me)][at(i)];
    if (inst >= 0 && inst < kNumCardInstances) {
      auto k = card_instance_spec(inst).kind;
      if (k == CardKind::kFear || k == CardKind::kBasic) return true;
    }
  }
  for (int i = 0; i < d.play_area_count[at(me)]; ++i) {
    int inst = d.play_area[at(me)][at(i)];
    if (inst >= 0 && inst < kNumCardInstances) {
      auto k = card_instance_spec(inst).kind;
      if (k == CardKind::kFear || k == CardKind::kBasic) return true;
    }
  }
  return false;
}

double site_tile_reward(int site_id, const ArnakStateData& d, int round) {
  const auto& slots = board_site_slots();
  const auto& slot = slots[at(site_id)];
  if (d.site_discovered[at(site_id)] == 0) {
    // Undiscovered site: grants 1 idol (L1) or 2 idols (L2) + tile reveal!
    double base = (slot.tier == 1) ? 7.5 : 10.5;
    if (round <= 2) base += 2.0;
    if (d.temple_id == static_cast<int>(TempleId::kSnake) && d.supply_idols[at(d.current_player)] == 0) {
      base += 6.5;  // Urgently need supply idol for Snake Row 3->4 bridge!
    }
    return base - 0.45 * slot.discover_compass_cost;
  }
  int tile_id = d.site_tile[at(site_id)];
  const SiteTileSpec* tile = nullptr;
  if (slot.tier == 0 && tile_id >= 0 && tile_id < kNumCampsites) {
    tile = &campsite_specs()[at(tile_id)];
  } else if (slot.tier == 1 && tile_id >= 0 && tile_id < kNumL1SiteTiles) {
    tile = &l1_site_tiles()[at(tile_id)];
  } else if (slot.tier == 2 && tile_id >= 0 && tile_id < kNumL2SiteTiles) {
    tile = &l2_site_tiles()[at(tile_id)];
  }
  if (!tile) return 2.5;
  double val = 2.0 + resource_vec_value(tile->res_gain, round) + 2.2 * tile->draw_cards
             - 1.5 * tile->gain_fear + (tile->pay_card_for_jewel ? 1.8 : 0.0)
             + (tile->or_buy_item_disc1 ? 3.2 : 0.0);
  if (d.site_guardian[at(site_id)] >= 0) {
    // Occupying a guarded site without overcoming risks -1 VP fear unless overcome/War Mask.
    val -= (d.war_mask_active[at(d.current_player)] ? 0.2 : 0.8);
  }
  return val;
}

double score_research_action(const ArnakStateData& d, int me, bool is_note, int to_node,
                             bool has_junk) {
  const auto temple = static_cast<TempleId>(d.temple_id);
  const auto& track = temple_track(temple);
  if (to_node < 0 || to_node >= track.num_nodes) return 0.0;

  const int from_node = is_note ? d.note_node[at(me)] : d.mag_node[at(me)];
  const auto& cur = track.nodes[at(from_node)];
  const auto& dst = track.nodes[at(to_node)];

  double score = 0.0;
  if (!is_note) {
    int vp_delta = dst.mag_vp - cur.mag_vp;
    if (dst.row == 8 && d.lost_temple_rank[at(me)] == 0) {
      int taken = (d.lost_temple_rank[0] > 0 ? 1 : 0) + (d.lost_temple_rank[1] > 0 ? 1 : 0);
      vp_delta += track.lost_temple_rank_vp[at(std::min(taken, 3))];
      int opp = 1 - me;
      int opp_mag_row = track.nodes[at(d.mag_node[at(opp)])].row;
      if (opp_mag_row >= 6) score += 5.0;  // Race urgency for 23 vs 21 VP!
    }
    score += 1.45 * vp_delta;
    score += research_effect_value(dst.mag_effect, dst.mag_res_gain, d.round,
                                   d.player_assistant_count[at(me)], has_junk);
    // Node public research bonus tile race
    if (d.node_bonus_count[at(to_node)] > 0) {
      score += 3.5;
      int opp = 1 - me;
      if (track.nodes[at(d.mag_node[at(opp)])].row >= dst.row - 1) score += 1.5;
    }
    if (dst.shared_row_bonus_choice) score += 2.8;
    score += 2.5;  // Inherent priority for advancing magnifying glass
  } else {
    int vp_delta = dst.note_vp - cur.note_vp;
    score += 1.35 * vp_delta;
    score += research_effect_value(dst.note_effect, dst.note_res_gain, d.round,
                                   d.player_assistant_count[at(me)], has_junk);
    score += 2.2;  // Recruiting/upgrading assistants via notebook
  }

  // Subtract edge cost lightly
  for (int e = 0; e < track.num_edges; ++e) {
    const auto& edge = track.edges[at(e)];
    if (edge.from_node == from_node && edge.to_node == to_node) {
      score -= 0.45 * resource_vec_value(edge.res_cost, d.round);
      score -= 1.4 * edge.gain_fear;
      if (edge.sacrifice_supply_idol) {
        // Snake Row 3->4 bridge: losing 3 VP idol is worth it for rescue assistant + Lost Temple path!
        score += 3.5;
      }
      break;
    }
  }
  return score;
}

double score_action(const ArnakStateData& d, ActionId action) {
  const int me = d.current_player;
  const int sub = d.sub_phase;
  const auto temple = static_cast<TempleId>(d.temple_id);
  const auto& track = temple_track(temple);
  const bool has_junk = player_has_exilable_junk(d, me);
  const int mag_row = track.nodes[at(d.mag_node[at(me)])].row;

  // ---- Sub-phase specific scoring ----
  if (sub == kExileCard) {
    if (action == kActExileFearTile) return 15.0;  // -2 VP tile!
    if (action == kActConfirmOrSkip) return 0.5;
    int inst = decode_card_secondary(action);
    if (inst >= 0 && inst < kNumCardInstances) {
      const auto& spec = card_instance_spec(inst);
      if (spec.kind == CardKind::kFear) return 12.0;   // -1 VP Fear card
      if (spec.kind == CardKind::kBasic) return 6.0;   // Thin 0-VP starter
      return -5.0 - 2.5 * spec.vp - 0.5 * spec.buy_cost;
    }
    return 0.0;
  }

  if (sub == kDiscardCard) {
    int inst = decode_card_secondary(action);
    if (inst >= 0 && inst < kNumCardInstances) {
      const auto& spec = card_instance_spec(inst);
      if (spec.kind == CardKind::kFear) return 12.0;
      if (spec.kind == CardKind::kBasic) return 5.0;
      return -card_keep_value(spec, d.round);
    }
    if (action == kActConfirmOrSkip) return -1.0;
    return 0.0;
  }

  if (sub == kRoundEndKeep) {
    if (action == kActConfirmOrSkip) return 0.0;
    int inst = decode_card_secondary(action);
    if (inst >= 0 && inst < kNumCardInstances) {
      const auto& spec = card_instance_spec(inst);
      if (spec.kind == CardKind::kFear) return 9.0;
      if (spec.kind == CardKind::kBasic) return (d.round < kNumRounds - 1) ? 2.5 : -0.5;
      return -card_keep_value(spec, d.round);
    }
    return 0.0;
  }

  if (sub == kPayTravel) {
    int boon_gid = decode_guardian_boon(action);
    if (boon_gid >= 0) return 9.0;  // Free one-shot guardian boon travel
    int asst_p = decode_assistant_primary(action);
    if (asst_p >= 0) return 8.0;
    int asst_s = decode_assistant_secondary(action);
    if (asst_s >= 0) return 7.5;
    int card_s = decode_card_secondary(action);
    if (card_s >= 0 && card_s < kNumCardInstances) {
      const auto& spec = card_instance_spec(card_s);
      double tv = spec.travel[0] + 1.4 * (spec.travel[1] + spec.travel[2]) + 2.2 * spec.travel[3];
      double keep_pen = (spec.kind == CardKind::kItem || spec.kind == CardKind::kArtifact) ? 2.5 : 0.0;
      return 4.0 + 0.5 * tv - keep_pen - 0.5 * spec.vp;
    }
    if (action == kActPayCoinsForPlane) return 3.0;
    return 1.0;
  }

  if (sub == kResourceUpgrade) {
    int bin = decode_binary_choice(action);
    if (bin == 1) return 6.0;  // Arrowhead -> Jewel
    if (bin == 0) return 5.0;  // Tablet -> Arrowhead
    if (action == kActConfirmOrSkip) return -4.0;
    return 0.0;
  }

  if (sub == kSelectResearchBonus) {
    int b = decode_research_bonus_choice(action);
    if (b >= 0) {
      switch (static_cast<ResearchBonus>(b)) {
        case ResearchBonus::kExileCard: return has_junk ? 7.0 : 2.0;
        case ResearchBonus::kUpgradeResource: return 5.5;
        case ResearchBonus::kDrawCard: return 5.2;
        case ResearchBonus::kTablet: return 4.6;
        case ResearchBonus::kCompass: return (d.round <= 2) ? 4.4 : 3.2;
        case ResearchBonus::kCoin: return (d.round <= 2) ? 3.5 : 2.4;
      }
    }
    return 0.0;
  }

  if (sub == kSelectExiledItem) {
    int inst = decode_card_primary(action);
    if (inst >= 0 && inst < kNumCardInstances) {
      const auto& spec = card_instance_spec(inst);
      return 4.0 + 1.5 * spec.vp + (spec.has_free_effect ? 2.0 : 0.8);
    }
    return 0.0;
  }

  if (sub == kEarringKeep || sub == kEarringTop) {
    int inst = decode_card_secondary(action);
    if (inst >= 0 && inst < kNumCardInstances) {
      double kv = card_keep_value(card_instance_spec(inst), d.round);
      return (sub == kEarringKeep) ? kv : -kv;
    }
    return 0.0;
  }

  if (sub == kArmyKnife) {
    int opt = decode_army_knife_option(action);
    if (opt == 0) return has_junk ? 6.0 : 2.5;
    if (opt == 1) return 5.0;
    if (opt == 2) return 4.5;
    if (opt == 3) return 4.0;
    return 1.0;
  }

  if (sub == kBinaryChoice) {
    int bin = decode_binary_choice(action);
    if (d.pending_mode == kBinarySiteL1_6) {
      if (bin == 1) return 3.8;  // Free market item (0 Coins)
      if (bin == 0) return 3.2;  // +2 Compasses
      return 0.0;
    }
    if (bin == 0) return 3.2;
    if (bin == 1) return 2.8;
    return 0.0;
  }

  if (sub == kSelectAssistant) {
    if (action == kActConfirmOrSkip) return -1.0;
    int aid = decode_assistant_primary(action);
    bool sec = false;
    if (aid < 0) {
      aid = decode_assistant_secondary(action);
      sec = true;
    }
    if (aid >= 0 && aid < kNumAssistants) {
      const auto& asst = assistants()[at(aid)];
      double val = assistant_side_value(asst.silver, d.round);
      if (d.pending_mode == kAsstUpgradeOwned || sec) {
        val = assistant_side_value(asst.gold, d.round) + 2.5;
      }
      return 4.0 + val;
    }
    return 0.0;
  }

  if (sub == kSelectMarketCard) {
    if (action == kActConfirmOrSkip) return -2.0;
    int slot = decode_market_slot(action);
    if (slot >= 0) {
      if (slot >= kMarketRowSize) return (slot == 7) ? 5.5 : 3.5;  // ArtTop > ItemTop
      int inst = d.card_row[at(slot)];
      if (inst >= 0 && inst < kNumCardInstances) {
        const auto& spec = card_instance_spec(inst);
        bool free_art = (d.pending_mode == kMarketFreeArtifact || d.pending_mode == kMarketAirdrop ||
                         d.pending_mode == kMarketWhip || d.pending_mode == kMarketMonkeyMedallion ||
                         (d.pending_mode == kMarketItemDiscount && d.pending_discount >= 10));
        double val = 2.5 + 1.4 * spec.vp + (spec.kind == CardKind::kArtifact ? 4.5 : 2.0)
                   + (spec.has_free_effect ? 2.0 : 0.5);
        if (!free_art) val -= 0.4 * spec.buy_cost;
        return val;
      }
    }
    return 0.0;
  }

  if (sub == kSelectSite) {
    if (action == kActConfirmOrSkip) return -1.5;
    int sp = decode_site_primary(action);
    if (sp >= 0) return 3.0 + site_tile_reward(sp, d, d.round);
    int ss = decode_site_secondary(action);
    if (ss >= 0) {
      if (d.pending_mode == kSiteFreeOvercomeGuardian && d.site_guardian[at(ss)] >= 0) {
        return 14.0 + boon_value(guardians()[at(d.site_guardian[at(ss)])].boon);
      }
      return 2.5 + site_tile_reward(ss, d, d.round);
    }
    return 0.0;
  }

  // ---- Main TurnAction (sub == kTurnAction) ----
  // 1. Overcome Guardian on occupied site (+5 VP + Boon + save -1 VP Fear!)
  int site_sec = decode_site_secondary(action);
  if (site_sec >= 0 && site_sec < kNumBoardSites && d.site_guardian[at(site_sec)] >= 0) {
    const auto& g = guardians()[at(d.site_guardian[at(site_sec)])];
    double val = 13.0 + boon_value(g.boon)
               - 0.5 * resource_vec_value(g.res_cost, d.round)
               - 0.4 * travel_vec_cost_est(g.travel_cost)
               - (g.pay_card ? 1.1 : 0.0);
    if (d.site_occupant[at(site_sec)] == me) val += 3.5;
    return val;
  }

  // 2. Research track (Magnifying Glass / Notebook) & Temple Tiles
  int mag_dst = decode_research_mag(action);
  if (mag_dst >= 0) return score_research_action(d, me, false, mag_dst, has_junk);

  int note_dst = decode_research_note(action);
  if (note_dst >= 0) return score_research_action(d, me, true, note_dst, has_junk);

  int t_stack = decode_temple_tile(action);
  if (t_stack >= 0 && t_stack < kNumTempleStacks) {
    const auto& st = track.temple_stacks[at(t_stack)];
    ResourceVec cost = temple_stack_cost(temple, t_stack);
    return 2.0 + 1.5 * st.vp - 0.55 * resource_vec_value(cost, d.round);
  }

  // 3. Dig / Discover site
  int site_pri = decode_site_primary(action);
  if (site_pri >= 0 && site_pri < kNumBoardSites) {
    double val = site_tile_reward(site_pri, d, d.round);
    const auto& slot = board_site_slots()[at(site_pri)];
    val -= 0.35 * travel_vec_cost_est(slot.travel_cost[at(d.temple_id)]);
    if (d.round <= 2 && d.site_discovered[at(site_pri)] == 0) val += 2.5;
    return val;
  }

  // 4. Market buy in main turn
  int m_slot = decode_market_slot(action);
  if (m_slot >= 0) {
    if (m_slot >= kMarketRowSize) {
      return (m_slot == 7) ? 6.0 : (d.round <= 2 ? 3.5 : 1.0);
    }
    int inst = d.card_row[at(m_slot)];
    if (inst >= 0 && inst < kNumCardInstances) {
      const auto& spec = card_instance_spec(inst);
      double val = 1.25 * spec.vp - 0.45 * spec.buy_cost;
      if (spec.kind == CardKind::kArtifact) {
        // Buying an Artifact triggers its effect immediately for free!
        val += 5.8 + (d.round <= 3 ? 1.2 : 0.4);
      } else {
        // Early Items compound across deck reshuffles; Round 5 Items mainly score VP.
        val += (d.round <= 2 ? 3.8 : (d.round == 3 ? 2.0 : 0.2));
        if (spec.has_free_effect) val += 1.8;
      }
      return val;
    }
  }

  // 5. Play card from hand (Primary) or pass-alt (Secondary)
  int card_pri = decode_card_primary(action);
  if (card_pri >= 0 && card_pri < kNumCardInstances) {
    return card_play_priority(card_instance_spec(card_pri), d, me);
  }
  int card_sec = decode_card_secondary(action);
  if (card_sec >= 0 && card_sec < kNumCardInstances) {
    return 3.0;  // Pass-alt effect (Chronometer / Watch / Sundial)
  }

  // 6. Place Idol in Board Slot (Free action) — Snake Temple Row 4 Bridge Iron Rule!
  int idol_slot = decode_place_idol_slot(action);
  if (idol_slot >= 0) {
    if (temple == TempleId::kSnake && mag_row < 4 && d.supply_idols[at(me)] <= 1) {
      // Strongly preserve at least 1 supply idol to rescue assistant across Snake Row 3->4!
      return -40.0;
    }
    double bonus = 3.8;
    if (idol_slot == 0) bonus = (d.resources[at(me)][0] >= 1) ? 4.4 : 1.0;  // Coin->Jewel
    if (idol_slot == 1) bonus = 4.2;  // +Arrowhead
    if (idol_slot == 2) bonus = 3.9;  // +Tablet
    if (idol_slot == 3) bonus = 4.1;  // +Coin+Compass
    if (idol_slot == 4) bonus = 4.3;  // Draw 1
    return bonus;
  }

  // 7. Use owned Assistant / Guardian Boon (Free actions except Outfitter #11)
  int asst_p = decode_assistant_primary(action);
  int asst_s = decode_assistant_secondary(action);
  int aid = (asst_p >= 0) ? asst_p : asst_s;
  if (aid >= 0 && aid < kNumAssistants) {
    const auto& asst = assistants()[at(aid)];
    double base = asst.is_main_action ? 3.5 : 5.0;
    bool is_gold = false;
    for (int i = 0; i < d.player_assistant_count[at(me)]; ++i) {
      if (d.player_assistants[at(me)][at(i)] == aid) {
        is_gold = (d.player_assistant_gold[at(me)][at(i)] != 0);
        break;
      }
    }
    return base + assistant_side_value(is_gold ? asst.gold : asst.silver, d.round);
  }

  int boon_g = decode_guardian_boon(action);
  if (boon_g >= 0 && boon_g < kNumGuardians) {
    return 4.5 + boon_value(guardians()[at(boon_g)].boon);
  }

  // 8. End turn (ConfirmOrSkip) vs PassRound
  if (action == kActConfirmOrSkip) {
    return 0.0;  // Positive free actions above will beat ConfirmOrSkip.
  }

  if (action == kActPassRound) {
    if (d.free_archaeologists[at(me)] > 0) return -25.0;  // Never pass with idle workers!
    // Suppress premature pass when productive resources/hand cards remain.
    double pen = -2.0;
    if (d.hand_count[at(me)] > 0) pen -= 4.0;
    if (d.resources[at(me)][0] >= 2 || d.resources[at(me)][1] >= 2) pen -= 3.0;
    return pen;
  }

  return 0.0;
}

}  // namespace

HeuristicResult ArnakRuleHeuristic::pick(IGameState& masked_state,
                                         const IBeliefTracker* /*tracker*/,
                                         const IGameRules& rules,
                                         std::uint64_t rng_seed) const {
  auto legal = rules.legal_actions(masked_state);
  HeuristicResult res;
  res.actions = legal;
  res.scores.resize(legal.size(), 0.0);
  if (legal.size() <= 1) return res;

  // Strictly read only masked_state public fields and current_player's own visible hand.
  const auto& st = checked_cast<ArnakState>(masked_state);
  const ArnakStateData& d = st.data();

  std::mt19937_64 rng(rng_seed ^ 0x9E3779B97F4A7C15ULL);
  std::uniform_real_distribution<double> jitter(0.0, 1e-4);

  for (std::size_t i = 0; i < legal.size(); ++i) {
    res.scores[i] = score_action(d, legal[i]) + jitter(rng);
  }
  return res;
}

}  // namespace board_ai::arnak
