#include "games/arnak/arnak_rules.h"
#include "engine/core/viz_runtime.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace board_ai::arnak {
namespace rules_internal {

namespace {

constexpr int kSacredDrumPostDiscardTarget = 100;
constexpr int kResearchDiscountSourceTag = -2;
constexpr int kSafeMaxOwnedCards = 35;  // Headroom below kMaxPlayAreaSize(40)/kMaxDeckSize(48)

int total_owned_cards(const ArnakStateData& s, int p) noexcept {
  int pending_cnt = 0;
  for (int i = 0; i < kMaxPendingPrivate; ++i) {
    if (s.pending_private_cards[p][i] >= 0) ++pending_cnt;
  }
  return static_cast<int>(s.hand_count[p]) + static_cast<int>(s.play_area_count[p]) +
         static_cast<int>(s.deck_count[p]) + pending_cnt;
}

std::int8_t pop_deck_front_raw(std::int8_t* arr, std::int8_t& count) noexcept {
  if (count <= 0) return kEmptyCard;
  const std::int8_t top = arr[0];
  const int n = static_cast<int>(count);
  for (int i = 0; i + 1 < n; ++i) arr[i] = arr[i + 1];
  arr[n - 1] = kEmptyCard;
  --count;
  return top;
}

bool can_activate_site_after_playing(const ArnakStateData& s, int p, int tier, int tile_id,
                                     int played_card_inst) noexcept {
  if (tile_id < 0) return false;
  if (tier == 0) {
    if (tile_id >= kNumCampsites) return false;
    if (campsite_specs()[static_cast<std::size_t>(tile_id)].pay_card_for_jewel) {
      const int rem_hand = s.hand_count[p] - (played_card_inst >= 0 ? 1 : 0);
      return rem_hand >= 1;
    }
    return true;
  }
  if (tier == 1) return tile_id < kNumL1SiteTiles;
  if (tier == 2) return tile_id < kNumL2SiteTiles;
  return false;
}

void card_dig_discover_discount(int design_id, TravelVec* t_disc, int* c_disc) noexcept {
  *t_disc = {0, 0, 0, 0};
  *c_disc = 0;
  switch (design_id) {
    case 10:  // Sturdy Boots: -2 Boots
      *t_disc = {2, 0, 0, 0};
      break;
    case 15:  // Aeroplane: -1 Plane, Discover -2 Compasses
      *t_disc = {0, 0, 0, 1};
      *c_disc = 2;
      break;
    case 32:  // Ostrich: -1 Car
      *t_disc = {0, 1, 0, 0};
      break;
    case 33:  // Sea Turtle: -1 Boat
      *t_disc = {0, 0, 1, 0};
      break;
    case 41:  // Hot Air Balloon: -1 Plane, Discover -3 Compasses
      *t_disc = {0, 0, 0, 1};
      *c_disc = 3;
      break;
    default:
      break;
  }
}

bool can_dig_or_discover_with_card(const ArnakStateData& s, int p, int exclude_cid,
                                   const TravelVec& travel_disc, int compass_disc,
                                   int extra_compass = 0) noexcept {
  if (s.free_archaeologists[p] <= 0) return false;
  const TravelVec avail = total_available_travel(s, p, exclude_cid);
  const TravelVec avail_no_last =
      (s.hand_count[p] - (exclude_cid >= 0 ? 1 : 0) <= 1) ? TravelVec{0, 0, 0, 0} : avail;
  (void)avail_no_last;
  const int comp_have = s.resources[p][static_cast<int>(Resource::kCompass)] + extra_compass;

  for (int site = 0; site < kNumBoardSites; ++site) {
    if (s.site_occupant[site] != -1) continue;
    const auto& slot = board_site_slots()[static_cast<std::size_t>(site)];
    const TravelVec req = apply_travel_discount(slot.travel_cost[s.temple_id], avail, travel_disc);
    if (s.site_discovered[site] != 0) {
      if (hall_travel_covers(avail, req)) return true;
    } else if (site >= kL1SiteFirst) {
      if (slot.tier == 1 && s.l1_site_deck_count <= 0) continue;
      if (slot.tier == 2 && s.l2_site_deck_count <= 0) continue;
      const int cost = std::max(0, static_cast<int>(slot.discover_compass_cost) - compass_disc);
      if (comp_have >= cost && hall_travel_covers(avail, req)) return true;
    }
  }
  return false;
}

bool has_any_research_with_flags(const ArnakStateData& s, int p, std::uint8_t flags,
                                 int tablet_delta = 0) noexcept {
  ArnakStateData tmp = s;
  tmp.resources[p][static_cast<int>(Resource::kTablet)] = static_cast<std::int8_t>(
      std::max(0, static_cast<int>(tmp.resources[p][static_cast<int>(Resource::kTablet)]) +
                      tablet_delta));
  const auto& track = temple_track(static_cast<TempleId>(tmp.temple_id));
  for (int n = 0; n < track.num_nodes; ++n) {
    if (can_advance_research(tmp, p, true, n, flags)) return true;
    if ((flags & 1U) == 0U && can_advance_research(tmp, p, false, n, flags)) return true;
  }
  if ((flags & 1U) == 0U) {
    for (int st = 0; st < kNumTempleStacks; ++st) {
      if (can_buy_temple_tile(tmp, p, st, flags)) return true;
    }
  }
  return false;
}

bool can_acquire_custom_market_slot(const ArnakStateData& s, int p, int slot, PendingMode mode,
                                    int discount) noexcept {
  if (total_owned_cards(s, p) >= kSafeMaxOwnedCards) return false;
  if (slot < 0 || slot >= kMarketSlotsWithDeckTop) return false;
  if (slot == 6 && mode != kMarketFishingRod) return false;
  if (slot == 7 && mode != kMarketPrecisionCompass) return false;

  int cid = kEmptyCard;
  if (slot < kMarketRowSize) {
    cid = s.card_row[slot];
  } else {
    cid = (s.pending_private_cards[p][0] >= 0) ? s.pending_private_cards[p][0] : s.pending_target;
  }
  if (cid < 0 || cid >= kNumCardInstances) return false;

  const bool is_art = is_artifact_market_slot(s, slot);
  switch (mode) {
    case kMarketNormalBuy:
      break;
    case kMarketFreeArtifact:
    case kMarketArtifactDiscount:
    case kMarketPrecisionCompass:
    case kMarketWhip:
      if (!is_art) return false;
      break;
    case kMarketItemDiscount:
    case kMarketFishingRod:
    case kMarketAirdrop:
    case kMarketMonkeyMedallion:
      if (is_art) return false;
      break;
    default:
      return false;
  }

  int cost = 0;
  if (mode != kMarketFreeArtifact && mode != kMarketAirdrop && mode != kMarketMonkeyMedallion) {
    cost = std::max(0, static_cast<int>(card_instance_spec(cid).buy_cost) - std::max(0, discount));
  }
  const auto res_idx = static_cast<int>(is_art ? Resource::kCompass : Resource::kCoin);
  return s.resources[p][res_idx] >= cost;
}

bool has_any_custom_market_choice(const ArnakStateData& s, int p, PendingMode mode,
                                  int discount) noexcept {
  if (total_owned_cards(s, p) >= kSafeMaxOwnedCards) return false;
  for (int slot = 0; slot < kMarketRowSize; ++slot) {
    if (can_acquire_custom_market_slot(s, p, slot, mode, discount)) return true;
  }
  if (mode == kMarketFishingRod && s.item_deck_count > 0 &&
      s.resources[p][static_cast<int>(Resource::kCoin)] >= 1) {
    return true;  // Top item costs at most 4 - 3 = 1 Coin; even at 0 Coins we allow reveal!
  }
  if (mode == kMarketFishingRod && s.item_deck_count > 0) return true;
  if (mode == kMarketPrecisionCompass && s.artifact_deck_count > 0) return true;
  return false;
}

bool has_crown_move(const ArnakStateData& s, int p, int played_cid) noexcept {
  bool has_src = false;
  bool has_dst = false;
  for (int site = 0; site < kNumBoardSites; ++site) {
    if (s.site_occupant[site] == p && s.site_guardian[site] >= 0) has_src = true;
    const int tier = board_site_slots()[static_cast<std::size_t>(site)].tier;
    if (tier <= 1 && s.site_discovered[site] != 0 && s.site_occupant[site] == -1 &&
        s.site_guardian[site] < 0 &&
        can_activate_site_after_playing(s, p, tier, effective_site_tile(s, site), played_cid)) {
      has_dst = true;
    }
  }
  return has_src && has_dst;
}

bool has_relocate_move(const ArnakStateData& s, int p, int max_tier, int played_cid) noexcept {
  bool has_src = false;
  bool has_dst = false;
  for (int site = 0; site < kNumBoardSites; ++site) {
    if (s.site_occupant[site] == p) has_src = true;
    const int tier = board_site_slots()[static_cast<std::size_t>(site)].tier;
    if (tier <= max_tier && s.site_discovered[site] != 0 && s.site_occupant[site] == -1 &&
        can_activate_site_after_playing(s, p, tier, effective_site_tile(s, site), played_cid)) {
      has_dst = true;
    }
  }
  return has_src && has_dst;
}

}  // namespace

bool can_play_card_effect(const ArnakStateData& s, int p, int card_inst, bool is_pass_alt) {
  if (p < 0 || p >= kNumPlayers || card_inst < 0 || card_inst >= kNumCardInstances) return false;
  if (!hand_contains(s, p, card_inst)) return false;

  const auto& spec = card_instance_spec(card_inst);
  if (!spec.exiles_self_on_play && s.play_area_count[p] >= kMaxPlayAreaSize) return false;
  if (spec.kind == CardKind::kFear) return false;

  const int coins = s.resources[p][static_cast<int>(Resource::kCoin)];
  const int comps = s.resources[p][static_cast<int>(Resource::kCompass)];
  const int tabs = s.resources[p][static_cast<int>(Resource::kTablet)];
  if (spec.kind == CardKind::kArtifact && tabs < 1) return false;

  if (is_pass_alt) {
    return s.main_action_done == 0 && spec.has_pass_alt_effect;
  }
  if (!spec.has_free_effect && (!spec.has_main_effect || s.main_action_done != 0)) {
    return false;
  }

  switch (spec.design_id) {
    case 5:   // Pickaxe: Pay 1 Compass -> +1 Tablet, +1 Arrowhead
    case 8:   // Trowel: Pay 1 Compass -> +1 Jewel
      return comps >= 1;
    case 13:  // Fishing Rod
      return has_any_custom_market_choice(s, p, kMarketFishingRod, 3);
    case 15:  // Aeroplane
      return can_dig_or_discover_with_card(s, p, card_inst, {0, 0, 0, 1}, 2);
    case 20:  // Parrot: Pay 1 card -> +1 Jewel
    case 25:  // Rope: Pay 1 card -> Draw 2
    case 38:  // Grappling Hook: Pay 1 card -> Draw 1, Exile 1
    case 59:  // Sacred Drum: Pay 1 card -> Refresh 2 Assistants
      return s.hand_count[p] >= 2;
    case 23:  // Precision Compass
      return has_any_custom_market_choice(s, p, kMarketPrecisionCompass, 3);
    case 24: {  // Tent: Activate occupied site (L2 costs 2 Compasses)
      for (int site = 0; site < kNumBoardSites; ++site) {
        if (s.site_occupant[site] != p) continue;
        const int tier = board_site_slots()[static_cast<std::size_t>(site)].tier;
        if (tier == 2 && comps < 2) continue;
        if (can_activate_site_after_playing(s, p, tier, effective_site_tile(s, site), card_inst))
          return true;
      }
      return false;
    }
    case 29: {  // Binoculars: Activate any discovered Level I site
      for (int site = kL1SiteFirst; site < kL2SiteFirst; ++site) {
        if (s.site_discovered[site] != 0 &&
            can_activate_site_after_playing(s, p, 1, effective_site_tile(s, site), card_inst)) {
          return true;
        }
      }
      return false;
    }
    case 34: {  // Lantern: Activate any Campsite
      for (int site = 0; site < kNumCampsites; ++site) {
        if (can_activate_site_after_playing(s, p, 0, effective_site_tile(s, site), card_inst))
          return true;
      }
      return false;
    }
    case 37:  // Revolver: Pay 1 Compass -> Overcome Guardian on occupied site
      if (comps < 1) return false;
      for (int site = 0; site < kNumBoardSites; ++site) {
        if (s.site_occupant[site] == p && s.site_guardian[site] >= 0) return true;
      }
      return false;
    case 39:  // Airdrop: Free Item to hand
      return has_any_custom_market_choice(s, p, kMarketAirdrop, 99);
    case 41:  // Hot Air Balloon
      return can_dig_or_discover_with_card(s, p, card_inst, {0, 0, 0, 1}, 3);
    case 42:  // Whip: Buy Artifact -4 Compasses
      return has_any_custom_market_choice(s, p, kMarketWhip, 4);
    case 43:  // Bear Trap: Overcome Guardian on site not occupied by opponent
      for (int site = 0; site < kNumBoardSites; ++site) {
        if (s.site_guardian[site] >= 0 &&
            (s.site_occupant[site] == -1 || s.site_occupant[site] == p)) {
          return true;
        }
      }
      return false;
    case 44:  // Journal: Free Notebook research
      return has_any_research_with_flags(s, p, 1U, 0);
    case 45:  // Guiding Skull: Pay 1 Compass -> top L2 tile
      return comps >= 1 && s.l2_site_deck_count > 0;
    case 46:  // Guardian's Crown
      return has_crown_move(s, p, card_inst);
    case 48:  // Star Charts: Pay 1 Coin -> 2 different Campsites
      return coins >= 1;
    case 49:  // War Club: Free overcome Guardian on occupied site
      for (int site = 0; site < kNumBoardSites; ++site) {
        if (s.site_occupant[site] == p && s.site_guardian[site] >= 0) return true;
      }
      return false;
    case 50:  // Guiding Stone: Top L1 tile
      return s.l1_site_deck_count > 0;
    case 52:  // Idol of Ara-Anu: Research -1 Jewel (after paying 1 Tablet!)
      return has_any_research_with_flags(s, p, 2U, -1);
    case 53: {  // Passage Shell: Free worker onto unoccupied Campsite
      if (s.free_archaeologists[p] <= 0) return false;
      for (int site = 0; site < kNumCampsites; ++site) {
        if (s.site_occupant[site] == -1 &&
            can_activate_site_after_playing(s, p, 0, effective_site_tile(s, site), card_inst)) {
          return true;
        }
      }
      return false;
    }
    case 61:  // Pathfinder's Staff
      return has_relocate_move(s, p, 1, card_inst);
    case 62:  // Monkey Medallion
      return has_any_custom_market_choice(s, p, kMarketMonkeyMedallion, 99);
    case 64:  // Inscribed Blade: Research -1 Arrowhead or -2 Tablets (after paying 1 Tablet!)
      return has_any_research_with_flags(s, p, 4U, -1) ||
             has_any_research_with_flags(s, p, 8U, -1);
    case 69:  // Stone Key: Move 1 Idol from slot back to supply
      return s.idol_slots_used[p] > 0;
    case 70: {  // Decorated Horn: Exchange owned Assistant with supply Assistant
      if (s.player_assistant_count[p] <= 0) return false;
      for (int st = 0; st < kSupplyAssistants2P; ++st) {
        if (s.supply_assistant_count[st] > 0 && s.supply_assistant_top[st] >= 0) return true;
      }
      return false;
    }
    case 74:  // Pathfinder's Sandals
      return has_relocate_move(s, p, 0, card_inst);
    default:
      return true;
  }
}

namespace {

void add_res(ArnakStateData& s, int p, Resource r, int delta) noexcept {
  auto& cell = s.resources[p][static_cast<int>(r)];
  cell = static_cast<std::int8_t>(std::max(0, static_cast<int>(cell) + delta));
}

void begin_custom_market(ArnakStateData& s, int p, PendingMode mode, int discount,
                         bool optional_skip, ArnakExecTrace* trace) {
  if (!has_any_custom_market_choice(s, p, mode, discount)) return;
  clear_pending_registers(s);
  s.sub_phase = kSelectMarketCard;
  s.pending_mode = mode;
  s.pending_discount = static_cast<std::int8_t>(discount);
  s.pending_optional = optional_skip ? 1 : 0;
  s.current_player = static_cast<std::int8_t>(p);
  if (mode == kMarketFishingRod && s.item_deck_count > 0) {
    s.pending_target = s.item_deck[0];
    mix_chance_token(trace, kChanceMarketRefill, s.pending_target);
  } else if (mode == kMarketPrecisionCompass && s.artifact_deck_count > 0) {
    s.pending_target = s.artifact_deck[0];
    mix_chance_token(trace, kChanceMarketRefill, s.pending_target);
  }
}

void begin_discounted_research(ArnakStateData& s, int p, std::uint8_t flags, bool optional_skip) {
  if (!has_any_research_with_flags(s, p, flags, 0)) return;
  clear_pending_registers(s);
  s.sub_phase = kSelectResearchBonus;
  s.pending_source = static_cast<std::int8_t>(kResearchDiscountSourceTag);
  s.pending_flags = flags;
  s.pending_optional = optional_skip ? 1 : 0;
  s.current_player = static_cast<std::int8_t>(p);
}

void begin_earring_draw(ArnakStateData& s, int p, int max_draw, bool from_bottom, int design_id,
                        ArnakExecTrace* trace) {
  if (s.deck_count[p] <= 0 || s.hand_count[p] >= kMaxHandSize) return;
  clear_pending_private(s, p);
  int drawn = 0;
  for (int k = 0; k < max_draw && s.deck_count[p] > 0; ++k) {
    std::int8_t cid = kEmptyCard;
    if (from_bottom) {
      const int idx = s.deck_count[p] - 1;
      cid = s.deck[p][idx];
      s.deck[p][idx] = kEmptyCard;
      --s.deck_count[p];
      mix_chance_token(trace, kChanceDrawDeckBottom, (p << 8) | static_cast<int>(cid));
    } else {
      cid = pop_deck_front_raw(s.deck[p], s.deck_count[p]);
      mix_chance_token(trace, kChanceDrawDeckTop, (p << 8) | static_cast<int>(cid));
    }
    if (cid >= 0) s.pending_private_cards[p][drawn++] = cid;
  }
  if (drawn <= 0) return;
  record_event(trace, from_bottom ? kEvDrawBottom : kEvDrawTop, p, drawn);
  if (drawn == 1) {
    const int c0 = s.pending_private_cards[p][0];
    clear_pending_private(s, p);
    add_card_to_hand(s, p, c0);
    return;
  }
  clear_pending_registers(s);
  s.sub_phase = kEarringKeep;
  s.pending_target = static_cast<std::int8_t>(design_id);
  s.pending_count = static_cast<std::int8_t>(drawn);
  s.pending_optional = 0;
  s.current_player = static_cast<std::int8_t>(p);
}

bool has_any_activatable_campsite(const ArnakStateData& s, int p, bool unoccupied_only) noexcept {
  for (int site = 0; site < kNumCampsites; ++site) {
    if (unoccupied_only && s.site_occupant[site] != -1) continue;
    if (can_activate_site_effect(s, p, 0, effective_site_tile(s, site))) return true;
  }
  return false;
}

}  // namespace

void resolve_card_effect(ArnakStateData& s, int p, int design_id, bool from_artifact_buy,
                         std::mt19937_64& rng, ArnakExecTrace* trace) {
  const int coins = s.resources[p][static_cast<int>(Resource::kCoin)];
  const int comps = s.resources[p][static_cast<int>(Resource::kCompass)];

  switch (design_id) {
    case 0:
    case 1:  // Funding (Car / Boat)
      add_res(s, p, Resource::kCoin, 1);
      return;
    case 2:
    case 3:  // Exploration (Car / Boat)
      add_res(s, p, Resource::kCompass, 1);
      return;
    case 4:  // Fear
      return;
    case 5:  // Pickaxe
      if (comps >= 1) {
        add_res(s, p, Resource::kCompass, -1);
        add_res(s, p, Resource::kTablet, 1);
        add_res(s, p, Resource::kArrowhead, 1);
      }
      return;
    case 6: {  // Bow and Arrows
      int cnt = s.player_guardian_count[p];
      for (int site = 0; site < kNumBoardSites; ++site) {
        if (s.site_occupant[site] == p && s.site_guardian[site] >= 0) ++cnt;
      }
      add_res(s, p, Resource::kCompass, std::min(3, cnt));
      return;
    }
    case 7:   // Hat
    case 14:  // Chronometer (free action)
      add_res(s, p, Resource::kCoin, 1);
      add_res(s, p, Resource::kCompass, 1);
      return;
    case 8:  // Trowel
      if (comps >= 1) {
        add_res(s, p, Resource::kCompass, -1);
        add_res(s, p, Resource::kJewel, 1);
      }
      return;
    case 9:   // Gold Pan
    case 21:  // Watch (free action)
      add_res(s, p, Resource::kCoin, 2);
      return;
    case 10:  // Sturdy Boots
      add_res(s, p, Resource::kCompass, 1);
      if (can_dig_or_discover_with_card(s, p, -1, {2, 0, 0, 0}, 0)) {
        enter_or_queue_subphase(s, kSelectSite, kPendNone, 10, true, trace);
      }
      return;
    case 11:  // Brush
      add_res(s, p, Resource::kCompass,
              std::min(3, static_cast<int>(s.supply_idols[p]) + static_cast<int>(s.idol_slots_used[p])));
      return;
    case 12:  // Dog
      add_res(s, p, Resource::kCompass, 1);
      if (has_any_activatable_campsite(s, p, true)) {
        enter_or_queue_subphase(s, kSelectSite, kSiteActivateCampsite, -2, true, trace);
      }
      return;
    case 13:  // Fishing Rod
      begin_custom_market(s, p, kMarketFishingRod, 3, true, trace);
      return;
    case 15:  // Aeroplane
      if (can_dig_or_discover_with_card(s, p, -1, {0, 0, 0, 1}, 2)) {
        enter_or_queue_subphase(s, kSelectSite, kPendNone, 15, true, trace);
      }
      return;
    case 16: {  // Theodolite
      int placed = 0;
      for (int site = 0; site < kNumBoardSites; ++site) {
        if (s.site_occupant[site] == p) ++placed;
      }
      add_res(s, p, Resource::kCoin, 1);
      add_res(s, p, Resource::kCompass, placed);
      return;
    }
    case 17:  // Carrier Pigeon
    case 65:  // Sundial (normal main action)
      add_res(s, p, Resource::kTablet, 2);
      return;
    case 18:  // Torch
      add_res(s, p, Resource::kTablet, 1);
      enter_or_queue_subphase(s, kExileCard, kPendNone, 2, true, trace);
      return;
    case 19:  // Axe
      add_res(s, p, Resource::kCompass, 1);
      enter_or_queue_subphase(s, kExileCard, kPendNone, 2, true, trace);
      return;
    case 20:  // Parrot
      if (!from_artifact_buy) {
        enter_or_queue_subphase(s, kDiscardCard, kDiscardForCardEffect, 20, false, trace);
      } else {
        add_res(s, p, Resource::kJewel, 1);
      }
      return;
    case 22:  // Horse
      draw_from_deck_top(s, p, 1, trace);
      add_res(s, p, Resource::kCoin, 1);
      add_res(s, p, Resource::kCompass, 1);
      return;
    case 23:  // Precision Compass
      begin_custom_market(s, p, kMarketPrecisionCompass, 3, true, trace);
      return;
    case 24: {  // Tent
      for (int site = 0; site < kNumBoardSites; ++site) {
        if (s.site_occupant[site] != p) continue;
        const int tier = board_site_slots()[static_cast<std::size_t>(site)].tier;
        if ((tier < 2 || comps >= 2) &&
            can_activate_site_effect(s, p, tier, effective_site_tile(s, site))) {
          enter_or_queue_subphase(s, kSelectSite, kSiteActivateOccupied, -1, true, trace);
          return;
        }
      }
      return;
    }
    case 25:  // Rope
      if (!from_artifact_buy) {
        enter_or_queue_subphase(s, kDiscardCard, kDiscardForCardEffect, 25, false, trace);
      } else {
        draw_from_deck_top(s, p, 2, trace);
      }
      return;
    case 26:  // Automobile
    case 27:  // Steam Boat
      add_res(s, p, Resource::kCompass, 2);
      return;
    case 28:  // Machete
      add_res(s, p, Resource::kCompass, 2);
      enter_or_queue_subphase(s, kExileCard, kPendNone, 2, true, trace);
      return;
    case 29: {  // Binoculars
      for (int site = kL1SiteFirst; site < kL2SiteFirst; ++site) {
        if (s.site_discovered[site] != 0 &&
            can_activate_site_effect(s, p, 1, effective_site_tile(s, site))) {
          enter_or_queue_subphase(s, kSelectSite, kSiteActivateL1, -1, true, trace);
          return;
        }
      }
      return;
    }
    case 30:  // Rough Map
      add_res(s, p, Resource::kCompass, 3);
      return;
    case 31:  // Pack Donkey
      draw_from_deck_top(s, p, 2, trace);
      return;
    case 32:  // Ostrich
      draw_from_deck_top(s, p, 1, trace);
      if (can_dig_or_discover_with_card(s, p, -1, {0, 1, 0, 0}, 0)) {
        enter_or_queue_subphase(s, kSelectSite, kPendNone, 32, true, trace);
      }
      return;
    case 33:  // Sea Turtle
      draw_from_deck_top(s, p, 1, trace);
      if (can_dig_or_discover_with_card(s, p, -1, {0, 0, 1, 0}, 0)) {
        enter_or_queue_subphase(s, kSelectSite, kPendNone, 33, true, trace);
      }
      return;
    case 34:  // Lantern
      if (has_any_activatable_campsite(s, p, false)) {
        enter_or_queue_subphase(s, kSelectSite, kSiteActivateCampsite, -1, true, trace);
      }
      return;
    case 35:  // Large Backpack
      add_res(s, p, Resource::kCoin, 1);
      draw_from_deck_bottom(s, p, 1, trace);
      return;
    case 36:  // Army Knife
      clear_pending_registers(s);
      s.sub_phase = kArmyKnife;
      s.pending_mask = 0;
      s.pending_count = 0;
      s.pending_optional = 0;
      s.current_player = static_cast<std::int8_t>(p);
      return;
    case 37:  // Revolver
      if (comps >= 1) {
        for (int site = 0; site < kNumBoardSites; ++site) {
          if (s.site_occupant[site] == p && s.site_guardian[site] >= 0) {
            add_res(s, p, Resource::kCompass, -1);
            enter_or_queue_subphase(s, kSelectSite, kSiteFreeOvercomeGuardian, 0, false, trace);
            return;
          }
        }
      }
      return;
    case 38:  // Grappling Hook
      if (!from_artifact_buy) {
        enter_or_queue_subphase(s, kDiscardCard, kDiscardForCardEffect, 38, false, trace);
      } else {
        draw_from_deck_top(s, p, 1, trace);
        enter_or_queue_subphase(s, kExileCard, kPendNone, 2, true, trace);
      }
      return;
    case 39:  // Airdrop
      begin_custom_market(s, p, kMarketAirdrop, 99, true, trace);
      return;
    case 40:  // Flask
      draw_from_deck_top(s, p, 3, trace);
      return;
    case 41:  // Hot Air Balloon
      if (can_dig_or_discover_with_card(s, p, -1, {0, 0, 0, 1}, 3)) {
        enter_or_queue_subphase(s, kSelectSite, kPendNone, 41, true, trace);
      }
      return;
    case 42:  // Whip
      begin_custom_market(s, p, kMarketWhip, 4, true, trace);
      return;
    case 43:  // Bear Trap
      for (int site = 0; site < kNumBoardSites; ++site) {
        if (s.site_guardian[site] >= 0 &&
            (s.site_occupant[site] == -1 || s.site_occupant[site] == p)) {
          enter_or_queue_subphase(s, kSelectSite, kSiteBearTrap, -1, true, trace);
          return;
        }
      }
      return;
    case 44:  // Journal
      begin_discounted_research(s, p, 1U, true);
      return;
    case 45:  // Guiding Skull
      if (comps >= 1 && s.l2_site_deck_count > 0) {
        add_res(s, p, Resource::kCompass, -1);
        const int tid = pop_deck_front_raw(s.l2_site_deck, s.l2_site_deck_count);
        if (tid >= 0) {
          mix_chance_token(trace, kChanceRevealL2Site, tid);
          push_site_tile_to_bottom(s, 2, tid, trace);
          if (can_activate_site_effect(s, p, 2, tid)) {
            resolve_site_tile_effect(s, p, 2, tid, rng, trace);
          }
        }
      }
      return;
    case 46:  // Guardian's Crown
      if (has_crown_move(s, p, -1)) {
        enter_or_queue_subphase(s, kSelectSite, kSiteCrownPickSource, -1, true, trace);
      }
      return;
    case 47:  // Guardian's Ocarina
      s.ocarina_active[p] = 1;
      for (int site = 0; site < kNumBoardSites; ++site) {
        if (s.site_occupant[site] == p) {
          enter_or_queue_subphase(s, kSelectSite, kSiteOcarinaRecall, -1, true, trace);
          return;
        }
      }
      return;
    case 48:  // Star Charts
      if (coins >= 1 && has_any_activatable_campsite(s, p, false)) {
        if (!from_artifact_buy) {
          add_res(s, p, Resource::kCoin, -1);
        }
        enter_or_queue_subphase(s, kSelectSite, kSiteStarChartsFirst,
                                from_artifact_buy ? 1 : 0, true, trace);
      }
      return;
    case 49:  // War Club
      enter_or_queue_subphase(s, kSelectSite, kSiteFreeOvercomeGuardian, 0, true, trace);
      return;
    case 50:  // Guiding Stone
      if (s.l1_site_deck_count > 0) {
        const int tid = pop_deck_front_raw(s.l1_site_deck, s.l1_site_deck_count);
        if (tid >= 0) {
          mix_chance_token(trace, kChanceRevealL1Site, tid);
          push_site_tile_to_bottom(s, 1, tid, trace);
          if (can_activate_site_effect(s, p, 1, tid)) {
            resolve_site_tile_effect(s, p, 1, tid, rng, trace);
          }
        }
      }
      return;
    case 51:  // Hunting Arrows
      gain_fear_card(s, p, 1, trace);
      add_res(s, p, Resource::kArrowhead, 2);
      return;
    case 52:  // Idol of Ara-Anu
      begin_discounted_research(s, p, 2U, true);
      return;
    case 53:  // Passage Shell
      if (s.free_archaeologists[p] > 0 && has_any_activatable_campsite(s, p, true)) {
        enter_or_queue_subphase(s, kSelectSite, kSitePlaceWorkerFree, -1, true, trace);
      }
      return;
    case 54:  // Tigerclaw Hairpin
      enter_or_queue_subphase(s, kExileCard, kPendNone, 2, true, trace);
      if (has_any_activatable_campsite(s, p, true)) {
        enter_or_queue_subphase(s, kSelectSite, kSiteActivateCampsite, -2, true, trace);
      }
      return;
    case 55:  // Ritual Dagger
      add_res(s, p, Resource::kArrowhead, 1);
      enter_or_queue_subphase(s, kExileCard, kPendNone, 2, true, trace);
      return;
    case 56:  // Trader's Scales
      add_res(s, p, Resource::kCoin, 3);
      enter_or_queue_subphase(s, kResourceUpgrade, kPendNone, 0, true, trace);
      return;
    case 57:  // Ancient Wine
    case 58: {  // Coconut Flask
      add_res(s, p, Resource::kCoin, (design_id == 57) ? 1 : 2);
      const PendingMode m = (design_id == 57) ? kAsstSupplyGoldUse : kAsstSupplySilverUse;
      ArnakStateData probe = s;
      probe.sub_phase = kSelectAssistant;
      probe.pending_mode = m;
      probe.pending_optional = 0;
      probe.current_player = static_cast<std::int8_t>(p);
      std::vector<ActionId> tmp;
      legal_select_assistant_actions(probe, &tmp);
      if (!tmp.empty() && !(tmp.size() == 1 && tmp[0] == kActConfirmOrSkip)) {
        enter_or_queue_subphase(s, kSelectAssistant, m, 0, true, trace);
      }
      return;
    }
    case 59:  // Sacred Drum
      if (s.hand_count[p] > 0) {
        enter_or_queue_subphase(s, kDiscardCard, kDiscardForCardEffect,
                                kSacredDrumPostDiscardTarget, from_artifact_buy, trace);
      }
      return;
    case 60:  // Runes of the Dead
      gain_fear_card(s, p, 1, trace);
      add_res(s, p, Resource::kCoin, 1);
      add_res(s, p, Resource::kTablet, 3);
      return;
    case 61:  // Pathfinder's Staff
      if (has_relocate_move(s, p, 1, -1)) {
        clear_pending_registers(s);
        s.sub_phase = kSelectSite;
        s.pending_mode = kSiteRelocatePickSource;
        s.pending_flags = 1;
        s.pending_optional = 1;
        s.current_player = static_cast<std::int8_t>(p);
      }
      return;
    case 62:  // Monkey Medallion
      begin_custom_market(s, p, kMarketMonkeyMedallion, 99, true, trace);
      return;
    case 63: {  // Ornate Hammer
      for (int slot = kMarketRowSize - 1; slot >= 0; --slot) {
        if (!is_artifact_market_slot(s, slot) && s.card_row[slot] >= 0) {
          const int cid = s.card_row[slot];
          add_card_to_exile(s, cid);
          refill_market_slot(s, slot, trace);
          break;
        }
      }
      if (total_owned_cards(s, p) < kSafeMaxOwnedCards) {
        for (int i = 0; i < s.exile_count; ++i) {
          const int cid = s.exile_cards[i];
          if (cid >= 0 && card_instance_spec(cid).kind == CardKind::kItem) {
            clear_pending_registers(s);
            s.sub_phase = kSelectExiledItem;
            s.pending_optional = 1;
            s.current_player = static_cast<std::int8_t>(p);
            break;
          }
        }
      }
      return;
    }
    case 64: {  // Inscribed Blade
      const bool can4 = has_any_research_with_flags(s, p, 4U, 0);
      const bool can8 = has_any_research_with_flags(s, p, 8U, 0);
      if (can4 && can8) {
        clear_pending_registers(s);
        s.sub_phase = kBinaryChoice;
        s.pending_mode = kBinaryOstrichFeather;
        s.pending_optional = 1;
        s.current_player = static_cast<std::int8_t>(p);
      } else if (can4 || can8) {
        begin_discounted_research(s, p, can4 ? 4U : 8U, true);
      }
      return;
    }
    case 66:  // Mortar
      add_res(s, p, Resource::kCoin, 2);
      enter_or_queue_subphase(s, kExileCard, kPendNone, 2, true, trace);
      return;
    case 67:  // Cleansing Cauldron
      draw_from_deck_top(s, p, 1, trace);
      enter_or_queue_subphase(s, kExileCard, kPendNone, 2, true, trace);
      return;
    case 68:  // Trader's Coins
      add_res(s, p, Resource::kCoin, 2);
      enter_or_queue_subphase(s, kResourceUpgrade, kPendNone, 0, true, trace);
      return;
    case 69:  // Stone Key
      if (s.idol_slots_used[p] > 0) {
        --s.idol_slots_used[p];
        ++s.supply_idols[p];
      }
      return;
    case 70:  // Decorated Horn
      if (s.player_assistant_count[p] > 0) {
        for (int st = 0; st < kSupplyAssistants2P; ++st) {
          if (s.supply_assistant_count[st] > 0 && s.supply_assistant_top[st] >= 0) {
            enter_or_queue_subphase(s, kSelectAssistant, kAsstHornPickOwned, 0,
                                    from_artifact_buy, trace);
            return;
          }
        }
      }
      return;
    case 71:  // Serpent Idol
      gain_fear_card(s, p, 1, trace);
      add_res(s, p, Resource::kJewel, 1);
      return;
    case 72:  // Treasure Chest
      draw_from_deck_top(s, p, 1, trace);
      add_res(s, p, Resource::kCoin, 1);
      return;
    case 73:  // War Mask
      add_res(s, p, Resource::kArrowhead, 1);
      s.war_mask_active[p] = 1;
      return;
    case 74:  // Pathfinder's Sandals
      if (has_relocate_move(s, p, 0, -1)) {
        clear_pending_registers(s);
        s.sub_phase = kSelectSite;
        s.pending_mode = kSiteRelocatePickSource;
        s.pending_flags = 0;
        s.pending_optional = 1;
        s.current_player = static_cast<std::int8_t>(p);
      }
      return;
    case 75:  // Ceremonial Rattle
      enter_or_queue_subphase(s, kSelectAssistant, kAsstRefreshOwned, 0, true, trace);
      return;
    case 76:  // Serpent's Gold
      gain_fear_card(s, p, 1, trace);
      add_res(s, p, Resource::kCoin, 4);
      return;
    case 77:  // Crystal Earring
      begin_earring_draw(s, p, 3, false, 77, trace);
      return;
    case 78:  // Obsidian Earring
      begin_earring_draw(s, p, 2, true, 78, trace);
      return;
    case 79:  // Stone Jar
      draw_from_deck_top(s, p, 1, trace);
      return;
    case kSacredDrumPostDiscardTarget:
      enter_or_queue_subphase(s, kSelectAssistant, kAsstRefreshOwned, 0, true, trace);
      if (s.sub_phase == kSelectAssistant) {
        push_continuation(s, kSelectAssistant, kAsstRefreshOwned, 0);
      }
      return;
    default:
      return;
  }
}

namespace {

void legal_custom_market_actions(const ArnakStateData& s, std::vector<ActionId>* out) {
  const int p = s.current_player;
  const auto mode = static_cast<PendingMode>(s.pending_mode);
  const int disc = s.pending_discount;
  for (int slot = 0; slot < kMarketSlotsWithDeckTop; ++slot) {
    if (can_acquire_custom_market_slot(s, p, slot, mode, disc)) {
      out->push_back(encode_market_slot(slot));
    }
  }
  if (s.pending_optional != 0 || out->empty()) out->push_back(kActConfirmOrSkip);
}

void apply_custom_market_action(ArnakStateData& s, ActionId action, std::mt19937_64& rng,
                                ArnakExecTrace* trace) {
  const int p = s.current_player;
  const auto mode = static_cast<PendingMode>(s.pending_mode);
  const int disc = s.pending_discount;
  const int revealed_top = s.pending_target;

  auto rotate_unbought_top = [&]() {
    if (mode == kMarketFishingRod && action != encode_market_slot(6) && s.item_deck_count > 0) {
      const auto top = pop_deck_front_raw(s.item_deck, s.item_deck_count);
      if (top >= 0) s.item_deck[s.item_deck_count++] = top;
    } else if (mode == kMarketPrecisionCompass && action != encode_market_slot(7) &&
               s.artifact_deck_count > 0) {
      const auto top = pop_deck_front_raw(s.artifact_deck, s.artifact_deck_count);
      if (top >= 0) s.artifact_deck[s.artifact_deck_count++] = top;
    }
  };

  if (action == kActConfirmOrSkip) {
    rotate_unbought_top();
    advance_continuation(s, rng, trace);
    return;
  }

  const int slot = decode_market_slot(action);
  if (slot < 0 || slot >= kMarketSlotsWithDeckTop) return;

  int cid = kEmptyCard;
  bool is_art = is_artifact_market_slot(s, slot);
  if (slot < kMarketRowSize) {
    cid = s.card_row[slot];
  } else if (slot == 6) {
    const auto popped = pop_deck_front_raw(s.item_deck, s.item_deck_count);
    cid = (popped >= 0) ? popped : revealed_top;
  } else if (slot == 7) {
    const auto popped = pop_deck_front_raw(s.artifact_deck, s.artifact_deck_count);
    cid = (popped >= 0) ? popped : revealed_top;
  }
  if (cid < 0 || cid >= kNumCardInstances) return;

  rotate_unbought_top();

  int cost = 0;
  if (mode != kMarketFreeArtifact && mode != kMarketAirdrop && mode != kMarketMonkeyMedallion) {
    cost = std::max(0, static_cast<int>(card_instance_spec(cid).buy_cost) - std::max(0, disc));
  }
  add_res(s, p, is_art ? Resource::kCompass : Resource::kCoin, -cost);
  if (mode == kMarketNormalBuy) {
    s.main_action_done = 1;
    record_event(trace, kEvActionSummary, p, kCatBuyMarket, cid, slot);
  }
  if (slot < kMarketRowSize) refill_market_slot(s, slot, trace);

  clear_pending_registers(s);
  s.sub_phase = kTurnAction;

  if (is_art) {
    add_card_to_play_area(s, p, cid);
    resolve_card_effect(s, p, card_instance_spec(cid).design_id, true, rng, trace);
    if (s.sub_phase == kTurnAction) advance_continuation(s, rng, trace);
    return;
  }
  if (mode == kMarketAirdrop) {
    add_card_to_hand(s, p, cid);
    record_event(trace, kEvCardToHandPublic, p, cid);
  } else if (mode == kMarketMonkeyMedallion) {
    put_card_to_deck_top(s, p, cid, true, trace);
  } else {
    put_card_to_deck_bottom(s, p, cid, true, trace);
  }
  advance_continuation(s, rng, trace);
}

void legal_select_site_actions(const ArnakStateData& s, std::vector<ActionId>* out) {
  const int p = s.current_player;
  const auto mode = static_cast<PendingMode>(s.pending_mode);
  const int comps = s.resources[p][static_cast<int>(Resource::kCompass)];

  switch (mode) {
    case kPendNone: {
      TravelVec t_disc{};
      int c_disc = 0;
      card_dig_discover_discount(s.pending_target, &t_disc, &c_disc);
      for (int site = 0; site < kNumBoardSites; ++site) {
        const bool ok = (s.site_discovered[site] != 0)
                            ? can_dig_site(s, p, site, t_disc)
                            : can_discover_site(s, p, site, c_disc, t_disc);
        if (ok) out->push_back(encode_site_primary(site));
      }
      break;
    }
    case kSiteActivateCampsite:
      for (int site = 0; site < kNumCampsites; ++site) {
        if (s.pending_target == -2 && s.site_occupant[site] != -1) continue;
        if (s.pending_target >= 0 && site != s.pending_target) continue;
        if (can_activate_site_effect(s, p, 0, effective_site_tile(s, site))) {
          out->push_back(encode_site_primary(site));
        }
      }
      break;
    case kSiteStarChartsFirst:
    case kSiteStarChartsSecond:
      for (int site = 0; site < kNumCampsites; ++site) {
        if (mode == kSiteStarChartsSecond && site == s.pending_target) continue;
        if (can_activate_site_effect(s, p, 0, effective_site_tile(s, site))) {
          out->push_back(encode_site_primary(site));
        }
      }
      break;
    case kSiteActivateL1:
      for (int site = kL1SiteFirst; site < kL2SiteFirst; ++site) {
        if (s.site_discovered[site] != 0 &&
            can_activate_site_effect(s, p, 1, effective_site_tile(s, site))) {
          out->push_back(encode_site_primary(site));
        }
      }
      break;
    case kSiteActivateOccupied:
      for (int site = 0; site < kNumBoardSites; ++site) {
        if (s.site_occupant[site] != p) continue;
        const int tier = board_site_slots()[static_cast<std::size_t>(site)].tier;
        if ((tier < 2 || comps >= 2) &&
            can_activate_site_effect(s, p, tier, effective_site_tile(s, site))) {
          out->push_back(encode_site_primary(site));
        }
      }
      break;
    case kSitePlaceWorkerFree:
      if (s.free_archaeologists[p] > 0) {
        for (int site = 0; site < kNumCampsites; ++site) {
          if (s.site_occupant[site] == -1 &&
              can_activate_site_effect(s, p, 0, effective_site_tile(s, site))) {
            out->push_back(encode_site_primary(site));
          }
        }
      }
      break;
    case kSiteCrownPickSource:
      for (int site = 0; site < kNumBoardSites; ++site) {
        if (s.site_occupant[site] == p && s.site_guardian[site] >= 0) {
          out->push_back(encode_site_secondary(site));
        }
      }
      break;
    case kSiteCrownPickDest:
      for (int site = 0; site < kL2SiteFirst; ++site) {
        const int tier = board_site_slots()[static_cast<std::size_t>(site)].tier;
        if (s.site_discovered[site] != 0 && s.site_occupant[site] == -1 &&
            s.site_guardian[site] < 0 &&
            can_activate_site_effect(s, p, tier, effective_site_tile(s, site))) {
          out->push_back(encode_site_primary(site));
        }
      }
      break;
    case kSiteOcarinaRecall:
      for (int site = 0; site < kNumBoardSites; ++site) {
        if (s.site_occupant[site] == p) out->push_back(encode_site_primary(site));
      }
      break;
    case kSiteRelocatePickSource:
      for (int site = 0; site < kNumBoardSites; ++site) {
        if (s.site_occupant[site] == p) out->push_back(encode_site_secondary(site));
      }
      break;
    case kSiteRelocatePickDest: {
      const int max_tier = s.pending_flags;
      for (int site = 0; site < kNumBoardSites; ++site) {
        const int tier = board_site_slots()[static_cast<std::size_t>(site)].tier;
        if (tier <= max_tier && s.site_discovered[site] != 0 && s.site_occupant[site] == -1 &&
            can_activate_site_effect(s, p, tier, effective_site_tile(s, site))) {
          out->push_back(encode_site_primary(site));
        }
      }
      break;
    }
    case kSiteBearTrap:
      for (int site = 0; site < kNumBoardSites; ++site) {
        if (s.site_guardian[site] >= 0 &&
            (s.site_occupant[site] == -1 || s.site_occupant[site] == p)) {
          out->push_back(encode_site_secondary(site));
        }
      }
      break;
    case kSiteFreeOvercomeGuardian:
      for (int site = 0; site < kNumBoardSites; ++site) {
        if (s.site_occupant[site] == p && s.site_guardian[site] >= 0) {
          out->push_back(encode_site_secondary(site));
        }
      }
      break;
    default:
      break;
  }
  if (s.pending_optional != 0 || out->empty()) out->push_back(kActConfirmOrSkip);
}

void apply_select_site_action(ArnakStateData& s, ActionId action, std::mt19937_64& rng,
                              ArnakExecTrace* trace) {
  const int p = s.current_player;
  if (action == kActConfirmOrSkip) {
    advance_continuation(s, rng, trace);
    return;
  }

  const auto mode = static_cast<PendingMode>(s.pending_mode);
  const int pri = decode_site_primary(action);
  const int sec = decode_site_secondary(action);

  switch (mode) {
    case kPendNone: {
      if (pri < 0) return;
      TravelVec t_disc{};
      int c_disc = 0;
      card_dig_discover_discount(s.pending_target, &t_disc, &c_disc);
      clear_pending_registers(s);
      s.sub_phase = kTurnAction;
      if (s.site_discovered[pri] != 0) {
        start_dig_site(s, p, pri, t_disc, rng, trace);
      } else {
        start_discover_site(s, p, pri, c_disc, t_disc, rng, trace);
      }
      return;
    }
    case kSiteActivateCampsite:
    case kSiteStarChartsSecond:
      if (pri < 0 || pri >= kNumCampsites) return;
      clear_pending_registers(s);
      s.sub_phase = kTurnAction;
      resolve_site_tile_effect(s, p, 0, effective_site_tile(s, pri), rng, trace);
      if (s.sub_phase == kTurnAction) advance_continuation(s, rng, trace);
      return;
    case kSiteStarChartsFirst:
      if (pri < 0 || pri >= kNumCampsites) return;
      if (s.pending_target != 0) {
        add_res(s, p, Resource::kCoin, -1);
      }
      clear_pending_registers(s);
      s.sub_phase = kTurnAction;
      push_continuation_front(s, kSelectSite, kSiteStarChartsSecond, pri);
      resolve_site_tile_effect(s, p, 0, effective_site_tile(s, pri), rng, trace);
      if (s.sub_phase == kTurnAction) advance_continuation(s, rng, trace);
      return;
    case kSiteActivateL1:
      if (pri < kL1SiteFirst || pri >= kL2SiteFirst) return;
      clear_pending_registers(s);
      s.sub_phase = kTurnAction;
      resolve_site_tile_effect(s, p, 1, effective_site_tile(s, pri), rng, trace);
      if (s.sub_phase == kTurnAction) advance_continuation(s, rng, trace);
      return;
    case kSiteActivateOccupied: {
      if (pri < 0) return;
      const int tier = board_site_slots()[static_cast<std::size_t>(pri)].tier;
      if (tier == 2) add_res(s, p, Resource::kCompass, -2);
      clear_pending_registers(s);
      s.sub_phase = kTurnAction;
      resolve_site_tile_effect(s, p, tier, effective_site_tile(s, pri), rng, trace);
      if (s.sub_phase == kTurnAction) advance_continuation(s, rng, trace);
      return;
    }
    case kSitePlaceWorkerFree:
      if (pri < 0 || pri >= kNumCampsites || s.free_archaeologists[p] <= 0) return;
      --s.free_archaeologists[p];
      s.site_occupant[pri] = static_cast<std::int8_t>(p);
      clear_pending_registers(s);
      s.sub_phase = kTurnAction;
      push_continuation_front(s, kSelectSite, kSiteActivateCampsite, pri);
      resolve_site_tile_effect(s, p, 0, effective_site_tile(s, pri), rng, trace);
      if (s.sub_phase == kTurnAction) advance_continuation(s, rng, trace);
      return;
    case kSiteCrownPickSource:
      if (sec < 0) return;
      s.pending_mode = kSiteCrownPickDest;
      s.pending_source = static_cast<std::int8_t>(sec);
      s.pending_optional = 0;
      return;
    case kSiteCrownPickDest: {
      if (pri < 0 || pri >= kL2SiteFirst) return;
      const int src = s.pending_source;
      if (src >= 0 && src < kNumBoardSites) {
        s.site_guardian[pri] = s.site_guardian[src];
        s.site_guardian[src] = -1;
      }
      const int tier = board_site_slots()[static_cast<std::size_t>(pri)].tier;
      clear_pending_registers(s);
      s.sub_phase = kTurnAction;
      resolve_site_tile_effect(s, p, tier, effective_site_tile(s, pri), rng, trace);
      if (s.sub_phase == kTurnAction) advance_continuation(s, rng, trace);
      return;
    }
    case kSiteOcarinaRecall:
      if (pri < 0 || s.site_occupant[pri] != p) return;
      s.site_occupant[pri] = -1;
      ++s.free_archaeologists[p];
      advance_continuation(s, rng, trace);
      return;
    case kSiteRelocatePickSource:
      if (sec < 0) return;
      s.pending_mode = kSiteRelocatePickDest;
      s.pending_source = static_cast<std::int8_t>(sec);
      s.pending_optional = 0;
      return;
    case kSiteRelocatePickDest: {
      if (pri < 0) return;
      const int src = s.pending_source;
      if (src >= 0 && src < kNumBoardSites && s.site_occupant[src] == p) {
        s.site_occupant[src] = -1;
        s.site_occupant[pri] = static_cast<std::int8_t>(p);
      }
      const int tier = board_site_slots()[static_cast<std::size_t>(pri)].tier;
      clear_pending_registers(s);
      s.sub_phase = kTurnAction;
      resolve_site_tile_effect(s, p, tier, effective_site_tile(s, pri), rng, trace);
      if (s.sub_phase == kTurnAction) advance_continuation(s, rng, trace);
      return;
    }
    case kSiteBearTrap:
    case kSiteFreeOvercomeGuardian:
      if (sec < 0) return;
      clear_pending_registers(s);
      s.sub_phase = kTurnAction;
      complete_overcome_guardian(s, p, sec, rng, trace);
      return;
    default:
      advance_continuation(s, rng, trace);
      return;
  }
}

void legal_select_exiled_item_actions(const ArnakStateData& s, std::vector<ActionId>* out) {
  const int p = s.current_player;
  if (total_owned_cards(s, p) < kSafeMaxOwnedCards) {
    for (int i = 0; i < s.exile_count; ++i) {
      const int cid = s.exile_cards[i];
      if (cid >= 0 && card_instance_spec(cid).kind == CardKind::kItem) {
        out->push_back(encode_card_primary(cid));
      }
    }
  }
  if (s.pending_optional != 0 || out->empty()) out->push_back(kActConfirmOrSkip);
}

void apply_select_exiled_item_action(ArnakStateData& s, ActionId action, std::mt19937_64& rng,
                                     ArnakExecTrace* trace) {
  const int p = s.current_player;
  if (action != kActConfirmOrSkip) {
    const int cid = decode_card_primary(action);
    if (cid >= 0 && remove_card_from_exile(s, cid)) {
      put_card_to_deck_bottom(s, p, cid, true, trace);
    }
  }
  advance_continuation(s, rng, trace);
}

void legal_army_knife_actions(const ArnakStateData& s, std::vector<ActionId>* out) {
  const int p = s.current_player;
  for (int opt = 0; opt < 4; ++opt) {
    if ((s.pending_mask & (1U << opt)) != 0U) continue;
    if (opt == 0 && !has_exilable_card_or_tile(s, p, true, true)) continue;
    out->push_back(encode_army_knife_option(opt));
  }
  if (out->empty()) out->push_back(kActConfirmOrSkip);
}

void apply_army_knife_action(ArnakStateData& s, ActionId action, std::mt19937_64& rng,
                             ArnakExecTrace* trace) {
  const int p = s.current_player;
  if (action == kActConfirmOrSkip) {
    advance_continuation(s, rng, trace);
    return;
  }
  const int opt = decode_army_knife_option(action);
  if (opt < 0 || opt >= 4) return;
  if (opt == 1) add_res(s, p, Resource::kCoin, 1);
  if (opt == 2) add_res(s, p, Resource::kCompass, 1);
  if (opt == 3) add_res(s, p, Resource::kTablet, 1);
  s.pending_mask = static_cast<std::uint8_t>(s.pending_mask | (1U << opt));
  ++s.pending_count;
  if (s.pending_count >= 2) {
    const bool want_exile = (s.pending_mask & 1U) != 0U;
    clear_pending_registers(s);
    s.sub_phase = kTurnAction;
    if (want_exile) enter_or_queue_subphase(s, kExileCard, kPendNone, 2, true, trace);
    if (s.sub_phase == kTurnAction) advance_continuation(s, rng, trace);
  }
}

void legal_earring_actions(const ArnakStateData& s, bool is_top_step, std::vector<ActionId>* out) {
  const int p = s.current_player;
  for (int i = 0; i < kMaxPendingPrivate; ++i) {
    const int cid = s.pending_private_cards[p][i];
    if (cid >= 0) out->push_back(encode_card_secondary(cid));
  }
  if (is_top_step || out->empty()) out->push_back(kActConfirmOrSkip);
}

void apply_earring_action(ArnakStateData& s, bool is_top_step, ActionId action,
                          std::mt19937_64& rng, ArnakExecTrace* trace) {
  const int p = s.current_player;
  const int chosen = (action == kActConfirmOrSkip) ? -1 : decode_card_secondary(action);
  std::array<std::int8_t, kMaxPendingPrivate> rem{};
  int rem_cnt = 0;
  bool matched = false;
  for (int i = 0; i < kMaxPendingPrivate; ++i) {
    const std::int8_t cid = s.pending_private_cards[p][i];
    if (cid < 0) continue;
    if (!matched && cid == chosen) {
      matched = true;
    } else {
      rem[static_cast<std::size_t>(rem_cnt++)] = cid;
    }
  }

  if (!is_top_step) {
    if (matched) add_card_to_hand(s, p, chosen);
    clear_pending_private(s, p);
    if (s.pending_target == 77 && rem_cnt > 0) {
      for (int i = 0; i < rem_cnt; ++i) s.pending_private_cards[p][i] = rem[static_cast<std::size_t>(i)];
      s.sub_phase = kEarringTop;
      s.pending_optional = 1;
      return;
    }
    for (int i = 0; i < rem_cnt; ++i) {
      add_card_to_play_area(s, p, rem[static_cast<std::size_t>(i)]);
      record_event(trace, kEvCardPlayed, p, rem[static_cast<std::size_t>(i)]);
    }
    advance_continuation(s, rng, trace);
    return;
  }

  if (matched) put_card_to_deck_top(s, p, chosen, false, trace);
  for (int i = 0; i < rem_cnt; ++i) {
    add_card_to_play_area(s, p, rem[static_cast<std::size_t>(i)]);
    record_event(trace, kEvCardPlayed, p, rem[static_cast<std::size_t>(i)]);
  }
  clear_pending_private(s, p);
  advance_continuation(s, rng, trace);
}

void legal_discounted_research_actions(const ArnakStateData& s, std::vector<ActionId>* out) {
  const int p = s.current_player;
  const std::uint8_t flags = s.pending_flags;
  const auto& track = temple_track(static_cast<TempleId>(s.temple_id));
  for (int n = 0; n < track.num_nodes; ++n) {
    if ((flags & 1U) == 0U && can_advance_research(s, p, false, n, flags)) {
      out->push_back(encode_research_mag(n));
    }
    if (can_advance_research(s, p, true, n, flags)) {
      out->push_back(encode_research_note(n));
    }
  }
  if ((flags & 1U) == 0U) {
    for (int st = 0; st < kNumTempleStacks; ++st) {
      if (can_buy_temple_tile(s, p, st, flags)) out->push_back(encode_temple_tile(st));
    }
  }
  if (s.pending_optional != 0 || out->empty()) out->push_back(kActConfirmOrSkip);
}

void apply_discounted_research_action(ArnakStateData& s, ActionId action, std::mt19937_64& rng,
                                      ArnakExecTrace* trace) {
  const int p = s.current_player;
  const std::uint8_t flags = s.pending_flags;
  if (action == kActConfirmOrSkip) {
    advance_continuation(s, rng, trace);
    return;
  }
  clear_pending_registers(s);
  s.sub_phase = kTurnAction;
  if (int n = decode_research_mag(action); n >= 0) {
    advance_research(s, p, false, n, flags, rng, trace);
  } else if (int nn = decode_research_note(action); nn >= 0) {
    advance_research(s, p, true, nn, flags, rng, trace);
  } else if (int st = decode_temple_tile(action); st >= 0) {
    buy_temple_tile(s, p, st, flags, rng, trace);
  }
}

}  // namespace
}  // namespace rules_internal

namespace rules_internal {
namespace {

void legal_turn_actions(const ArnakStateData& s, std::vector<ActionId>* out) {
  const int p = s.current_player;

  // 1. Hand cards (normal effect & pass-alt effect)
  for (int i = 0; i < s.hand_count[p]; ++i) {
    const int cid = s.hand[p][i];
    if (cid < 0) continue;
    if (can_play_card_effect(s, p, cid, false)) out->push_back(encode_card_primary(cid));
    if (can_play_card_effect(s, p, cid, true)) out->push_back(encode_card_secondary(cid));
  }

  // 2. Main actions (only when main_action_done == 0)
  if (s.main_action_done == 0) {
    for (int slot = 0; slot < kMarketRowSize; ++slot) {
      if (can_acquire_custom_market_slot(s, p, slot, kMarketNormalBuy, 0)) {
        out->push_back(encode_market_slot(slot));
      }
    }
    for (int site = 0; site < kNumBoardSites; ++site) {
      if (s.site_discovered[site] != 0) {
        if (can_dig_site(s, p, site)) out->push_back(encode_site_primary(site));
      } else if (can_discover_site(s, p, site)) {
        out->push_back(encode_site_primary(site));
      }
      if (can_overcome_guardian_at_site(s, p, site, false)) {
        out->push_back(encode_site_secondary(site));
      }
    }
    const auto& track = temple_track(static_cast<TempleId>(s.temple_id));
    for (int n = 0; n < track.num_nodes; ++n) {
      if (can_advance_research(s, p, false, n, 0)) out->push_back(encode_research_mag(n));
      if (can_advance_research(s, p, true, n, 0)) out->push_back(encode_research_note(n));
    }
    for (int st = 0; st < kNumTempleStacks; ++st) {
      if (can_buy_temple_tile(s, p, st, 0)) out->push_back(encode_temple_tile(st));
    }
    out->push_back(kActPassRound);
  } else {
    out->push_back(kActConfirmOrSkip);
  }

  // 3. Assistants (free assistants 0..10 anytime; Outfitter #11 checked by can_use_owned_assistant)
  for (int i = 0; i < s.player_assistant_count[p]; ++i) {
    const int aid = s.player_assistants[p][i];
    if (aid < 0) continue;
    if (can_use_owned_assistant(s, p, aid, false)) out->push_back(encode_assistant_primary(aid));
    if (can_use_owned_assistant(s, p, aid, true)) out->push_back(encode_assistant_secondary(aid));
  }

  // 4. Free Guardian Boons & Free Idol Slot Placements
  for (int i = 0; i < s.player_guardian_count[p]; ++i) {
    const int gid = s.player_guardians[p][i];
    if (gid >= 0 && can_use_guardian_boon(s, p, gid)) out->push_back(encode_guardian_boon(gid));
  }
  for (int eff = 0; eff < kNumIdolBoardEffects; ++eff) {
    if (can_place_idol_slot(s, p, eff)) out->push_back(encode_place_idol_slot(eff));
  }
}

void apply_turn_action(ArnakStateData& s, ActionId action, std::mt19937_64& rng,
                       ArnakExecTrace* trace) {
  const int p = s.current_player;

  if (action == kActPassRound) {
    pass_player_for_round(s, p, rng, trace);
    return;
  }
  if (action == kActConfirmOrSkip) {
    end_player_turn(s, rng, trace);
    return;
  }

  const int c_pri = decode_card_primary(action);
  const int c_sec = decode_card_secondary(action);
  if (c_pri >= 0 || c_sec >= 0) {
    const bool is_pass_alt = (c_sec >= 0);
    const int cid = is_pass_alt ? c_sec : c_pri;
    if (!remove_card_from_hand(s, p, cid)) return;
    const auto& spec = card_instance_spec(cid);
    if (spec.kind == CardKind::kArtifact) add_res(s, p, Resource::kTablet, -1);
    if (spec.exiles_self_on_play) {
      add_card_to_exile(s, cid);
      record_event(trace, kEvCardExiled, p, cid, 1);
    } else {
      add_card_to_play_area(s, p, cid);
      record_event(trace, kEvCardPlayed, p, cid);
    }
    record_event(trace, kEvActionSummary, p, kCatPlayCard, cid, is_pass_alt ? 1 : 0);
    if (is_pass_alt) {
      s.main_action_done = 1;
      if (spec.design_id == 14) add_res(s, p, Resource::kCompass, 3);
      if (spec.design_id == 21) add_res(s, p, Resource::kCoin, 3);
      if (spec.design_id == 65) add_res(s, p, Resource::kJewel, 1);
      pass_player_for_round(s, p, rng, trace);
      return;
    }
    const bool was_main = !spec.has_free_effect;
    if (was_main) s.main_action_done = 1;
    resolve_card_effect(s, p, spec.design_id, false, rng, trace);
    if (s.sub_phase == kTurnAction) finish_main_or_free_step(s, was_main, rng, trace);
    return;
  }

  if (const int slot = decode_market_slot(action); slot >= 0 && slot < kMarketRowSize) {
    s.pending_mode = kMarketNormalBuy;
    s.pending_discount = 0;
    apply_custom_market_action(s, action, rng, trace);
    return;
  }
  if (const int site = decode_site_primary(action); site >= 0) {
    if (s.site_discovered[site] != 0) {
      start_dig_site(s, p, site, {0, 0, 0, 0}, rng, trace);
    } else {
      start_discover_site(s, p, site, 0, {0, 0, 0, 0}, rng, trace);
    }
    return;
  }
  if (const int site = decode_site_secondary(action); site >= 0) {
    start_overcome_guardian(s, p, site, false, rng, trace);
    return;
  }
  if (const int n = decode_research_mag(action); n >= 0) {
    advance_research(s, p, false, n, 0, rng, trace);
    return;
  }
  if (const int n = decode_research_note(action); n >= 0) {
    advance_research(s, p, true, n, 0, rng, trace);
    return;
  }
  if (const int st = decode_temple_tile(action); st >= 0) {
    buy_temple_tile(s, p, st, 0, rng, trace);
    return;
  }
  if (const int aid = decode_assistant_primary(action); aid >= 0) {
    use_owned_assistant(s, p, aid, false, rng, trace);
    return;
  }
  if (const int aid = decode_assistant_secondary(action); aid >= 0) {
    use_owned_assistant(s, p, aid, true, rng, trace);
    return;
  }
  if (const int gid = decode_guardian_boon(action); gid >= 0) {
    use_guardian_boon(s, p, gid, rng, trace);
    return;
  }
  if (const int eff = decode_place_idol_slot(action); eff >= 0) {
    place_idol_slot(s, p, eff, rng, trace);
    return;
  }
}

}  // namespace

void collect_legal_actions(const ArnakStateData& s, std::vector<ActionId>* out) {
  out->clear();
  if (s.game_over != 0) return;

  switch (static_cast<SubPhase>(s.sub_phase)) {
    case kTurnAction:
      legal_turn_actions(s, out);
      break;
    case kPayTravel:
      legal_pay_travel_actions(s, out);
      break;
    case kExileCard:
      legal_exile_card_actions(s, out);
      break;
    case kDiscardCard:
      legal_discard_card_actions(s, out);
      break;
    case kSelectMarketCard:
      legal_custom_market_actions(s, out);
      break;
    case kSelectExiledItem:
      legal_select_exiled_item_actions(s, out);
      break;
    case kResourceUpgrade:
      legal_resource_upgrade_actions(s, out);
      break;
    case kSelectAssistant:
      legal_select_assistant_actions(s, out);
      break;
    case kSelectSite:
      legal_select_site_actions(s, out);
      break;
    case kArmyKnife:
      legal_army_knife_actions(s, out);
      break;
    case kSelectResearchBonus:
      if (s.pending_source == kResearchDiscountSourceTag) {
        legal_discounted_research_actions(s, out);
      } else {
        legal_select_research_bonus_actions(s, out);
      }
      break;
    case kEarringKeep:
      legal_earring_actions(s, false, out);
      break;
    case kEarringTop:
      legal_earring_actions(s, true, out);
      break;
    case kRoundEndKeep:
      legal_round_end_keep_actions(s, out);
      break;
    case kBinaryChoice:
      if (s.pending_mode == kBinaryOstrichFeather) {
        out->push_back(encode_binary_choice(0));
        out->push_back(encode_binary_choice(1));
        if (s.pending_optional != 0) out->push_back(kActConfirmOrSkip);
      } else {
        legal_core_binary_choice_actions(s, out);
      }
      break;
  }

  if (out->empty()) out->push_back(kActConfirmOrSkip);
  std::sort(out->begin(), out->end());
  out->erase(std::unique(out->begin(), out->end()), out->end());
}

void dispatch_action(ArnakStateData& s, ActionId action, std::mt19937_64& rng,
                     ArnakExecTrace* trace) {
  if (s.game_over != 0) return;
  const int p = s.current_player;
  ++s.step_count;

  switch (static_cast<SubPhase>(s.sub_phase)) {
    case kTurnAction:
      apply_turn_action(s, action, rng, trace);
      return;
    case kPayTravel:
      if (action == kActConfirmOrSkip) {
        advance_continuation(s, rng, trace);
      } else {
        apply_pay_travel_action(s, action, rng, trace);
      }
      return;
    case kExileCard:
      apply_exile_card_action(s, action, rng, trace);
      return;
    case kDiscardCard:
      apply_discard_card_action(s, action, rng, trace);
      return;
    case kSelectMarketCard:
      apply_custom_market_action(s, action, rng, trace);
      return;
    case kSelectExiledItem:
      apply_select_exiled_item_action(s, action, rng, trace);
      return;
    case kResourceUpgrade:
      apply_resource_upgrade_action(s, action, rng, trace);
      return;
    case kSelectAssistant: {
      int horn_slot = -1;
      std::int8_t horn_gold = 0;
      if (s.pending_mode == kAsstHornPickSupply && action != kActConfirmOrSkip) {
        horn_slot = find_owned_assistant_slot(s, p, s.pending_source);
        if (horn_slot >= 0) horn_gold = s.player_assistant_gold[p][horn_slot];
      }
      apply_select_assistant_action(s, action, rng, trace);
      if (horn_slot >= 0) s.player_assistant_gold[p][horn_slot] = horn_gold;
      return;
    }
    case kSelectSite:
      apply_select_site_action(s, action, rng, trace);
      return;
    case kArmyKnife:
      apply_army_knife_action(s, action, rng, trace);
      return;
    case kSelectResearchBonus:
      if (s.pending_source == kResearchDiscountSourceTag) {
        apply_discounted_research_action(s, action, rng, trace);
      } else {
        apply_select_research_bonus_action(s, action, rng, trace);
      }
      return;
    case kEarringKeep:
      apply_earring_action(s, false, action, rng, trace);
      return;
    case kEarringTop:
      apply_earring_action(s, true, action, rng, trace);
      return;
    case kRoundEndKeep:
      apply_round_end_keep_action(s, action, rng, trace);
      return;
    case kBinaryChoice:
      if (s.pending_mode == kBinaryOstrichFeather) {
        if (action == kActConfirmOrSkip) {
          advance_continuation(s, rng, trace);
        } else {
          const int c = decode_binary_choice(action);
          begin_discounted_research(s, p, (c == 0) ? 4U : 8U, true);
          if (s.sub_phase == kTurnAction) advance_continuation(s, rng, trace);
        }
      } else if (!apply_core_binary_choice_action(s, action, rng, trace)) {
        advance_continuation(s, rng, trace);
      }
      return;
  }
}

void arnak_viz_reveal_slot_to(IGameState& state, const char* field,
                              std::initializer_list<int> idx, int player) {
  viz::reveal_slot_to(state, field, idx, player);
}

}  // namespace rules_internal

// ---- ArnakRules (IGameRules implementation) ----------------------------------------------------

bool ArnakRules::validate_action(const IGameState& state, ActionId action) const {
  const auto actions = legal_actions(state);
  return std::binary_search(actions.begin(), actions.end(), action);
}

std::vector<ActionId> ArnakRules::legal_actions(const IGameState& state) const {
  const auto& as = checked_cast<const ArnakState>(state);
  std::vector<ActionId> actions;
  actions.reserve(48);
  rules_internal::collect_legal_actions(as.data(), &actions);
  return actions;
}

std::vector<ChanceOutcome> ArnakRules::enumerate_after_action(const IGameState& /*state*/,
                                                              ActionId /*action*/) const {
  return {};
}

ActionId ArnakRules::public_action(const IGameState& state_before, ActionId action) const {
  const auto& s = checked_cast<const ArnakState>(state_before).data();
  if ((s.sub_phase == kRoundEndKeep || s.sub_phase == kEarringKeep || s.sub_phase == kEarringTop) &&
      action != kActConfirmOrSkip) {
    return -1;
  }
  return action;
}

void ArnakRules::apply_action_with_trace(ArnakState& state, ActionId action, std::mt19937_64& rng,
                                         ArnakExecTrace* trace) const {
  rules_internal::dispatch_action(state.mutable_data(), action, rng, trace);
}

void ArnakRules::do_action_fast_impl(IGameState& state, ActionId action,
                                     std::mt19937_64& rng) const {
  auto& as = checked_cast<ArnakState>(state);
  apply_action_with_trace(as, action, rng, nullptr);
}

UndoToken ArnakRules::do_action_deterministic_impl(IGameState& state, ActionId action) const {
  auto& as = checked_cast<ArnakState>(state);
  as.push_undo_snapshot();
  UndoToken tok;
  tok.undo_depth = as.undo_depth();
  std::mt19937_64 det_rng(0xA24A4B3250ULL ^ static_cast<std::uint64_t>(as.data().step_count));
  do_action_fast_impl(state, action, det_rng);
  return tok;
}

void ArnakRules::undo_action_impl(IGameState& state, const UndoToken& token) const {
  auto& as = checked_cast<ArnakState>(state);
  as.pop_undo_snapshot(token.undo_depth);
}

}  // namespace board_ai::arnak
