#include "brass_encoder.h"

#include <algorithm>
#include <array>
#include <cstddef>

#include "brass_rules.h"
#include "brass_belief.h"
#include "brass_state.h"

namespace board_ai::brass {

namespace {

inline std::size_t at(int i) { return static_cast<std::size_t>(i); }

inline float clampf(float v, float lo, float hi) { return std::max(lo, std::min(hi, v)); }

}  // namespace

BrassTokenEncoder::BrassTokenEncoder() {
  layout_.variable_tokens = true;
  layout_.token_positions = false;
  layout_.token_dim = kTokenDim;
  layout_.num_token_types = kNumTokenTypes;
  layout_.num_entity_ids = kNumEntityIds;
  layout_.num_pointer_heads = kNumPointerHeads;
  layout_.action_token.assign(at(kActionSpace), -1);
  layout_.action_head.assign(at(kActionSpace), -1);
  layout_.num_anchor_ids = kNumAnchors;
  layout_.anchor_action.assign(at(kNumAnchors * kNumPointerHeads), -1);
  layout_.relation_key_column = kRelKeyCol;
  layout_.relation_link_column = kRelLinkCol;
  layout_.relation_link_count = kRelLinkCount;
  layout_.relation_max_id = kRelMaxId;
  layout_.graph_sparse_mask = true;
  layout_.global_token_types = kGlobalTokenTypes;

  auto bind = [&](int anchor_idx, int head, int action) {
    layout_.anchor_action[at(anchor_idx * kNumPointerHeads + head)] = action;
  };

  // Global anchor: top-level actions 0..6, UseMerchantBeer (126), Done (127).
  for (int a = 0; a < 7; ++a) bind(kAnchorGlobal, a, a);
  bind(kAnchorGlobal, 7, kActUseMerchantBeer);
  bind(kAnchorGlobal, 8, kActDone);

  for (int ind = 0; ind < kNumIndustries; ++ind) bind(kAnchorIndBase + ind, 0, kActIndBase + ind);
  for (int ms = 0; ms < kNumMerchantSlots; ++ms) bind(kAnchorMerchBase + ms, 0, kActMerchBase + ms);
  for (int s = 0; s < kNumBoardSlots; ++s) bind(kAnchorSlotBase + s, 0, kActSlotBase + s);
  for (int l = 0; l < kNumLinks; ++l) bind(kAnchorLinkBase + l, 0, kActLinkBase + l);
  for (int k = 0; k < kNumCardKinds; ++k) bind(kAnchorCardBase + k, 0, kActCardBase + k);
}

std::string BrassTokenEncoder::layout_json() {
  return "{\"token_dim\":48,\"header\":4,"
         "\"header_fields\":[\"valid\",\"entity\",\"anchor\",\"type\"],"
         "\"num_heads\":9,\"relation_key_column\":44,\"relation_link_column\":45,"
         "\"relation_link_count\":3,\"relation_max_id\":34,"
         "\"graph_sparse_mask\":true,\"global_token_types\":3,"
         "\"types\":[\"global\",\"player\",\"industry\",\"location\",\"merchant_slot\","
         "\"board_slot\",\"link\",\"hand_card\"]}";
}

void BrassTokenEncoder::encode_features(const IGameState& masked_state, int perspective_player,
                                        const IBeliefTracker* tracker,
                                        std::vector<float>* out) const {
  const auto& st = checked_cast<BrassState>(masked_state);
  const auto& d = st.data;
  const int me = perspective_player;
  const int opp = 1 - me;
  const auto* tr = dynamic_cast<const BrassBeliefTracker*>(tracker);

  out->clear();
  out->reserve(140 * kTokenDim);

  auto push_token = [&](int entity_id, int anchor_1based, int type_id, int rel_key,
                        int link0, int link1, int link2) -> float* {
    const std::size_t off = out->size();
    out->resize(off + kTokenDim, 0.0f);
    float* t = out->data() + off;
    t[0] = 1.0f;
    t[1] = static_cast<float>(entity_id);
    t[2] = static_cast<float>(anchor_1based);
    t[3] = static_cast<float>(type_id);
    t[kRelKeyCol] = static_cast<float>(rel_key);
    t[kRelLinkCol + 0] = static_cast<float>(link0);
    t[kRelLinkCol + 1] = static_cast<float>(link1);
    t[kRelLinkCol + 2] = static_cast<float>(link2);
    return t + kHeader;
  };

  // Precompute shared public board summaries (never reads opponent hand / deck / face-down!).
  const std::uint32_t my_net = player_network_mask(d, me);
  const std::uint32_t opp_net = player_network_mask(d, opp);
  const std::uint32_t merch_reach = connected_mask(
      d, (1u << kLocShrewsbury) | (1u << kLocGloucester) | (1u << kLocOxford) |
             (1u << kLocWarrington) | (1u << kLocNottingham));

  // Distance to nearest unflipped coal mine from every location (multi-source BFS from coal mines).
  std::uint32_t coal_mine_locs = 0;
  for (int s = 0; s < kNumBoardSlots; ++s) {
    if (d.slot_owner[at(s)] >= 0 && d.slot_industry[at(s)] == kIndCoalMine && d.slot_resources[at(s)] > 0) {
      coal_mine_locs |= (1u << kBoardSlots[at(s)].town);
    }
  }
  const auto coal_dist = coal_mine_locs ? distances_from(d, coal_mine_locs)
                                        : [] { std::array<std::int8_t, kNumLocations> a; a.fill(-1); return a; }();

  // Per-player board counts & current link/tile VP preview.
  std::array<std::array<int, kNumIndustries>, kNumPlayers> built_cnt{}, flipped_cnt{};
  std::array<int, kNumPlayers> cur_tile_vp{}, cur_unflipped_vp{}, cur_link_vp{}, cur_pot_link_vp{};
  std::array<int, kNumPlayers> own_beer{}, waiting_sell{};
  for (int s = 0; s < kNumBoardSlots; ++s) {
    const int owner = d.slot_owner[at(s)];
    if (owner < 0) continue;
    const int ind = d.slot_industry[at(s)];
    const int lv = d.slot_level[at(s)];
    const auto& sp = tile_spec(ind, lv);
    built_cnt[at(owner)][at(ind)] += 1;
    if (d.slot_flipped[at(s)]) {
      flipped_cnt[at(owner)][at(ind)] += 1;
      cur_tile_vp[at(owner)] += sp.vp;
    } else {
      cur_unflipped_vp[at(owner)] += sp.vp;
      if (is_sellable_industry(ind)) waiting_sell[at(owner)] += 1;
    }
    if (ind == kIndBrewery) own_beer[at(owner)] += d.slot_resources[at(s)];
  }
  for (int l = 0; l < kNumLinks; ++l) {
    const int owner = d.link_owner[at(l)];
    if (owner < 0) continue;
    const auto& lk = kLinks[at(l)];
    for (int i = 0; i < lk.num_ends; ++i) {
      cur_link_vp[at(owner)] += link_icons_at(d, lk.ends[at(i)], false);
      cur_pot_link_vp[at(owner)] += link_icons_at(d, lk.ends[at(i)], true);
    }
  }

  // Per-card-kind public discard counts & my hand counts (strictly perspective_player).
  std::array<int, kNumCardKinds> disc_kind_cnt{}, my_kind_cnt{};
  for (int c = 0; c < kDeckSize; ++c) {
    const int k = kCardIdToKind[at(c)];
    if (d.public_discard[at(c)] == 1) disc_kind_cnt[at(k)] += 1;
    if (d.hand_cards[at(me)][at(c)] == 1) my_kind_cnt[at(k)] += 1;
  }
  my_kind_cnt[kCardKindWildLoc] = d.wild_loc_in_hand[at(me)];
  my_kind_cnt[kCardKindWildInd] = d.wild_ind_in_hand[at(me)];

  // ---- 0. Global Token (1 token, Star-Global Hub) ----
  {
    float* f = push_token(kEntGlobal, 1 + kAnchorGlobal, kTypeGlobal, 0, 0, 0, 0);
    const int rounds_left_era = std::max(0, kRoundsPerEra - static_cast<int>(d.round));
    const int rounds_left_total = rounds_left_era + (d.era == kEraCanal ? kRoundsPerEra : 0);
    f[0] = (d.era == kEraRail) ? 1.0f : 0.0f;
    f[1] = static_cast<float>(d.round) / static_cast<float>(kRoundsPerEra);
    f[2] = static_cast<float>(rounds_left_era) / static_cast<float>(kRoundsPerEra);
    f[3] = static_cast<float>(rounds_left_total) / static_cast<float>(2 * kRoundsPerEra);
    f[4] = static_cast<float>(d.actions_left) / 2.0f;
    f[5] = (d.current_player == me) ? 1.0f : 0.0f;
    f[6] = (d.turn_order[0] == me) ? 1.0f : 0.0f;
    f[7] = static_cast<float>(d.turn_pos);
    f[8] = static_cast<float>(d.coal_market) / static_cast<float>(kCoalMarketCap);
    f[9] = static_cast<float>(coal_buy_price(d.coal_market)) / 8.0f;
    f[10] = static_cast<float>(d.iron_market) / static_cast<float>(kIronMarketCap);
    f[11] = static_cast<float>(iron_buy_price(d.iron_market)) / 6.0f;
    f[12] = static_cast<float>(d.wild_loc_pool) / 4.0f;
    f[13] = static_cast<float>(d.wild_ind_pool) / 4.0f;
    f[14] = static_cast<float>(d.deck_size) / static_cast<float>(kDeckSize);
    f[15] = d.has_face_down_discard ? 1.0f : 0.0f;
    // Phase one-hot [16..32] (17 phases: 0..16)
    if (d.phase >= 0 && d.phase <= 16) f[16 + d.phase] = 1.0f;
    // Pending prefix summary [33..39]
    f[33] = static_cast<float>(d.pending_action + 1) / 7.0f;
    f[34] = static_cast<float>(d.pending_res_left) / 2.0f;
    f[35] = static_cast<float>(d.pending_sell_count) / 4.0f;
    f[36] = static_cast<float>(d.pending_scout_count) / 3.0f;
    f[37] = d.pending_merchant_beer_used ? 1.0f : 0.0f;
    f[38] = clampf(static_cast<float>(d.pending_shortfall_owed) / 20.0f, 0.0f, 1.0f);
    f[39] = clampf(static_cast<float>(d.spent[at(me)] - d.spent[at(opp)]) / 30.0f, -1.0f, 1.0f);
  }

  // ---- 1. Player Tokens (2 tokens: self then opp, Star-Global Hubs) ----
  for (int rel = 0; rel < kNumPlayers; ++rel) {
    const int p = (rel == 0) ? me : opp;
    float* f = push_token(rel == 0 ? kEntSelf : kEntOpp, 0, kTypePlayer, 0, 0, 0, 0);
    const int inc = income_level(d.income_space[at(p)]);
    f[0] = (rel == 0) ? 1.0f : 0.0f;
    f[1] = (d.current_player == p) ? 1.0f : 0.0f;
    f[2] = (d.turn_order[0] == p) ? 1.0f : 0.0f;
    f[3] = clampf(static_cast<float>(d.money[at(p)]) / 40.0f, 0.0f, 2.5f);
    f[4] = clampf(static_cast<float>(d.spent[at(p)]) / 30.0f, 0.0f, 2.0f);
    f[5] = static_cast<float>(d.income_space[at(p)]) / static_cast<float>(kMaxIncomeSpace);
    f[6] = static_cast<float>(inc) / 30.0f;
    f[7] = (inc - kLoanIncomePenalty >= kMinIncomeLevel) ? 1.0f : 0.0f;  // can loan
    f[8] = static_cast<float>(d.vp[at(p)]) / 150.0f;
    f[9] = static_cast<float>(cur_tile_vp[at(p)]) / 80.0f;
    f[10] = static_cast<float>(cur_unflipped_vp[at(p)]) / 80.0f;
    f[11] = static_cast<float>(cur_link_vp[at(p)]) / 60.0f;
    f[12] = static_cast<float>(cur_pot_link_vp[at(p)]) / 60.0f;
    f[13] = static_cast<float>(d.links_left[at(p)]) / static_cast<float>(kLinksPerPlayer);
    f[14] = static_cast<float>(d.hand_count[at(p)]) / static_cast<float>(kHandSize);
    f[15] = static_cast<float>(d.wild_loc_in_hand[at(p)]);
    f[16] = static_cast<float>(d.wild_ind_in_hand[at(p)]);
    f[17] = std::min(1.0f, static_cast<float>(own_beer[at(p)]) / 5.0f);
    f[18] = std::min(1.0f, static_cast<float>(waiting_sell[at(p)]) / 5.0f);
    f[19] = (d.hand_count[at(p)] >= 3 && !d.has_wild_in_hand(p)) ? 1.0f : 0.0f;  // can scout
    // Per-industry mat lowest level & next VP (6 x 3 = 18 dims [20..37])
    for (int ind = 0; ind < kNumIndustries; ++ind) {
      const int lv = d.lowest_level(p, ind);
      f[20 + ind * 3 + 0] = static_cast<float>(lv) / 8.0f;
      f[20 + ind * 3 + 1] = lv > 0 ? static_cast<float>(tile_spec(ind, lv).vp) / 20.0f : 0.0f;
      f[20 + ind * 3 + 2] = (lv > 0 && !tile_buildable_in(tile_spec(ind, lv), d.era)) ? 1.0f : 0.0f;
    }
    f[38] = static_cast<float>(d.score_canal_link[at(p)] + d.score_canal_ind[at(p)]) / 100.0f;
    f[39] = static_cast<float>(d.score_merchant_vp[at(p)]) / 12.0f;
  }

  // ---- 2. IndustryTrack Tokens (6 tokens, Star-Global Hubs, rel_key = 28 + ind) ----
  for (int ind = 0; ind < kNumIndustries; ++ind) {
    float* f = push_token(kEntIndBase + ind, 1 + kAnchorIndBase + ind, kTypeIndustry, 28 + ind, 0, 0, 0);
    f[ind] = 1.0f;  // one-hot [0..5]
    const int my_lv = d.lowest_level(me, ind);
    const int opp_lv = d.lowest_level(opp, ind);
    if (my_lv > 0) {
      const auto& sp = tile_spec(ind, my_lv);
      const int max_lv = kIndustryMaxLevel[at(ind)];
      f[6] = static_cast<float>(my_lv) / static_cast<float>(max_lv);
      f[7] = static_cast<float>(d.mat_counts[at(me)][at(ind)][at(my_lv - 1)]) / 3.0f;
      f[8] = tile_buildable_in(sp, d.era) ? 1.0f : 0.0f;
      f[9] = sp.can_develop ? 1.0f : 0.0f;
      f[10] = static_cast<float>(sp.cost) / 24.0f;
      f[11] = static_cast<float>(sp.coal_cost) / 2.0f;
      f[12] = static_cast<float>(sp.iron_cost) / 2.0f;
      f[13] = static_cast<float>(sp.vp) / 20.0f;
      f[14] = static_cast<float>(sp.income_spaces) / 7.0f;
      f[15] = static_cast<float>(sp.link_vp) / 2.0f;
      f[16] = static_cast<float>(sp.beer_to_sell) / 2.0f;
      f[17] = (my_lv >= 2) ? 1.0f : 0.0f;  // survives Canal wipe
      // Next level preview (crucial for Develop decisions!)
      if (my_lv < max_lv) {
        const auto& nxt = tile_spec(ind, my_lv + 1);
        f[18] = static_cast<float>(nxt.vp) / 20.0f;
        f[19] = static_cast<float>(nxt.cost) / 24.0f;
        f[20] = static_cast<float>(nxt.income_spaces) / 7.0f;
      }
      if (my_lv + 1 < max_lv) {
        f[21] = static_cast<float>(tile_spec(ind, my_lv + 2).vp) / 20.0f;
      }
    }
    if (opp_lv > 0) {
      const auto& osp = tile_spec(ind, opp_lv);
      f[22] = static_cast<float>(opp_lv) / static_cast<float>(kIndustryMaxLevel[at(ind)]);
      f[23] = tile_buildable_in(osp, d.era) ? 1.0f : 0.0f;
      f[24] = static_cast<float>(osp.vp) / 20.0f;
    }
    f[25] = static_cast<float>(built_cnt[at(me)][at(ind)]) / 5.0f;
    f[26] = static_cast<float>(flipped_cnt[at(me)][at(ind)]) / 5.0f;
    f[27] = static_cast<float>(built_cnt[at(opp)][at(ind)]) / 5.0f;
    f[28] = static_cast<float>(flipped_cnt[at(opp)][at(ind)]) / 5.0f;
    // Public card counting for industry cards (if this industry has cards in 2p)
    const int ck = kIndToCardKind[at(ind)];
    if (ck >= 0) {
      const float tot = static_cast<float>(kCardKindSpecs[at(ck)].deck_count);
      f[29] = 1.0f;
      f[30] = static_cast<float>(my_kind_cnt[at(ck)]) / tot;
      f[31] = static_cast<float>(disc_kind_cnt[at(ck)]) / tot;
      f[32] = static_cast<float>(kCardKindSpecs[at(ck)].deck_count - disc_kind_cnt[at(ck)] - my_kind_cnt[at(ck)]) / tot;
    }
    f[33] = (d.pending_ind == ind) ? 1.0f : 0.0f;
  }

  // ---- 3. Location Tokens (27 tokens: 20 towns + 2 farms + 5 merchants, rel_key = 1 + loc) ----
  for (int loc = 0; loc < kNumLocations; ++loc) {
    float* f = push_token(kEntLocBase + loc, 0, kTypeLocation, 1 + loc, 0, 0, 0);
    const bool is_merch = is_merchant_loc(loc);
    const bool is_farm = is_farm_brewery(loc);
    f[0] = (!is_merch && !is_farm) ? 1.0f : 0.0f;
    f[1] = is_farm ? 1.0f : 0.0f;
    f[2] = is_merch ? 1.0f : 0.0f;
    f[3] = (my_net & (1u << loc)) ? 1.0f : 0.0f;
    f[4] = (opp_net & (1u << loc)) ? 1.0f : 0.0f;
    f[5] = (merch_reach & (1u << loc)) ? 1.0f : 0.0f;
    const int cd = coal_dist[at(loc)];
    f[6] = (cd >= 0) ? 1.0f : 0.0f;
    f[7] = (cd >= 0) ? (1.0f / (1.0f + static_cast<float>(cd))) : 0.0f;
    f[8] = static_cast<float>(link_icons_at(d, loc, false)) / 6.0f;
    f[9] = static_cast<float>(link_icons_at(d, loc, true)) / 6.0f;

    if (!is_merch) {
      const int start = kTownSlotStart[at(loc)];
      const int cnt = kTownSlotCount[at(loc)];
      int empty_c = 0, my_c = 0, opp_c = 0;
      std::uint8_t open_mask = 0;
      for (int i = 0; i < cnt; ++i) {
        const int sl = start + i;
        if (d.slot_owner[at(sl)] < 0) {
          ++empty_c;
          open_mask |= kBoardSlots[at(sl)].allowed_mask;
        } else if (d.slot_owner[at(sl)] == me) {
          ++my_c;
        } else {
          ++opp_c;
        }
      }
      f[10] = static_cast<float>(cnt) / 4.0f;
      f[11] = static_cast<float>(empty_c) / 4.0f;
      f[12] = static_cast<float>(my_c) / 4.0f;
      f[13] = static_cast<float>(opp_c) / 4.0f;
      for (int ind = 0; ind < kNumIndustries; ++ind) {
        f[14 + ind] = (open_mask & ind_bit(ind)) ? 1.0f : 0.0f;
      }
      // Location card counting (if this town has location cards in 2p)
      const int ck = kTownToCardKind[at(loc)];
      if (ck >= 0) {
        const float tot = static_cast<float>(kCardKindSpecs[at(ck)].deck_count);
        f[20] = 1.0f;
        f[21] = static_cast<float>(my_kind_cnt[at(ck)]) / tot;
        f[22] = static_cast<float>(disc_kind_cnt[at(ck)]) / tot;
        f[23] = static_cast<float>(kCardKindSpecs[at(ck)].deck_count - disc_kind_cnt[at(ck)] - my_kind_cnt[at(ck)]) / tot;
      }
      if (d.pending_slot >= 0 && kBoardSlots[at(d.pending_slot)].town == loc) f[24] = 1.0f;
      if (tr) {
        const auto& mem = tr->memory();
        f[28] = clampf(static_cast<float>(mem.missed_build_opp[at(opp)][at(loc)]) / 6.0f, 0.0f, 1.0f);
        f[29] = clampf(static_cast<float>(mem.link_reached_unbuilt[at(opp)][at(loc)]) / 2.0f, 0.0f, 1.0f);
        f[30] = clampf(static_cast<float>(mem.off_net_builds[at(opp)][at(loc)]) / 2.0f, 0.0f, 1.0f);
        if (ck >= 0) {
          const float tot = static_cast<float>(kCardKindSpecs[at(ck)].deck_count);
          f[31] = static_cast<float>(mem.fuel_discarded[at(opp)][at(ck)]) / tot;
          f[32] = static_cast<float>(mem.build_played[at(opp)][at(ck)]) / tot;
          f[33] = static_cast<float>(mem.scout_discarded[at(opp)][at(ck)]) / tot;
        }
      }
    } else {
      // Merchant location features
      f[25] = 1.0f;  // has merchant icon (coal market access + 2 link icons)
      int active_slots = 0, total_beer = 0;
      for (int ms = 0; ms < kNumMerchantSlots; ++ms) {
        if (kMerchantSlotSpecs[at(ms)].merchant_loc == loc) {
          ++active_slots;
          total_beer += d.merchant_beer[at(ms)];
        }
      }
      f[26] = static_cast<float>(active_slots) / 2.0f;
      f[27] = static_cast<float>(total_beer) / 2.0f;
    }
  }

  // ---- 4. MerchantSlot Tokens (5 active 2p slots, rel_link -> merchant location) ----
  for (int ms = 0; ms < kNumMerchantSlots; ++ms) {
    const auto& spec = kMerchantSlotSpecs[at(ms)];
    float* f = push_token(kEntMerchBase + ms, 1 + kAnchorMerchBase + ms, kTypeMerchantSlot,
                          0, 1 + spec.merchant_loc, 0, 0);
    const int kind = d.merchant_kind[at(ms)];
    f[0] = (kind == kMerchBlank) ? 1.0f : 0.0f;
    f[1] = (kind == kMerchAny) ? 1.0f : 0.0f;
    f[2] = (kind == kMerchCotton) ? 1.0f : 0.0f;
    f[3] = (kind == kMerchManufacturer) ? 1.0f : 0.0f;
    f[4] = (kind == kMerchPottery) ? 1.0f : 0.0f;
    f[5] = static_cast<float>(d.merchant_beer[at(ms)]);
    f[6] = (spec.bonus == kBonusVp4) ? 1.0f : 0.0f;
    f[7] = (spec.bonus == kBonusDevelop1) ? 1.0f : 0.0f;
    f[8] = (spec.bonus == kBonusIncome2) ? 1.0f : 0.0f;
    f[9] = (d.pending_mslot == ms) ? 1.0f : 0.0f;
  }

  // ---- 5. BoardSlot Tokens (49 build spaces, rel_links -> town + allowed industries) ----
  for (int s = 0; s < kNumBoardSlots; ++s) {
    const auto& bs = kBoardSlots[at(s)];
    const int link0 = 1 + bs.town;
    const int link1 = 28 + bs.ind0;
    const int link2 = (bs.ind1 >= 0) ? (28 + bs.ind1) : 0;
    float* f = push_token(kEntSlotBase + s, 1 + kAnchorSlotBase + s, kTypeBoardSlot,
                          0, link0, link1, link2);
    for (int ind = 0; ind < kNumIndustries; ++ind) {
      f[ind] = (bs.allowed_mask & ind_bit(ind)) ? 1.0f : 0.0f;
    }
    f[6] = bs.is_single ? 1.0f : 0.0f;
    const int owner = d.slot_owner[at(s)];
    f[7] = (owner < 0) ? 1.0f : 0.0f;
    f[8] = (owner == me) ? 1.0f : 0.0f;
    f[9] = (owner == opp) ? 1.0f : 0.0f;
    if (owner >= 0) {
      const int ind = d.slot_industry[at(s)];
      const int lv = d.slot_level[at(s)];
      const auto& sp = tile_spec(ind, lv);
      f[10 + ind] = 1.0f;  // built industry one-hot [10..15]
      f[16] = static_cast<float>(lv) / 8.0f;
      f[17] = d.slot_flipped[at(s)] ? 1.0f : 0.0f;
      f[18] = static_cast<float>(d.slot_resources[at(s)]) / 6.0f;
      f[19] = static_cast<float>(sp.vp) / 20.0f;
      f[20] = static_cast<float>(sp.income_spaces) / 7.0f;
      f[21] = static_cast<float>(sp.link_vp) / 2.0f;
      f[22] = (lv == 1 && d.era == kEraCanal) ? 1.0f : 0.0f;  // obsolete after Canal
      f[23] = static_cast<float>(sp.cost / 2) / 12.0f;        // shortfall resale value
      // Ready-to-sell indicator (for own unflipped sellable tiles)
      if (owner == me && !d.slot_flipped[at(s)] && is_sellable_industry(ind)) {
        for (int ms = 0; ms < kNumMerchantSlots; ++ms) {
          if (can_sell_tile_to_merchant(d, me, s, ms)) { f[24] = 1.0f; break; }
        }
      }
    }
    f[25] = (d.pending_slot == s) ? 1.0f : 0.0f;
  }

  // ---- 6. Link Tokens (active era links or owned links, rel_links -> 2..3 end locations) ----
  const std::uint64_t my_buildable_links = buildable_links_mask(d, me);
  for (int l = 0; l < kNumLinks; ++l) {
    const auto& lk = kLinks[at(l)];
    const int owner = d.link_owner[at(l)];
    const bool era_valid = (d.era == kEraCanal) ? lk.canal : lk.rail;
    if (!era_valid && owner < 0) continue;

    const int e0 = 1 + lk.ends[0];
    const int e1 = 1 + lk.ends[1];
    const int e2 = (lk.num_ends == 3) ? (1 + lk.ends[2]) : 0;
    float* f = push_token(kEntLinkBase + l, 1 + kAnchorLinkBase + l, kTypeLink,
                          0, e0, e1, e2);
    f[0] = lk.canal ? 1.0f : 0.0f;
    f[1] = lk.rail ? 1.0f : 0.0f;
    f[2] = (lk.num_ends == 3) ? 1.0f : 0.0f;
    f[3] = (owner < 0) ? 1.0f : 0.0f;
    f[4] = (owner == me) ? 1.0f : 0.0f;
    f[5] = (owner == opp) ? 1.0f : 0.0f;
    f[6] = (my_buildable_links & (1ULL << l)) ? 1.0f : 0.0f;
    int cur_ic = 0, pot_ic = 0;
    bool adj_my = false, adj_opp = false, adj_merch = false;
    for (int i = 0; i < lk.num_ends; ++i) {
      const int end = lk.ends[at(i)];
      cur_ic += link_icons_at(d, end, false);
      pot_ic += link_icons_at(d, end, true);
      if (my_net & (1u << end)) adj_my = true;
      if (opp_net & (1u << end)) adj_opp = true;
      if (merch_reach & (1u << end)) adj_merch = true;
    }
    f[7] = static_cast<float>(cur_ic) / 8.0f;
    f[8] = static_cast<float>(pot_ic) / 8.0f;
    f[9] = adj_my ? 1.0f : 0.0f;
    f[10] = adj_opp ? 1.0f : 0.0f;
    f[11] = adj_merch ? 1.0f : 0.0f;
    f[12] = (d.pending_link == l) ? 1.0f : 0.0f;
  }

  // ---- 7. HandCard Tokens (only perspective_player's distinct held card kinds!) ----
  for (int k = 0; k < kNumCardKinds; ++k) {
    const int cnt = my_kind_cnt[at(k)];
    if (cnt <= 0) continue;
    const auto& spec = kCardKindSpecs[at(k)];
    int link0 = 0;
    if (spec.is_location && !spec.is_wild) link0 = 1 + spec.town;
    else if (spec.is_industry && !spec.is_wild) link0 = 28 + spec.industry;

    float* f = push_token(kEntCardBase + k, 1 + kAnchorCardBase + k, kTypeHandCard,
                          0, link0, 0, 0);
    f[0] = spec.is_location ? 1.0f : 0.0f;
    f[1] = spec.is_industry ? 1.0f : 0.0f;
    f[2] = spec.is_wild ? 1.0f : 0.0f;
    f[3] = static_cast<float>(cnt) / 3.0f;
    if (!spec.is_wild) {
      const float tot = static_cast<float>(spec.deck_count);
      f[4] = tot / 5.0f;
      f[5] = static_cast<float>(disc_kind_cnt[at(k)]) / tot;
      f[6] = static_cast<float>(spec.deck_count - disc_kind_cnt[at(k)] - cnt) / tot;
    }
    if (spec.is_location && !spec.is_wild) {
      const int start = kTownSlotStart[at(spec.town)];
      const int scnt = kTownSlotCount[at(spec.town)];
      int emp = 0;
      for (int i = 0; i < scnt; ++i) if (d.slot_owner[at(start + i)] < 0) ++emp;
      f[7] = static_cast<float>(emp) / 4.0f;
      f[8] = (my_net & (1u << spec.town)) ? 1.0f : 0.0f;
    } else if (spec.is_industry && !spec.is_wild) {
      const int lv = d.lowest_level(me, spec.industry);
      f[9] = (lv > 0 && tile_buildable_in(tile_spec(spec.industry, lv), d.era)) ? 1.0f : 0.0f;
    }
    f[10] = (d.pending_card_kind == k) ? 1.0f : 0.0f;
  }
}

}  // namespace board_ai::brass
