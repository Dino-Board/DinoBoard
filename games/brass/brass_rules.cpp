#include "brass_rules.h"

#include <algorithm>
#include <any>
#include <random>
#include <stdexcept>
#include <string>

namespace board_ai::brass {

namespace {

inline std::size_t at(int i) { return static_cast<std::size_t>(i); }

constexpr std::uint32_t kAllMerchantsMask =
    (1u << kLocShrewsbury) | (1u << kLocGloucester) | (1u << kLocOxford) |
    (1u << kLocWarrington) | (1u << kLocNottingham);

inline std::uint32_t link_ends_mask(int link_id) {
  const auto& lk = kLinks[at(link_id)];
  std::uint32_t m = 0;
  for (int i = 0; i < lk.num_ends; ++i) m |= (1u << lk.ends[at(i)]);
  return m;
}

inline void build_adj(const BrassData& d, std::array<std::uint32_t, kNumLocations>& adj) {
  adj.fill(0);
  for (int l = 0; l < kNumLinks; ++l) {
    if (d.link_owner[at(l)] < 0) continue;
    const auto& lk = kLinks[at(l)];
    if (lk.num_ends == 2) {
      const int a = lk.ends[0], b = lk.ends[1];
      adj[at(a)] |= (1u << b);
      adj[at(b)] |= (1u << a);
    } else {
      // Kidderminster - Worcester - FarmSouthern: one link connects all three mutually.
      const int a = lk.ends[0], b = lk.ends[1], c = lk.ends[2];
      adj[at(a)] |= (1u << b) | (1u << c);
      adj[at(b)] |= (1u << a) | (1u << c);
      adj[at(c)] |= (1u << a) | (1u << b);
    }
  }
}

bool resource_exhausted(const BrassData& d, int ind) {
  if (ind == kIndCoalMine) {
    if (d.coal_market > 0) return false;
  } else if (ind == kIndIronWorks) {
    if (d.iron_market > 0) return false;
  } else {
    return false;
  }
  for (int s = 0; s < kNumBoardSlots; ++s) {
    if (d.slot_owner[at(s)] >= 0 && d.slot_industry[at(s)] == ind && d.slot_resources[at(s)] > 0) {
      return false;
    }
  }
  return true;
}

void advance_income(BrassData& d, int p, int spaces) {
  int ns = static_cast<int>(d.income_space[at(p)]) + spaces;
  if (ns > kMaxIncomeSpace) ns = kMaxIncomeSpace;
  d.income_space[at(p)] = static_cast<std::int8_t>(ns);
}

void flip_slot(BrassData& d, int s) {
  if (d.slot_flipped[at(s)]) return;
  d.slot_flipped[at(s)] = 1;
  const int owner = d.slot_owner[at(s)];
  const int ind = d.slot_industry[at(s)];
  const int lv = d.slot_level[at(s)];
  advance_income(d, owner, tile_spec(ind, lv).income_spaces);
}

void spend_money(BrassData& d, int p, int amount) {
  d.money[at(p)] -= amount;
  d.spent[at(p)] += amount;
}

void discard_card_kind(BrassData& d, int p, int kind) {
  if (kind == kCardKindWildLoc) {
    if (d.wild_loc_in_hand[at(p)] <= 0) throw std::logic_error("brass: discard missing wild_loc");
    d.wild_loc_in_hand[at(p)] -= 1;
    d.wild_loc_pool += 1;
    d.hand_count[at(p)] -= 1;
    return;
  }
  if (kind == kCardKindWildInd) {
    if (d.wild_ind_in_hand[at(p)] <= 0) throw std::logic_error("brass: discard missing wild_ind");
    d.wild_ind_in_hand[at(p)] -= 1;
    d.wild_ind_pool += 1;
    d.hand_count[at(p)] -= 1;
    return;
  }
  const auto& spec = kCardKindSpecs[at(kind)];
  std::array<int, 5> held{};
  int cnt = 0;
  for (int i = 0; i < spec.deck_count; ++i) {
    const int cid = spec.first_card_id + i;
    if (d.hand_cards[at(p)][at(cid)] == 1) held[at(cnt++)] = cid;
  }
  if (cnt == 0) throw std::logic_error("brass: discard missing card kind " + std::to_string(kind));
  // Pick among identical copies deterministically without systematic low-id bias.
  const int pick = held[at((d.ply + p * 7) % cnt)];
  d.hand_cards[at(p)][at(pick)] = 0;
  d.public_discard[at(pick)] = 1;
  d.hand_count[at(p)] -= 1;
}

void clear_pending(BrassData& d) {
  d.phase = kPhaseChooseAction;
  d.resume_kind = kResumeNone;
  d.pending_action = -1;
  d.pending_card_kind = -1;
  d.pending_slot = -1;
  d.pending_ind = -1;
  d.pending_link = -1;
  d.pending_mslot = -1;
  d.pending_res_left = 0;
  d.pending_iron_after_coal = 0;
  d.pending_merchant_beer_used = 0;
  d.pending_sell_count = 0;
  d.pending_scout_count = 0;
  d.pending_scout_min_kind = 0;
  d.pending_scout_kinds = {-1, -1, -1};
}

// Forward declarations for state-machine progression.
void finish_macro_action(BrassData& d);
void resume_after_resource(BrassData& d);
void begin_coal_sourcing(BrassData& d, std::uint32_t origins_mask, int need, ResumeKind resume);
void begin_iron_sourcing(BrassData& d, int need, ResumeKind resume);
void begin_beer_sourcing(BrassData& d, int need, ResumeKind resume);
void finalize_build(BrassData& d);
void finalize_sell_tile(BrassData& d);
void enter_fuel_discard_or_finish(BrassData& d);
void advance_forced_phases(BrassData& d);
void process_income_from(BrassData& d, int start_idx);

std::uint32_t current_coal_origins(const BrassData& d) {
  if (d.resume_kind == kResumeBuild) return 1u << kBoardSlots[at(d.pending_slot)].town;
  if (d.resume_kind == kResumeNetworkLink1 || d.resume_kind == kResumeNetworkLink2) {
    return link_ends_mask(d.pending_link);
  }
  return 0;
}

std::vector<int> nearest_coal_mine_slots(const BrassData& d, std::uint32_t origins_mask) {
  const auto dist = distances_from(d, origins_mask);
  int best_d = 100;
  for (int s = 0; s < kNumBoardSlots; ++s) {
    if (d.slot_owner[at(s)] < 0 || d.slot_industry[at(s)] != kIndCoalMine || d.slot_resources[at(s)] <= 0) continue;
    const int td = dist[at(kBoardSlots[at(s)].town)];
    if (td >= 0 && td < best_d) best_d = td;
  }
  std::vector<int> out;
  if (best_d >= 100) return out;
  for (int s = 0; s < kNumBoardSlots; ++s) {
    if (d.slot_owner[at(s)] < 0 || d.slot_industry[at(s)] != kIndCoalMine || d.slot_resources[at(s)] <= 0) continue;
    if (dist[at(kBoardSlots[at(s)].town)] == best_d) out.push_back(s);
  }
  return out;
}

std::vector<int> available_iron_works_slots(const BrassData& d) {
  std::vector<int> out;
  for (int s = 0; s < kNumBoardSlots; ++s) {
    if (d.slot_owner[at(s)] >= 0 && d.slot_industry[at(s)] == kIndIronWorks && d.slot_resources[at(s)] > 0) {
      out.push_back(s);
    }
  }
  return out;
}

void legal_beer_actions(const BrassData& d, std::vector<ActionId>* out) {
  const int p = d.current_player;
  const bool is_sell = (d.resume_kind == kResumeSellTile);
  std::uint32_t origins = 0;
  if (is_sell) {
    origins = 1u << kBoardSlots[at(d.pending_slot)].town;
    if (!d.pending_merchant_beer_used && d.pending_mslot >= 0 && d.merchant_beer[at(d.pending_mslot)] > 0) {
      out->push_back(kActUseMerchantBeer);
    }
  } else {
    origins = link_ends_mask(d.pending_link);
  }
  const std::uint32_t reach = connected_mask(d, origins);
  for (int s = 0; s < kNumBoardSlots; ++s) {
    if (d.slot_owner[at(s)] < 0 || d.slot_industry[at(s)] != kIndBrewery || d.slot_resources[at(s)] <= 0) continue;
    if (d.slot_owner[at(s)] == p || (reach & (1u << kBoardSlots[at(s)].town))) {
      out->push_back(kActSlotBase + s);
    }
  }
}

bool has_any_developable(const BrassData& d, int p) {
  for (int ind = 0; ind < kNumIndustries; ++ind) {
    const int lv = d.lowest_level(p, ind);
    if (lv > 0 && tile_spec(ind, lv).can_develop) return true;
  }
  return false;
}

bool has_any_sellable_tile(const BrassData& d, int p) {
  for (int s = 0; s < kNumBoardSlots; ++s) {
    if (d.slot_owner[at(s)] != p || d.slot_flipped[at(s)] || !is_sellable_industry(d.slot_industry[at(s)])) continue;
    for (int ms = 0; ms < kNumMerchantSlots; ++ms) {
      if (can_sell_tile_to_merchant(d, p, s, ms)) return true;
    }
  }
  return false;
}

bool has_any_second_rail_link(const BrassData& d, int p) {
  if (d.era != kEraRail || d.links_left[at(p)] <= 0 || d.money[at(p)] < kRailSecondLinkExtraCost) return false;
  const std::uint64_t mask = buildable_links_mask(d, p);
  for (int l = 0; l < kNumLinks; ++l) {
    if (!(mask & (1ULL << l))) continue;
    const int cc = min_coal_cost(d, link_ends_mask(l), 1);
    if (cc < 0 || kRailSecondLinkExtraCost + cc > d.money[at(p)]) continue;
    if (has_beer_for_rail_link(d, p, l)) return true;
  }
  return false;
}

void consume_one_coal_from_slot_or_market(BrassData& d, int slot_or_neg1) {
  const int p = d.current_player;
  if (slot_or_neg1 >= 0) {
    d.slot_resources[at(slot_or_neg1)] -= 1;
    if (d.slot_resources[at(slot_or_neg1)] == 0) flip_slot(d, slot_or_neg1);
  } else {
    const int price = coal_buy_price(d.coal_market);
    if (d.coal_market > 0) d.coal_market -= 1;
    spend_money(d, p, price);
  }
  d.pending_res_left -= 1;
}

void consume_one_iron_from_slot_or_market(BrassData& d, int slot_or_neg1) {
  const int p = d.current_player;
  if (slot_or_neg1 >= 0) {
    d.slot_resources[at(slot_or_neg1)] -= 1;
    if (d.slot_resources[at(slot_or_neg1)] == 0) flip_slot(d, slot_or_neg1);
  } else {
    const int price = iron_buy_price(d.iron_market);
    if (d.iron_market > 0) d.iron_market -= 1;
    spend_money(d, p, price);
  }
  d.pending_res_left -= 1;
}

void begin_coal_sourcing(BrassData& d, std::uint32_t origins_mask, int need, ResumeKind resume) {
  d.resume_kind = resume;
  d.pending_res_left = static_cast<std::int8_t>(need);
  while (d.pending_res_left > 0) {
    const auto mines = nearest_coal_mine_slots(d, origins_mask);
    if (mines.empty()) {
      consume_one_coal_from_slot_or_market(d, -1);
    } else if (mines.size() == 1) {
      consume_one_coal_from_slot_or_market(d, mines[0]);
    } else {
      d.phase = kPhasePickCoalSource;
      return;
    }
  }
  resume_after_resource(d);
}

void begin_iron_sourcing(BrassData& d, int need, ResumeKind resume) {
  d.resume_kind = resume;
  d.pending_res_left = static_cast<std::int8_t>(need);
  while (d.pending_res_left > 0) {
    const auto works = available_iron_works_slots(d);
    if (works.empty()) {
      consume_one_iron_from_slot_or_market(d, -1);
    } else if (works.size() == 1) {
      consume_one_iron_from_slot_or_market(d, works[0]);
    } else {
      d.phase = kPhasePickIronSource;
      return;
    }
  }
  resume_after_resource(d);
}

void trigger_merchant_bonus(BrassData& d, int p, int mslot) {
  const auto bonus = kMerchantSlotSpecs[at(mslot)].bonus;
  if (bonus == kBonusVp4) {
    d.vp[at(p)] += 4;
    d.score_merchant_vp[at(p)] += 4;
  } else if (bonus == kBonusIncome2) {
    advance_income(d, p, 2);
  } else if (bonus == kBonusDevelop1) {
    if (has_any_developable(d, p)) {
      d.phase = kPhaseMerchantFreeDev;
    }
  }
}

void begin_beer_sourcing(BrassData& d, int need, ResumeKind resume) {
  d.resume_kind = resume;
  d.pending_res_left = static_cast<std::int8_t>(need);
  while (d.pending_res_left > 0) {
    std::vector<ActionId> opts;
    legal_beer_actions(d, &opts);
    if (opts.empty()) throw std::logic_error("brass: no legal beer source during sourcing");
    if (opts.size() == 1) {
      const ActionId a = opts[0];
      d.pending_res_left -= 1;
      if (a == kActUseMerchantBeer) {
        d.merchant_beer[at(d.pending_mslot)] -= 1;
        d.pending_merchant_beer_used = 1;
        trigger_merchant_bonus(d, d.current_player, d.pending_mslot);
        if (d.phase == kPhaseMerchantFreeDev) {
          advance_forced_phases(d);
          return;
        }
      } else {
        const int s = a - kActSlotBase;
        d.slot_resources[at(s)] -= 1;
        if (d.slot_resources[at(s)] == 0) flip_slot(d, s);
      }
    } else {
      d.phase = kPhasePickBeerSource;
      return;
    }
  }
  resume_after_resource(d);
}

void finalize_build(BrassData& d) {
  const int p = d.current_player;
  const int s = d.pending_slot;
  const int ind = d.pending_ind;
  const int lv = d.lowest_level(p, ind);
  const auto& sp = tile_spec(ind, lv);

  // Pay base tile cost (coal/iron market costs were already paid during sourcing).
  spend_money(d, p, sp.cost);

  // Remove tile from player mat and place on board (replacing any overbuilt tile).
  d.mat_counts[at(p)][at(ind)][at(lv - 1)] -= 1;
  d.slot_owner[at(s)] = static_cast<std::int8_t>(p);
  d.slot_industry[at(s)] = static_cast<std::int8_t>(ind);
  d.slot_level[at(s)] = static_cast<std::int8_t>(lv);
  d.slot_flipped[at(s)] = 0;
  d.slot_resources[at(s)] = static_cast<std::int8_t>(tile_resources_on_build(ind, lv, d.era));

  // Immediately push coal (if connected to any merchant) or iron (always) to market.
  const int town = kBoardSlots[at(s)].town;
  if (ind == kIndCoalMine && is_connected_to_merchant(d, 1u << town)) {
    int placed = 0;
    const int rev = coal_sell_revenue(d.coal_market, d.slot_resources[at(s)], &placed);
    d.coal_market += static_cast<std::int8_t>(placed);
    d.slot_resources[at(s)] -= static_cast<std::int8_t>(placed);
    d.money[at(p)] += rev;
    if (d.slot_resources[at(s)] == 0) flip_slot(d, s);
  } else if (ind == kIndIronWorks) {
    int placed = 0;
    const int rev = iron_sell_revenue(d.iron_market, d.slot_resources[at(s)], &placed);
    d.iron_market += static_cast<std::int8_t>(placed);
    d.slot_resources[at(s)] -= static_cast<std::int8_t>(placed);
    d.money[at(p)] += rev;
    if (d.slot_resources[at(s)] == 0) flip_slot(d, s);
  }

  finish_macro_action(d);
}

void finalize_sell_tile(BrassData& d) {
  flip_slot(d, d.pending_slot);
  d.pending_sell_count += 1;
  d.pending_slot = -1;
  d.pending_mslot = -1;
  d.pending_merchant_beer_used = 0;
  d.resume_kind = kResumeNone;

  if (has_any_sellable_tile(d, d.current_player)) {
    d.phase = kPhaseSellPickTile;
  } else {
    enter_fuel_discard_or_finish(d);
  }
}

void resume_after_resource(BrassData& d) {
  const int p = d.current_player;
  const ResumeKind rk = static_cast<ResumeKind>(d.resume_kind);
  d.resume_kind = kResumeNone;
  switch (rk) {
    case kResumeBuild:
      if (d.pending_iron_after_coal > 0) {
        const int iron_n = d.pending_iron_after_coal;
        d.pending_iron_after_coal = 0;
        begin_iron_sourcing(d, iron_n, kResumeBuild);
        return;
      }
      finalize_build(d);
      return;
    case kResumeNetworkLink1:
      if (has_any_second_rail_link(d, p)) {
        d.phase = kPhaseNetworkPickLink2;
        return;
      }
      enter_fuel_discard_or_finish(d);
      return;
    case kResumeNetworkLink2:
      if (d.phase == kPhasePickCoalSource) {
        // Shouldn't happen: resume_after_resource called when res_left == 0.
      }
      // After coal for 2nd rail link, consume 1 beer (from brewery only).
      if (d.pending_ind == 0) {  // pending_ind==0 marks coal done -> now need beer
        d.pending_ind = 1;
        begin_beer_sourcing(d, 1, kResumeNetworkLink2);
        return;
      }
      enter_fuel_discard_or_finish(d);
      return;
    case kResumeDevelop1: {
      const int ind = d.pending_ind;
      const int lv = d.lowest_level(p, ind);
      d.mat_counts[at(p)][at(ind)][at(lv - 1)] -= 1;
      d.pending_ind = -1;
      if (has_any_developable(d, p) && min_iron_cost(d, 1) <= d.money[at(p)]) {
        d.phase = kPhaseDevelopPick2;
        return;
      }
      enter_fuel_discard_or_finish(d);
      return;
    }
    case kResumeDevelop2: {
      const int ind = d.pending_ind;
      const int lv = d.lowest_level(p, ind);
      d.mat_counts[at(p)][at(ind)][at(lv - 1)] -= 1;
      d.pending_ind = -1;
      enter_fuel_discard_or_finish(d);
      return;
    }
    case kResumeSellTile:
      finalize_sell_tile(d);
      return;
    case kResumeNone:
      return;
  }
}

void enter_fuel_discard_or_finish(BrassData& d) {
  const int p = d.current_player;
  int distinct = 0, only_kind = -1;
  for (int k = 0; k < kNumCardKinds; ++k) {
    if (d.count_card_kind_in_hand(p, k) > 0) {
      ++distinct;
      only_kind = k;
    }
  }
  if (distinct == 1) {
    discard_card_kind(d, p, only_kind);
    finish_macro_action(d);
  } else {
    d.phase = kPhaseDiscardFuelCard;
  }
}

void score_era(BrassData& d) {
  // 1. Score Canal/Rail Links & return them to players.
  for (int l = 0; l < kNumLinks; ++l) {
    const int owner = d.link_owner[at(l)];
    if (owner < 0) continue;
    int gained = 0;
    const auto& lk = kLinks[at(l)];
    for (int i = 0; i < lk.num_ends; ++i) gained += link_icons_at(d, lk.ends[at(i)], false);
    d.vp[at(owner)] += gained;
    d.links_left[at(owner)] += 1;
    if (d.era == kEraCanal) {
      d.score_canal_link[at(owner)] += gained;
    } else {
      d.score_rail_link[at(owner)] += gained;
    }
  }
  d.link_owner.fill(-1);

  // 2. Score flipped Industry tiles.
  for (int s = 0; s < kNumBoardSlots; ++s) {
    const int owner = d.slot_owner[at(s)];
    if (owner < 0 || !d.slot_flipped[at(s)]) continue;
    const int gained = tile_spec(d.slot_industry[at(s)], d.slot_level[at(s)]).vp;
    d.vp[at(owner)] += gained;
    if (d.era == kEraCanal) {
      d.score_canal_ind[at(owner)] += gained;
    } else {
      d.score_rail_ind[at(owner)] += gained;
    }
  }
}

void compute_winner(BrassData& d) {
  auto key = [&](int p) {
    return std::tuple<int, int, int>{d.vp[at(p)], income_level(d.income_space[at(p)]), d.money[at(p)]};
  };
  const auto k0 = key(0), k1 = key(1);
  if (k0 > k1) {
    d.winner = 0;
  } else if (k1 > k0) {
    d.winner = 1;
  } else {
    d.winner = -1;  // exact tie
  }
}

void finish_era_transition(BrassData& d) {
  score_era(d);
  if (d.era == kEraRail) {
    d.terminal = true;
    compute_winner(d);
    clear_pending(d);
    return;
  }

  // Canal Era teardown:
  // 3. Remove all level 1 industry tiles from the board.
  for (int s = 0; s < kNumBoardSlots; ++s) {
    if (d.slot_owner[at(s)] >= 0 && d.slot_level[at(s)] == 1) {
      d.slot_owner[at(s)] = -1;
      d.slot_industry[at(s)] = -1;
      d.slot_level[at(s)] = 0;
      d.slot_flipped[at(s)] = 0;
      d.slot_resources[at(s)] = 0;
    }
  }

  // 4. Reset merchant beer on non-blank merchant tiles.
  for (int ms = 0; ms < kNumMerchantSlots; ++ms) {
    d.merchant_beer[at(ms)] = (d.merchant_kind[at(ms)] != kMerchBlank) ? 1 : 0;
  }

  // 5. Return any remaining wilds to common pool, shuffle all 40 deck cards for Rail Era.
  for (int p = 0; p < kNumPlayers; ++p) {
    if (d.wild_loc_in_hand[at(p)] > 0) {
      d.wild_loc_pool += d.wild_loc_in_hand[at(p)];
      d.wild_loc_in_hand[at(p)] = 0;
    }
    if (d.wild_ind_in_hand[at(p)] > 0) {
      d.wild_ind_pool += d.wild_ind_in_hand[at(p)];
      d.wild_ind_in_hand[at(p)] = 0;
    }
    d.hand_cards[at(p)].fill(0);
    d.hand_count[at(p)] = 0;
    d.face_down_discard[at(p)] = -1;
  }
  d.public_discard.fill(0);
  d.has_face_down_discard = 0;

  std::array<std::int8_t, kDeckSize> new_deck{};
  for (int c = 0; c < kDeckSize; ++c) new_deck[at(c)] = static_cast<std::int8_t>(c);
  std::mt19937_64 rng;
  rng.seed(d.reshuffle_seed);
  for (int i = kDeckSize - 1; i > 0; --i) {
    const int j = static_cast<int>(rng() % static_cast<std::uint64_t>(i + 1));
    std::swap(new_deck[at(i)], new_deck[at(j)]);
  }
  d.reshuffle_seed = rng();

  // 6. Deal 8 cards to each player (NO face-down discard in Rail Era!).
  int top = kDeckSize;
  for (int p = 0; p < kNumPlayers; ++p) {
    for (int k = 0; k < kHandSize; ++k) {
      const int c = new_deck[at(--top)];
      d.hand_cards[at(p)][at(c)] = 1;
    }
    d.hand_count[at(p)] = kHandSize;
  }
  d.deck_size = static_cast<std::int8_t>(top);
  d.deck.fill(-1);
  for (int i = 0; i < top; ++i) d.deck[at(i)] = new_deck[at(i)];

  d.era = kEraRail;
  d.round = 1;
  d.turn_pos = 0;
  d.current_player = d.turn_order[0];
  d.actions_left = 2;
  clear_pending(d);
}

void finish_end_of_round(BrassData& d) {
  const bool final_round = (d.round >= kRoundsPerEra);
  if (final_round) {
    finish_era_transition(d);
    return;
  }
  d.round += 1;
  d.turn_pos = 0;
  // Advance to first player who has cards.
  while (d.turn_pos < kNumPlayers) {
    const int p = d.turn_order[at(d.turn_pos)];
    const int limit = (d.era == kEraCanal && d.round == 1) ? 1 : 2;
    const int acts = std::min<int>(limit, d.hand_count[at(p)]);
    if (acts > 0) {
      d.current_player = static_cast<std::int8_t>(p);
      d.actions_left = static_cast<std::int8_t>(acts);
      clear_pending(d);
      return;
    }
    d.turn_pos += 1;
  }
  finish_era_transition(d);
}

void process_income_from(BrassData& d, int start_idx) {
  for (int i = start_idx; i < kNumPlayers; ++i) {
    const int p = i;
    const int inc = income_level(d.income_space[at(p)]);
    if (inc >= 0) {
      d.money[at(p)] += inc;
      continue;
    }
    int owed = -inc;
    if (d.money[at(p)] >= owed) {
      d.money[at(p)] -= owed;
      continue;
    }
    owed -= d.money[at(p)];
    d.money[at(p)] = 0;

    // Collect sellable own tiles (cost / 2 >= 1).
    std::vector<int> sellable;
    for (int s = 0; s < kNumBoardSlots; ++s) {
      if (d.slot_owner[at(s)] == p && (tile_spec(d.slot_industry[at(s)], d.slot_level[at(s)]).cost / 2) > 0) {
        sellable.push_back(s);
      }
    }
    if (sellable.empty()) {
      const int lost = std::min(d.vp[at(p)], owed);
      d.vp[at(p)] -= lost;
      d.score_debt_penalty[at(p)] += lost;
      continue;
    }
    d.pending_shortfall_player = static_cast<std::int8_t>(p);
    d.pending_shortfall_owed = static_cast<std::int8_t>(owed);
    d.pending_shortfall_next = static_cast<std::int8_t>(i + 1);
    d.current_player = static_cast<std::int8_t>(p);
    d.phase = kPhaseShortfallSell;
    advance_forced_phases(d);
    return;
  }
  d.pending_shortfall_player = -1;
  d.pending_shortfall_owed = 0;
  d.pending_shortfall_next = 0;
  finish_end_of_round(d);
}

void start_end_of_round(BrassData& d) {
  const bool final_round = (d.round >= kRoundsPerEra);
  // 1. Determine turn order for next round: least spent goes first, ties keep relative order.
  const int p0 = d.turn_order[0];
  const int p1 = d.turn_order[1];
  if (d.spent[at(p1)] < d.spent[at(p0)]) {
    d.turn_order = {static_cast<std::int8_t>(p1), static_cast<std::int8_t>(p0)};
  }
  d.spent = {0, 0};

  // 2. Collect income (except after the final round of Rail Era).
  if (final_round && d.era == kEraRail) {
    finish_era_transition(d);
    return;
  }
  process_income_from(d, 0);
}

void finish_macro_action(BrassData& d) {
  const int p = d.current_player;
  clear_pending(d);
  d.actions_left -= 1;

  if (d.actions_left > 0 && d.hand_count[at(p)] > 0) {
    return;
  }

  // End of player's turn: refill hand up to 8 from deck.
  while (d.hand_count[at(p)] < kHandSize && d.deck_size > 0) {
    const int c = d.deck[at(--d.deck_size)];
    d.deck[at(d.deck_size)] = -1;
    if (c >= 0 && c < kDeckSize) d.hand_cards[at(p)][at(c)] = 1;
    d.hand_count[at(p)] += 1;
  }

  // Advance to next player in turn order.
  d.turn_pos += 1;
  while (d.turn_pos < kNumPlayers) {
    const int next_p = d.turn_order[at(d.turn_pos)];
    const int limit = (d.era == kEraCanal && d.round == 1) ? 1 : 2;
    const int acts = std::min<int>(limit, d.hand_count[at(next_p)]);
    if (acts > 0) {
      d.current_player = static_cast<std::int8_t>(next_p);
      d.actions_left = static_cast<std::int8_t>(acts);
      return;
    }
    d.turn_pos += 1;
  }

  start_end_of_round(d);
}

void apply_shortfall_sell_slot(BrassData& d, int slot) {
  const int p = d.pending_shortfall_player;
  const int gain = tile_spec(d.slot_industry[at(slot)], d.slot_level[at(slot)]).cost / 2;
  d.slot_owner[at(slot)] = -1;
  d.slot_industry[at(slot)] = -1;
  d.slot_level[at(slot)] = 0;
  d.slot_flipped[at(slot)] = 0;
  d.slot_resources[at(slot)] = 0;

  if (gain >= d.pending_shortfall_owed) {
    d.money[at(p)] += gain - d.pending_shortfall_owed;
    d.pending_shortfall_owed = 0;
    process_income_from(d, d.pending_shortfall_next);
    return;
  }
  d.pending_shortfall_owed -= static_cast<std::int8_t>(gain);

  // Check if any more sellable tiles remain.
  bool any_left = false;
  for (int s = 0; s < kNumBoardSlots; ++s) {
    if (d.slot_owner[at(s)] == p && (tile_spec(d.slot_industry[at(s)], d.slot_level[at(s)]).cost / 2) > 0) {
      any_left = true;
      break;
    }
  }
  if (!any_left) {
    const int lost = std::min<int>(d.vp[at(p)], d.pending_shortfall_owed);
    d.vp[at(p)] -= lost;
    d.score_debt_penalty[at(p)] += lost;
    d.pending_shortfall_owed = 0;
    process_income_from(d, d.pending_shortfall_next);
  }
}

void advance_forced_phases(BrassData& d) {
  while (!d.terminal) {
    const int p = d.current_player;
    if (d.phase == kPhaseBuildPickCard) {
      int cnt = 0, only_k = -1;
      for (int k = 0; k < kNumCardKinds; ++k) {
        if (d.count_card_kind_in_hand(p, k) <= 0) continue;
        bool ok = false;
        for (int s = 0; s < kNumBoardSlots && !ok; ++s) {
          for (int ind = 0; ind < kNumIndustries; ++ind) {
            if (can_build_slot_ind(d, p, k, s, ind)) { ok = true; break; }
          }
        }
        if (ok) { ++cnt; only_k = k; }
      }
      if (cnt == 1) {
        d.pending_card_kind = static_cast<std::int8_t>(only_k);
        discard_card_kind(d, p, only_k);
        d.phase = kPhaseBuildPickSlot;
        continue;
      }
      return;
    }
    if (d.phase == kPhaseBuildPickIndustry) {
      int cnt = 0, only_ind = -1;
      for (int ind = 0; ind < kNumIndustries; ++ind) {
        if (can_build_slot_ind(d, p, d.pending_card_kind, d.pending_slot, ind, true)) {
          ++cnt;
          only_ind = ind;
        }
      }
      if (cnt == 1) {
        d.pending_ind = static_cast<std::int8_t>(only_ind);
        const int lv = d.lowest_level(p, only_ind);
        const auto& sp = tile_spec(only_ind, lv);
        d.pending_iron_after_coal = sp.iron_cost;
        if (sp.coal_cost > 0) {
          begin_coal_sourcing(d, 1u << kBoardSlots[at(d.pending_slot)].town, sp.coal_cost, kResumeBuild);
        } else if (sp.iron_cost > 0) {
          d.pending_iron_after_coal = 0;
          begin_iron_sourcing(d, sp.iron_cost, kResumeBuild);
        } else {
          finalize_build(d);
        }
        continue;
      }
      return;
    }
    if (d.phase == kPhaseSellPickMerchant) {
      const int s = d.pending_slot;
      const int ind = d.slot_industry[at(s)];
      const int lv = d.slot_level[at(s)];
      const int need = tile_spec(ind, lv).beer_to_sell;
      int cnt = 0, only_ms = -1;
      for (int ms = 0; ms < kNumMerchantSlots; ++ms) {
        if (can_sell_tile_to_merchant(d, p, s, ms)) {
          ++cnt;
          only_ms = ms;
        }
      }
      if (cnt == 1 || need == 0) {
        d.pending_mslot = static_cast<std::int8_t>(only_ms);
        d.pending_merchant_beer_used = 0;
        if (need == 0) {
          finalize_sell_tile(d);
        } else {
          begin_beer_sourcing(d, need, kResumeSellTile);
        }
        continue;
      }
      return;
    }
    if (d.phase == kPhaseMerchantFreeDev) {
      int cnt = 0, only_ind = -1;
      for (int ind = 0; ind < kNumIndustries; ++ind) {
        const int lv = d.lowest_level(p, ind);
        if (lv > 0 && tile_spec(ind, lv).can_develop) { ++cnt; only_ind = ind; }
      }
      if (cnt == 0) {
        // Resume beer sourcing if more beer needed, else finalize sale.
        if (d.pending_res_left > 0) {
          begin_beer_sourcing(d, d.pending_res_left, kResumeSellTile);
        } else {
          finalize_sell_tile(d);
        }
        continue;
      }
      if (cnt == 1) {
        const int lv = d.lowest_level(p, only_ind);
        d.mat_counts[at(p)][at(only_ind)][at(lv - 1)] -= 1;
        if (d.pending_res_left > 0) {
          begin_beer_sourcing(d, d.pending_res_left, kResumeSellTile);
        } else {
          finalize_sell_tile(d);
        }
        continue;
      }
      return;
    }
    if (d.phase == kPhaseShortfallSell) {
      const int sp = d.pending_shortfall_player;
      int cnt = 0, only_s = -1;
      for (int s = 0; s < kNumBoardSlots; ++s) {
        if (d.slot_owner[at(s)] == sp && (tile_spec(d.slot_industry[at(s)], d.slot_level[at(s)]).cost / 2) > 0) {
          ++cnt;
          only_s = s;
        }
      }
      if (cnt == 1) {
        apply_shortfall_sell_slot(d, only_s);
        continue;
      }
      return;
    }
    return;
  }
}

}  // namespace

// ---- Public Graph & Legality Helpers ---------------------------------------------------------

std::uint32_t connected_mask(const BrassData& d, std::uint32_t origins_mask) {
  std::array<std::uint32_t, kNumLocations> adj{};
  build_adj(d, adj);
  std::uint32_t visited = origins_mask;
  std::uint32_t frontier = origins_mask;
  while (frontier) {
    std::uint32_t next = 0;
    std::uint32_t f = frontier;
    while (f) {
      const int u = __builtin_ctz(f);
      f &= f - 1;
      next |= adj[at(u)];
    }
    frontier = next & ~visited;
    visited |= frontier;
  }
  return visited;
}

std::array<std::int8_t, kNumLocations> distances_from(const BrassData& d, std::uint32_t origins_mask) {
  std::array<std::uint32_t, kNumLocations> adj{};
  build_adj(d, adj);
  std::array<std::int8_t, kNumLocations> dist{};
  dist.fill(-1);
  std::uint32_t visited = origins_mask;
  std::uint32_t frontier = origins_mask;
  std::int8_t step = 0;
  while (frontier) {
    std::uint32_t f = frontier;
    std::uint32_t next = 0;
    while (f) {
      const int u = __builtin_ctz(f);
      f &= f - 1;
      dist[at(u)] = step;
      next |= adj[at(u)];
    }
    frontier = next & ~visited;
    visited |= frontier;
    ++step;
  }
  return dist;
}

bool is_connected_to_merchant(const BrassData& d, std::uint32_t origins_mask) {
  return (connected_mask(d, origins_mask) & kAllMerchantsMask) != 0;
}

std::uint32_t player_network_mask(const BrassData& d, int p) {
  std::uint32_t mask = 0;
  for (int s = 0; s < kNumBoardSlots; ++s) {
    if (d.slot_owner[at(s)] == p) mask |= (1u << kBoardSlots[at(s)].town);
  }
  for (int l = 0; l < kNumLinks; ++l) {
    if (d.link_owner[at(l)] == p) mask |= link_ends_mask(l);
  }
  return mask;
}

std::uint64_t buildable_links_mask(const BrassData& d, int p) {
  if (d.links_left[at(p)] <= 0) return 0;
  const std::uint32_t net = player_network_mask(d, p);
  std::uint64_t mask = 0;
  for (int l = 0; l < kNumLinks; ++l) {
    if (d.link_owner[at(l)] >= 0) continue;
    const auto& lk = kLinks[at(l)];
    if (d.era == kEraCanal ? !lk.canal : !lk.rail) continue;
    if (net == 0 || (link_ends_mask(l) & net) != 0) mask |= (1ULL << l);
  }
  return mask;
}

int link_icons_at(const BrassData& d, int loc, bool include_unflipped) {
  if (is_merchant_loc(loc)) return 2;
  int total = 0;
  const int start = kTownSlotStart[at(loc)];
  const int cnt = kTownSlotCount[at(loc)];
  for (int i = 0; i < cnt; ++i) {
    const int s = start + i;
    if (d.slot_owner[at(s)] < 0) continue;
    if (include_unflipped || d.slot_flipped[at(s)]) {
      total += tile_spec(d.slot_industry[at(s)], d.slot_level[at(s)]).link_vp;
    }
  }
  return total;
}

int min_coal_cost(const BrassData& d, std::uint32_t origins_mask, int need) {
  if (need <= 0) return 0;
  const std::uint32_t reach = connected_mask(d, origins_mask);
  int free_coal = 0;
  for (int s = 0; s < kNumBoardSlots; ++s) {
    if (d.slot_owner[at(s)] >= 0 && d.slot_industry[at(s)] == kIndCoalMine && d.slot_resources[at(s)] > 0) {
      if (reach & (1u << kBoardSlots[at(s)].town)) free_coal += d.slot_resources[at(s)];
    }
  }
  if (free_coal >= need) return 0;
  if ((reach & kAllMerchantsMask) == 0) return -1;
  const int buy = need - free_coal;
  int cost = 0;
  int held = d.coal_market;
  for (int i = 0; i < buy; ++i) {
    cost += coal_buy_price(held);
    if (held > 0) --held;
  }
  return cost;
}

int min_iron_cost(const BrassData& d, int need) {
  if (need <= 0) return 0;
  int free_iron = 0;
  for (int s = 0; s < kNumBoardSlots; ++s) {
    if (d.slot_owner[at(s)] >= 0 && d.slot_industry[at(s)] == kIndIronWorks && d.slot_resources[at(s)] > 0) {
      free_iron += d.slot_resources[at(s)];
    }
  }
  if (free_iron >= need) return 0;
  const int buy = need - free_iron;
  int cost = 0;
  int held = d.iron_market;
  for (int i = 0; i < buy; ++i) {
    cost += iron_buy_price(held);
    if (held > 0) --held;
  }
  return cost;
}

bool has_beer_for_rail_link(const BrassData& d, int p, int link_id) {
  const std::uint32_t reach = connected_mask(d, link_ends_mask(link_id));
  for (int s = 0; s < kNumBoardSlots; ++s) {
    if (d.slot_owner[at(s)] < 0 || d.slot_industry[at(s)] != kIndBrewery || d.slot_resources[at(s)] <= 0) continue;
    if (d.slot_owner[at(s)] == p || (reach & (1u << kBoardSlots[at(s)].town))) return true;
  }
  return false;
}

bool has_beer_for_sale(const BrassData& d, int p, int town, int mslot, int need) {
  if (need <= 0) return true;
  const std::uint32_t reach = connected_mask(d, 1u << town);
  int avail = (mslot >= 0) ? d.merchant_beer[at(mslot)] : 0;
  for (int s = 0; s < kNumBoardSlots; ++s) {
    if (d.slot_owner[at(s)] < 0 || d.slot_industry[at(s)] != kIndBrewery || d.slot_resources[at(s)] <= 0) continue;
    if (d.slot_owner[at(s)] == p || (reach & (1u << kBoardSlots[at(s)].town))) avail += d.slot_resources[at(s)];
  }
  return avail >= need;
}

bool can_build_slot_ind(const BrassData& d, int p, int card_kind, int slot, int ind, bool card_already_discarded) {
  if (card_kind < 0 || card_kind >= kNumCardKinds || slot < 0 || slot >= kNumBoardSlots ||
      ind < 0 || ind >= kNumIndustries) {
    return false;
  }
  if (!card_already_discarded && d.count_card_kind_in_hand(p, card_kind) <= 0) return false;
  const auto& ck = kCardKindSpecs[at(card_kind)];
  const auto& bs = kBoardSlots[at(slot)];
  const int town = bs.town;

  // Card permission check.
  if (ck.is_location) {
    if (ck.is_wild) {
      if (is_farm_brewery(town)) return false;
    } else {
      if (town != ck.town) return false;
    }
  } else {
    // Industry card or Wild Industry: must be in player's network (unless player has no tiles/links on board).
    if (!ck.is_wild && ind != ck.industry) return false;
    const std::uint32_t net = player_network_mask(d, p);
    if (net != 0 && (net & (1u << town)) == 0) return false;
  }

  // Mat & era check.
  const int lv = d.lowest_level(p, ind);
  if (lv <= 0) return false;
  const auto& sp = tile_spec(ind, lv);
  if (!tile_buildable_in(sp, d.era)) return false;

  // Slot occupancy / overbuild check.
  const int owner = d.slot_owner[at(slot)];
  const bool is_overbuild = (owner >= 0);
  if (!is_overbuild) {
    if ((bs.allowed_mask & ind_bit(ind)) == 0) return false;
    // Forced pure-slot rule: if an empty single-industry slot for `ind` exists in this town, must use one.
    if (!bs.is_single) {
      const int start = kTownSlotStart[at(town)];
      const int cnt = kTownSlotCount[at(town)];
      for (int i = 0; i < cnt; ++i) {
        const int other = start + i;
        if (d.slot_owner[at(other)] < 0 && kBoardSlots[at(other)].is_single &&
            (kBoardSlots[at(other)].allowed_mask & ind_bit(ind)) != 0) {
          return false;
        }
      }
    }
  } else {
    if (d.slot_industry[at(slot)] != ind || lv <= d.slot_level[at(slot)]) return false;
    if (owner != p) {
      if ((ind != kIndCoalMine && ind != kIndIronWorks) || !resource_exhausted(d, ind)) return false;
    }
  }

  // Canal Era: max 1 industry tile per player per town (overbuilding own tile is allowed).
  if (d.era == kEraCanal) {
    const int start = kTownSlotStart[at(town)];
    const int cnt = kTownSlotCount[at(town)];
    for (int i = 0; i < cnt; ++i) {
      const int other = start + i;
      if (other != slot && d.slot_owner[at(other)] == p) return false;
    }
  }

  // Cost & resource check.
  const int cc = min_coal_cost(d, 1u << town, sp.coal_cost);
  if (cc < 0) return false;
  const int ic = min_iron_cost(d, sp.iron_cost);
  if (sp.cost + cc + ic > d.money[at(p)]) return false;
  return true;
}

bool can_sell_tile_to_merchant(const BrassData& d, int p, int slot, int mslot) {
  if (slot < 0 || slot >= kNumBoardSlots || mslot < 0 || mslot >= kNumMerchantSlots) return false;
  if (d.slot_owner[at(slot)] != p || d.slot_flipped[at(slot)]) return false;
  const int ind = d.slot_industry[at(slot)];
  if (!is_sellable_industry(ind)) return false;
  if (!merchant_accepts(d.merchant_kind[at(mslot)], ind)) return false;
  const int town = kBoardSlots[at(slot)].town;
  const int mloc = kMerchantSlotSpecs[at(mslot)].merchant_loc;
  if ((connected_mask(d, 1u << town) & (1u << mloc)) == 0) return false;
  const int need = tile_spec(ind, d.slot_level[at(slot)]).beer_to_sell;
  return has_beer_for_sale(d, p, town, mslot, need);
}

// ---- BrassRules::legal_actions ---------------------------------------------------------------

bool BrassRules::validate_action(const IGameState& state, ActionId action) const {
  std::vector<ActionId> leg;
  legal_actions_into(state, &leg);
  return std::find(leg.begin(), leg.end(), action) != leg.end();
}

std::vector<ActionId> BrassRules::legal_actions(const IGameState& state) const {
  std::vector<ActionId> out;
  legal_actions_into(state, &out);
  return out;
}

void BrassRules::do_action_fast_impl(IGameState& state, ActionId action, std::mt19937_64& /*rng*/) const {
  apply_action(state, action);
}

UndoToken BrassRules::do_action_deterministic_impl(IGameState& state, ActionId action) const {
  auto& st = checked_cast<BrassState>(state);
  st.undo_stack_.push_back(st.data);
  UndoToken tok;
  tok.undo_depth = static_cast<std::uint32_t>(st.undo_stack_.size());
  apply_action(state, action);
  return tok;
}

void BrassRules::undo_action_impl(IGameState& state, const UndoToken& /*token*/) const {
  auto& st = checked_cast<BrassState>(state);
  if (st.undo_stack_.empty()) return;
  st.data = st.undo_stack_.back();
  st.undo_stack_.pop_back();
}

void BrassRules::legal_actions_into(const IGameState& state, std::vector<ActionId>* out) const {
  out->clear();
  const auto& d = checked_cast<BrassState>(state).data;
  if (d.terminal) return;
  const int p = d.current_player;

  switch (static_cast<Phase>(d.phase)) {
    case kPhaseChooseAction: {
      if (d.hand_count[at(p)] <= 0) return;

      // 0: Build
      bool can_build = false;
      for (int k = 0; k < kNumCardKinds && !can_build; ++k) {
        if (d.count_card_kind_in_hand(p, k) <= 0) continue;
        for (int s = 0; s < kNumBoardSlots && !can_build; ++s) {
          for (int ind = 0; ind < kNumIndustries; ++ind) {
            if (can_build_slot_ind(d, p, k, s, ind)) { can_build = true; break; }
          }
        }
      }
      if (can_build) out->push_back(kActBuild);

      // 1: Network
      bool can_net = false;
      const std::uint64_t lmask = buildable_links_mask(d, p);
      if (lmask != 0) {
        if (d.era == kEraCanal) {
          can_net = (d.money[at(p)] >= kCanalLinkCost);
        } else if (d.money[at(p)] >= kRailLinkCost) {
          for (int l = 0; l < kNumLinks; ++l) {
            if (!(lmask & (1ULL << l))) continue;
            const int cc = min_coal_cost(d, link_ends_mask(l), 1);
            if (cc >= 0 && kRailLinkCost + cc <= d.money[at(p)]) { can_net = true; break; }
          }
        }
      }
      if (can_net) out->push_back(kActNetwork);

      // 2: Develop
      if (has_any_developable(d, p) && min_iron_cost(d, 1) <= d.money[at(p)]) {
        out->push_back(kActDevelop);
      }

      // 3: Sell
      if (has_any_sellable_tile(d, p)) {
        out->push_back(kActSell);
      }

      // 4: Loan
      if (income_level(d.income_space[at(p)]) - kLoanIncomePenalty >= kMinIncomeLevel) {
        out->push_back(kActLoan);
      }

      // 5: Scout
      if (d.hand_count[at(p)] >= 3 && !d.has_wild_in_hand(p) && d.wild_loc_pool >= 1 && d.wild_ind_pool >= 1) {
        out->push_back(kActScout);
      }

      // 6: Pass (always legal when holding a card)
      out->push_back(kActPass);
      return;
    }

    case kPhaseBuildPickCard: {
      for (int k = 0; k < kNumCardKinds; ++k) {
        if (d.count_card_kind_in_hand(p, k) <= 0) continue;
        bool ok = false;
        for (int s = 0; s < kNumBoardSlots && !ok; ++s) {
          for (int ind = 0; ind < kNumIndustries; ++ind) {
            if (can_build_slot_ind(d, p, k, s, ind)) { ok = true; break; }
          }
        }
        if (ok) out->push_back(kActCardBase + k);
      }
      return;
    }

    case kPhaseBuildPickSlot: {
      for (int s = 0; s < kNumBoardSlots; ++s) {
        for (int ind = 0; ind < kNumIndustries; ++ind) {
          if (can_build_slot_ind(d, p, d.pending_card_kind, s, ind, true)) {
            out->push_back(kActSlotBase + s);
            break;
          }
        }
      }
      return;
    }

    case kPhaseBuildPickIndustry: {
      for (int ind = 0; ind < kNumIndustries; ++ind) {
        if (can_build_slot_ind(d, p, d.pending_card_kind, d.pending_slot, ind, true)) {
          out->push_back(kActIndBase + ind);
        }
      }
      return;
    }

    case kPhaseNetworkPickLink1: {
      const std::uint64_t lmask = buildable_links_mask(d, p);
      for (int l = 0; l < kNumLinks; ++l) {
        if (!(lmask & (1ULL << l))) continue;
        if (d.era == kEraCanal) {
          if (d.money[at(p)] >= kCanalLinkCost) out->push_back(kActLinkBase + l);
        } else {
          const int cc = min_coal_cost(d, link_ends_mask(l), 1);
          if (cc >= 0 && kRailLinkCost + cc <= d.money[at(p)]) out->push_back(kActLinkBase + l);
        }
      }
      return;
    }

    case kPhaseNetworkPickLink2: {
      out->push_back(kActDone);
      if (d.links_left[at(p)] > 0 && d.money[at(p)] >= kRailSecondLinkExtraCost) {
        const std::uint64_t lmask = buildable_links_mask(d, p);
        for (int l = 0; l < kNumLinks; ++l) {
          if (!(lmask & (1ULL << l))) continue;
          const int cc = min_coal_cost(d, link_ends_mask(l), 1);
          if (cc < 0 || kRailSecondLinkExtraCost + cc > d.money[at(p)]) continue;
          if (has_beer_for_rail_link(d, p, l)) out->push_back(kActLinkBase + l);
        }
      }
      return;
    }

    case kPhaseDevelopPick1: {
      for (int ind = 0; ind < kNumIndustries; ++ind) {
        const int lv = d.lowest_level(p, ind);
        if (lv > 0 && tile_spec(ind, lv).can_develop) out->push_back(kActIndBase + ind);
      }
      return;
    }

    case kPhaseDevelopPick2: {
      out->push_back(kActDone);
      if (min_iron_cost(d, 1) <= d.money[at(p)]) {
        for (int ind = 0; ind < kNumIndustries; ++ind) {
          const int lv = d.lowest_level(p, ind);
          if (lv > 0 && tile_spec(ind, lv).can_develop) out->push_back(kActIndBase + ind);
        }
      }
      return;
    }

    case kPhaseSellPickTile: {
      if (d.pending_sell_count > 0) out->push_back(kActDone);
      for (int s = 0; s < kNumBoardSlots; ++s) {
        if (d.slot_owner[at(s)] != p || d.slot_flipped[at(s)] || !is_sellable_industry(d.slot_industry[at(s)])) continue;
        for (int ms = 0; ms < kNumMerchantSlots; ++ms) {
          if (can_sell_tile_to_merchant(d, p, s, ms)) {
            out->push_back(kActSlotBase + s);
            break;
          }
        }
      }
      return;
    }

    case kPhaseSellPickMerchant: {
      for (int ms = 0; ms < kNumMerchantSlots; ++ms) {
        if (can_sell_tile_to_merchant(d, p, d.pending_slot, ms)) out->push_back(kActMerchBase + ms);
      }
      return;
    }

    case kPhaseScoutPickCard: {
      // Canonical non-decreasing selection of 3 non-wild cards from hand.
      const int need_after = 2 - d.pending_scout_count;  // cards still needed after this pick
      for (int k = d.pending_scout_min_kind; k < kCardKindWildLoc; ++k) {
        const int cnt_k = d.count_card_kind_in_hand(p, k);
        if (cnt_k <= 0) continue;
        // Count how many cards of kind >= k remain after taking one of kind k.
        int rem_ge = cnt_k - 1;
        for (int j = k + 1; j < kCardKindWildLoc; ++j) rem_ge += d.count_card_kind_in_hand(p, j);
        if (rem_ge >= need_after) out->push_back(kActCardBase + k);
      }
      return;
    }

    case kPhaseDiscardFuelCard: {
      for (int k = 0; k < kNumCardKinds; ++k) {
        if (d.count_card_kind_in_hand(p, k) > 0) out->push_back(kActCardBase + k);
      }
      return;
    }

    case kPhasePickCoalSource: {
      for (int s : nearest_coal_mine_slots(d, current_coal_origins(d))) out->push_back(kActSlotBase + s);
      return;
    }

    case kPhasePickIronSource: {
      for (int s : available_iron_works_slots(d)) out->push_back(kActSlotBase + s);
      return;
    }

    case kPhasePickBeerSource: {
      legal_beer_actions(d, out);
      return;
    }

    case kPhaseMerchantFreeDev: {
      for (int ind = 0; ind < kNumIndustries; ++ind) {
        const int lv = d.lowest_level(p, ind);
        if (lv > 0 && tile_spec(ind, lv).can_develop) out->push_back(kActIndBase + ind);
      }
      return;
    }

    case kPhaseShortfallSell: {
      const int sp = d.pending_shortfall_player;
      for (int s = 0; s < kNumBoardSlots; ++s) {
        if (d.slot_owner[at(s)] == sp && (tile_spec(d.slot_industry[at(s)], d.slot_level[at(s)]).cost / 2) > 0) {
          out->push_back(kActSlotBase + s);
        }
      }
      return;
    }
  }
}

// ---- BrassRules::apply_action ----------------------------------------------------------------

void BrassRules::apply_action(IGameState& state, ActionId action) const {
  auto& st = checked_cast<BrassState>(state);
  auto& d = st.data;
  if (d.terminal) throw std::logic_error("brass: apply_action on terminal state");
  d.ply += 1;
  const int p = d.current_player;

  switch (static_cast<Phase>(d.phase)) {
    case kPhaseChooseAction: {
      d.pending_action = static_cast<std::int8_t>(action);
      if (action == kActBuild) {
        d.phase = kPhaseBuildPickCard;
      } else if (action == kActNetwork) {
        d.phase = kPhaseNetworkPickLink1;
      } else if (action == kActDevelop) {
        d.phase = kPhaseDevelopPick1;
      } else if (action == kActSell) {
        d.pending_sell_count = 0;
        d.phase = kPhaseSellPickTile;
      } else if (action == kActLoan) {
        d.money[at(p)] += kLoanAmount;
        const int new_lv = income_level(d.income_space[at(p)]) - kLoanIncomePenalty;
        d.income_space[at(p)] = static_cast<std::int8_t>(highest_space_of_level(new_lv));
        enter_fuel_discard_or_finish(d);
      } else if (action == kActScout) {
        d.pending_scout_count = 0;
        d.pending_scout_min_kind = 0;
        d.pending_scout_kinds = {-1, -1, -1};
        d.phase = kPhaseScoutPickCard;
      } else if (action == kActPass) {
        enter_fuel_discard_or_finish(d);
      } else {
        throw std::invalid_argument("brass: invalid top-level action " + std::to_string(action));
      }
      advance_forced_phases(d);
      return;
    }

    case kPhaseBuildPickCard: {
      const int kind = action - kActCardBase;
      if (kind < 0 || kind >= kNumCardKinds) throw std::invalid_argument("brass: invalid build card");
      d.pending_card_kind = static_cast<std::int8_t>(kind);
      discard_card_kind(d, p, kind);
      d.phase = kPhaseBuildPickSlot;
      advance_forced_phases(d);
      return;
    }

    case kPhaseBuildPickSlot: {
      const int s = action - kActSlotBase;
      if (s < 0 || s >= kNumBoardSlots) throw std::invalid_argument("brass: invalid build slot");
      d.pending_slot = static_cast<std::int8_t>(s);
      d.phase = kPhaseBuildPickIndustry;
      advance_forced_phases(d);
      return;
    }

    case kPhaseBuildPickIndustry: {
      const int ind = action - kActIndBase;
      if (ind < 0 || ind >= kNumIndustries) throw std::invalid_argument("brass: invalid build industry");
      d.pending_ind = static_cast<std::int8_t>(ind);
      const int lv = d.lowest_level(p, ind);
      const auto& sp = tile_spec(ind, lv);
      d.pending_iron_after_coal = sp.iron_cost;
      if (sp.coal_cost > 0) {
        begin_coal_sourcing(d, 1u << kBoardSlots[at(d.pending_slot)].town, sp.coal_cost, kResumeBuild);
      } else if (sp.iron_cost > 0) {
        d.pending_iron_after_coal = 0;
        begin_iron_sourcing(d, sp.iron_cost, kResumeBuild);
      } else {
        finalize_build(d);
      }
      advance_forced_phases(d);
      return;
    }

    case kPhaseNetworkPickLink1: {
      const int l = action - kActLinkBase;
      if (l < 0 || l >= kNumLinks) throw std::invalid_argument("brass: invalid link1");
      d.pending_link = static_cast<std::int8_t>(l);
      d.link_owner[at(l)] = static_cast<std::int8_t>(p);
      d.links_left[at(p)] -= 1;
      if (d.era == kEraCanal) {
        spend_money(d, p, kCanalLinkCost);
        enter_fuel_discard_or_finish(d);
      } else {
        spend_money(d, p, kRailLinkCost);
        begin_coal_sourcing(d, link_ends_mask(l), 1, kResumeNetworkLink1);
      }
      advance_forced_phases(d);
      return;
    }

    case kPhaseNetworkPickLink2: {
      if (action == kActDone) {
        enter_fuel_discard_or_finish(d);
        advance_forced_phases(d);
        return;
      }
      const int l = action - kActLinkBase;
      if (l < 0 || l >= kNumLinks) throw std::invalid_argument("brass: invalid link2");
      d.pending_link = static_cast<std::int8_t>(l);
      d.link_owner[at(l)] = static_cast<std::int8_t>(p);
      d.links_left[at(p)] -= 1;
      spend_money(d, p, kRailSecondLinkExtraCost);
      d.pending_ind = 0;  // 0 = coal pending, 1 = beer pending
      begin_coal_sourcing(d, link_ends_mask(l), 1, kResumeNetworkLink2);
      advance_forced_phases(d);
      return;
    }

    case kPhaseDevelopPick1: {
      const int ind = action - kActIndBase;
      if (ind < 0 || ind >= kNumIndustries) throw std::invalid_argument("brass: invalid dev1");
      d.pending_ind = static_cast<std::int8_t>(ind);
      begin_iron_sourcing(d, 1, kResumeDevelop1);
      advance_forced_phases(d);
      return;
    }

    case kPhaseDevelopPick2: {
      if (action == kActDone) {
        enter_fuel_discard_or_finish(d);
        advance_forced_phases(d);
        return;
      }
      const int ind = action - kActIndBase;
      if (ind < 0 || ind >= kNumIndustries) throw std::invalid_argument("brass: invalid dev2");
      d.pending_ind = static_cast<std::int8_t>(ind);
      begin_iron_sourcing(d, 1, kResumeDevelop2);
      advance_forced_phases(d);
      return;
    }

    case kPhaseSellPickTile: {
      if (action == kActDone) {
        enter_fuel_discard_or_finish(d);
        advance_forced_phases(d);
        return;
      }
      const int s = action - kActSlotBase;
      if (s < 0 || s >= kNumBoardSlots) throw std::invalid_argument("brass: invalid sell slot");
      d.pending_slot = static_cast<std::int8_t>(s);
      d.phase = kPhaseSellPickMerchant;
      advance_forced_phases(d);
      return;
    }

    case kPhaseSellPickMerchant: {
      const int ms = action - kActMerchBase;
      if (ms < 0 || ms >= kNumMerchantSlots) throw std::invalid_argument("brass: invalid merchant slot");
      d.pending_mslot = static_cast<std::int8_t>(ms);
      d.pending_merchant_beer_used = 0;
      const int s = d.pending_slot;
      const int need = tile_spec(d.slot_industry[at(s)], d.slot_level[at(s)]).beer_to_sell;
      if (need == 0) {
        finalize_sell_tile(d);
      } else {
        begin_beer_sourcing(d, need, kResumeSellTile);
      }
      advance_forced_phases(d);
      return;
    }

    case kPhaseScoutPickCard: {
      const int kind = action - kActCardBase;
      if (kind < 0 || kind >= kCardKindWildLoc) throw std::invalid_argument("brass: invalid scout card");
      discard_card_kind(d, p, kind);
      d.pending_scout_kinds[at(d.pending_scout_count)] = static_cast<std::int8_t>(kind);
      d.pending_scout_count += 1;
      d.pending_scout_min_kind = static_cast<std::int8_t>(kind);
      if (d.pending_scout_count >= 3) {
        d.wild_loc_pool -= 1;
        d.wild_ind_pool -= 1;
        d.wild_loc_in_hand[at(p)] += 1;
        d.wild_ind_in_hand[at(p)] += 1;
        d.hand_count[at(p)] += 2;
        finish_macro_action(d);
      }
      advance_forced_phases(d);
      return;
    }

    case kPhaseDiscardFuelCard: {
      const int kind = action - kActCardBase;
      if (kind < 0 || kind >= kNumCardKinds) throw std::invalid_argument("brass: invalid fuel card");
      discard_card_kind(d, p, kind);
      finish_macro_action(d);
      advance_forced_phases(d);
      return;
    }

    case kPhasePickCoalSource: {
      const int s = action - kActSlotBase;
      if (s < 0 || s >= kNumBoardSlots) throw std::invalid_argument("brass: invalid coal slot");
      consume_one_coal_from_slot_or_market(d, s);
      if (d.pending_res_left > 0) {
        begin_coal_sourcing(d, current_coal_origins(d), d.pending_res_left, static_cast<ResumeKind>(d.resume_kind));
      } else {
        resume_after_resource(d);
      }
      advance_forced_phases(d);
      return;
    }

    case kPhasePickIronSource: {
      const int s = action - kActSlotBase;
      if (s < 0 || s >= kNumBoardSlots) throw std::invalid_argument("brass: invalid iron slot");
      consume_one_iron_from_slot_or_market(d, s);
      if (d.pending_res_left > 0) {
        begin_iron_sourcing(d, d.pending_res_left, static_cast<ResumeKind>(d.resume_kind));
      } else {
        resume_after_resource(d);
      }
      advance_forced_phases(d);
      return;
    }

    case kPhasePickBeerSource: {
      d.pending_res_left -= 1;
      if (action == kActUseMerchantBeer) {
        d.merchant_beer[at(d.pending_mslot)] -= 1;
        d.pending_merchant_beer_used = 1;
        trigger_merchant_bonus(d, p, d.pending_mslot);
        if (d.phase == kPhaseMerchantFreeDev) {
          advance_forced_phases(d);
          return;
        }
      } else {
        const int s = action - kActSlotBase;
        if (s < 0 || s >= kNumBoardSlots) throw std::invalid_argument("brass: invalid beer slot");
        d.slot_resources[at(s)] -= 1;
        if (d.slot_resources[at(s)] == 0) flip_slot(d, s);
      }
      if (d.pending_res_left > 0) {
        begin_beer_sourcing(d, d.pending_res_left, static_cast<ResumeKind>(d.resume_kind));
      } else {
        resume_after_resource(d);
      }
      advance_forced_phases(d);
      return;
    }

    case kPhaseMerchantFreeDev: {
      const int ind = action - kActIndBase;
      if (ind < 0 || ind >= kNumIndustries) throw std::invalid_argument("brass: invalid merchant free dev");
      const int lv = d.lowest_level(p, ind);
      d.mat_counts[at(p)][at(ind)][at(lv - 1)] -= 1;
      if (d.pending_res_left > 0) {
        begin_beer_sourcing(d, d.pending_res_left, kResumeSellTile);
      } else {
        finalize_sell_tile(d);
      }
      advance_forced_phases(d);
      return;
    }

    case kPhaseShortfallSell: {
      const int s = action - kActSlotBase;
      if (s < 0 || s >= kNumBoardSlots) throw std::invalid_argument("brass: invalid shortfall slot");
      apply_shortfall_sell_slot(d, s);
      advance_forced_phases(d);
      return;
    }
  }
}

// ---- Public Events Extraction (for BrassBeliefTracker, perspective-agnostic) -----------------

std::vector<PublicEvent> extract_events_brass(const IGameState& before, ActionId action,
                                              const IGameState& after, int /*perspective*/) {
  const auto& b = checked_cast<BrassState>(before).data;
  const auto& a = checked_cast<BrassState>(after).data;
  std::vector<PublicEvent> events;

  // 1. Era transition event (Canal -> Rail): resets per-era card memory in tracker.
  if (b.era == kEraCanal && a.era == kEraRail) {
    AnyMap payload;
    payload["era"] = std::any(static_cast<int>(a.era));
    events.emplace_back("era_changed", std::move(payload));
  }

  // 2. Public card reveal / discard events (derived purely from public state diff!).
  const int actor = b.current_player;
  // Detect which card kind was just publicly discarded in this transition (0..19).
  int revealed_kind = -1;
  for (int c = 0; c < kDeckSize; ++c) {
    if (b.public_discard[at(c)] == 0 && a.public_discard[at(c)] == 1) {
      revealed_kind = kCardIdToKind[at(c)];
      break;
    }
  }
  if (revealed_kind < 0) {
    if (a.wild_loc_in_hand[at(actor)] < b.wild_loc_in_hand[at(actor)]) revealed_kind = kCardKindWildLoc;
    else if (a.wild_ind_in_hand[at(actor)] < b.wild_ind_in_hand[at(actor)]) revealed_kind = kCardKindWildInd;
  }

  // Emit structured public action event when a card is played/discarded.
  if (revealed_kind >= 0) {
    AnyMap payload;
    payload["actor"] = std::any(actor);
    payload["era"] = std::any(static_cast<int>(b.era));
    payload["round"] = std::any(static_cast<int>(b.round));
    payload["action_kind"] = std::any(static_cast<int>(b.pending_action >= 0 ? b.pending_action : action));
    payload["card_kind"] = std::any(revealed_kind);
    payload["money_before"] = std::any(b.money[at(actor)]);

    int target_loc = -1;
    int target_ind = -1;
    bool in_net = false;
    if (b.pending_action == kActBuild && b.pending_slot >= 0) {
      target_loc = kBoardSlots[at(b.pending_slot)].town;
      target_ind = (b.pending_ind >= 0) ? b.pending_ind
                                        : ((action >= kActIndBase && action < kActIndBase + kNumIndustries)
                                               ? (action - kActIndBase)
                                               : -1);
      in_net = (player_network_mask(b, actor) & (1u << target_loc)) != 0;
    } else if (b.pending_action == kActNetwork && b.pending_link >= 0) {
      target_loc = kLinks[at(b.pending_link)].ends[0];
    } else if (b.pending_action == kActSell && b.pending_slot >= 0) {
      target_loc = kBoardSlots[at(b.pending_slot)].town;
    }
    payload["target_loc"] = std::any(target_loc);
    payload["target_ind"] = std::any(target_ind);
    payload["in_network"] = std::any(in_net ? 1 : 0);

    // Public snapshot of empty slots in hot towns (with location cards) so tracker can note missed builds.
    std::uint32_t open_towns = 0;
    for (int t = 0; t < kNumTowns; ++t) {
      if (kTownToCardKind[at(t)] < 0) continue;
      const int start = kTownSlotStart[at(t)];
      const int cnt = kTownSlotCount[at(t)];
      for (int i = 0; i < cnt; ++i) {
        if (b.slot_owner[at(start + i)] < 0) { open_towns |= (1u << t); break; }
      }
    }
    payload["open_towns_mask"] = std::any(static_cast<int>(open_towns));
    events.emplace_back("card_action", std::move(payload));
  }

  // 2b. Tile built event (captures exact built town & industry even when card was picked on an earlier ply).
  for (int s = 0; s < kNumBoardSlots; ++s) {
    if (a.slot_owner[at(s)] == actor &&
        (b.slot_owner[at(s)] != actor || a.slot_level[at(s)] != b.slot_level[at(s)])) {
      AnyMap payload;
      payload["actor"] = std::any(actor);
      payload["town"] = std::any(static_cast<int>(kBoardSlots[at(s)].town));
      payload["industry"] = std::any(static_cast<int>(a.slot_industry[at(s)]));
      payload["in_network"] = std::any((player_network_mask(b, actor) & (1u << kBoardSlots[at(s)].town)) ? 1 : 0);
      events.emplace_back("tile_built", std::move(payload));
      break;
    }
  }

  // 3. Link placement event (records which towns actor just connected to!).
  if (b.phase == kPhaseNetworkPickLink1 || (b.phase == kPhaseNetworkPickLink2 && action != kActDone)) {
    const int l = action - kActLinkBase;
    if (l >= 0 && l < kNumLinks) {
      AnyMap payload;
      payload["actor"] = std::any(actor);
      payload["link"] = std::any(l);
      events.emplace_back("link_built", std::move(payload));
    }
  }

  return events;
}

}  // namespace board_ai::brass
