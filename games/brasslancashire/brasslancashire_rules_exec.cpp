#include "brasslancashire_rules.h"

#include <algorithm>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>

namespace board_ai::brasslancashire {

namespace {

inline std::size_t at(int i) { return static_cast<std::size_t>(i); }

inline std::uint32_t link_ends_mask(int link_idx) {
  return (1u << kLinks[at(link_idx)].a) | (1u << kLinks[at(link_idx)].b);
}

inline int popcount_u64(std::uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
  return __builtin_popcountll(x);
#else
  int c = 0;
  for (; x; x &= x - 1) ++c;
  return c;
#endif
}

inline int ctz_u64(std::uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
  return __builtin_ctzll(x);
#else
  int c = 0;
  while ((x & 1ULL) == 0) {
    x >>= 1;
    ++c;
  }
  return c;
#endif
}

template <int NPlayers>
void advance_income(BrassLancashireData<NPlayers>& d, int p, int spaces) {
  const int ns = std::min(kMaxIncomeSpace, static_cast<int>(d.income_space[at(p)]) + spaces);
  d.income_space[at(p)] = static_cast<std::int8_t>(ns);
}

template <int NPlayers>
void flip_slot(BrassLancashireData<NPlayers>& d, int s) {
  if (d.slot_flipped[at(s)] != 0) return;
  d.slot_flipped[at(s)] = 1;
  const int owner = d.slot_owner[at(s)];
  const int ind = d.slot_industry[at(s)];
  const int lv = d.slot_level[at(s)];
  advance_income(d, owner, tile_spec(ind, lv).income);
}

template <int NPlayers>
void spend_money(BrassLancashireData<NPlayers>& d, int p, int amount) {
  d.money[at(p)] -= amount;
  d.round_spent[at(p)] += amount;
}

template <int NPlayers>
void discard_card_type(BrassLancashireData<NPlayers>& d, int p, int card_type) {
  const int cid = d.find_card_id_in_hand(p, card_type);
  if (cid < 0) {
    throw std::logic_error("brasslancashire: discard missing card_type " + std::to_string(card_type));
  }
  d.hand_cards[at(p)][at(cid)] = 0;
  d.hand_size[at(p)] -= 1;
  d.public_discard[at(p)][at(d.public_discard_count[at(p)]++)] = static_cast<std::int8_t>(card_type);
}

template <int NPlayers>
void clear_pending(BrassLancashireData<NPlayers>& d) {
  d.phase = kPhaseChooseAction;
  d.resume_kind = kResumeNone;
  d.pending_action = -1;
  d.pending_card1 = -1;
  d.pending_card2 = -1;
  d.pending_slot = -1;
  d.pending_ind = -1;
  d.pending_link1 = -1;
  d.pending_link2 = -1;
  d.pending_coal_left = 0;
  d.pending_iron_left = 0;
  d.pending_sell_count = 0;
  d.pending_develop_count = 0;
}

template <int NPlayers>
void finish_macro_action(BrassLancashireData<NPlayers>& d, std::mt19937_64* rng);
template <int NPlayers>
void resume_after_resource(BrassLancashireData<NPlayers>& d, std::mt19937_64* rng);
template <int NPlayers>
void enter_fuel_discard_or_finish(BrassLancashireData<NPlayers>& d, std::mt19937_64* rng);
template <int NPlayers>
void advance_forced_phases(BrassLancashireData<NPlayers>& d, std::mt19937_64* rng);

template <int NPlayers>
std::uint32_t current_coal_origins(const BrassLancashireData<NPlayers>& d, int* out_extra_link) {
  *out_extra_link = -1;
  if (d.resume_kind == kResumeBuild) {
    return 1u << kBoardSlots[at(d.pending_slot)].city;
  }
  if (d.resume_kind == kResumeNetworkLink1) {
    *out_extra_link = d.pending_link1;
    return link_ends_mask(d.pending_link1);
  }
  if (d.resume_kind == kResumeNetworkLink2) {
    *out_extra_link = d.pending_link2;
    return link_ends_mask(d.pending_link2);
  }
  return 0;
}

template <int NPlayers>
void consume_one_coal(BrassLancashireData<NPlayers>& d, int slot_or_neg1) {
  const int p = d.current_player;
  if (slot_or_neg1 >= 0) {
    d.slot_cubes[at(slot_or_neg1)] -= 1;
    if (d.slot_cubes[at(slot_or_neg1)] == 0) flip_slot(d, slot_or_neg1);
  } else {
    const int price = coal_buy_price(d.coal_market);
    if (d.coal_market > 0) d.coal_market -= 1;
    spend_money(d, p, price);
  }
  d.pending_coal_left -= 1;
}

template <int NPlayers>
void consume_one_iron(BrassLancashireData<NPlayers>& d, int slot_or_neg1) {
  const int p = d.current_player;
  if (slot_or_neg1 >= 0) {
    d.slot_cubes[at(slot_or_neg1)] -= 1;
    if (d.slot_cubes[at(slot_or_neg1)] == 0) flip_slot(d, slot_or_neg1);
  } else {
    const int price = iron_buy_price(d.iron_market);
    if (d.iron_market > 0) d.iron_market -= 1;
    spend_money(d, p, price);
  }
  d.pending_iron_left -= 1;
}

template <int NPlayers>
void begin_coal_sourcing(BrassLancashireData<NPlayers>& d,
                         std::uint32_t origins_mask,
                         int extra_link,
                         int need,
                         ResumeKind resume,
                         std::mt19937_64* rng) {
  d.resume_kind = resume;
  d.pending_coal_left = static_cast<std::int8_t>(need);
  while (d.pending_coal_left > 0) {
    const std::uint64_t mask = closest_coal_mines_mask(d, origins_mask, extra_link);
    if (mask == 0) {
      consume_one_coal(d, -1);
    } else if (popcount_u64(mask) == 1) {
      consume_one_coal(d, ctz_u64(mask));
    } else {
      d.phase = kPhasePickCoalSource;
      return;
    }
  }
  resume_after_resource(d, rng);
}

template <int NPlayers>
void begin_iron_sourcing(BrassLancashireData<NPlayers>& d,
                         int need,
                         ResumeKind resume,
                         std::mt19937_64* rng) {
  d.resume_kind = resume;
  d.pending_iron_left = static_cast<std::int8_t>(need);
  while (d.pending_iron_left > 0) {
    const std::uint64_t mask = available_iron_works_mask(d);
    if (mask == 0) {
      consume_one_iron(d, -1);
    } else if (popcount_u64(mask) == 1) {
      consume_one_iron(d, ctz_u64(mask));
    } else {
      d.phase = kPhasePickIronSource;
      return;
    }
  }
  resume_after_resource(d, rng);
}

template <int NPlayers>
void finalize_build(BrassLancashireData<NPlayers>& d, std::mt19937_64* rng) {
  const int p = d.current_player;
  const int s = d.pending_slot;
  const int ind = d.pending_ind;
  const int lv = d.lowest_level(p, ind);
  const TileSpec& sp = tile_spec(ind, lv);

  spend_money(d, p, sp.cost);
  d.mat_counts[at(p)][at(ind)][at(lv)] -= 1;
  d.slot_owner[at(s)] = static_cast<std::int8_t>(p);
  d.slot_industry[at(s)] = static_cast<std::int8_t>(ind);
  d.slot_level[at(s)] = static_cast<std::int8_t>(lv);
  d.slot_flipped[at(s)] = 0;
  d.slot_cubes[at(s)] = sp.cubes;

  if (sp.flip_on_build) {
    flip_slot(d, s);
  } else if (ind == kIndIronWorks) {
    int placed = 0;
    const int rev = iron_sell_revenue(d.iron_market, d.slot_cubes[at(s)], &placed);
    d.iron_market += static_cast<std::int8_t>(placed);
    d.slot_cubes[at(s)] -= static_cast<std::int8_t>(placed);
    d.money[at(p)] += rev;
    if (d.slot_cubes[at(s)] == 0) flip_slot(d, s);
  } else if (ind == kIndCoalMine && is_trade_connected(d, 1u << kBoardSlots[at(s)].city)) {
    int placed = 0;
    const int rev = coal_sell_revenue(d.coal_market, d.slot_cubes[at(s)], &placed);
    d.coal_market += static_cast<std::int8_t>(placed);
    d.slot_cubes[at(s)] -= static_cast<std::int8_t>(placed);
    d.money[at(p)] += rev;
    if (d.slot_cubes[at(s)] == 0) flip_slot(d, s);
  }
  finish_macro_action(d, rng);
}

template <int NPlayers>
void apply_sell_to_port(BrassLancashireData<NPlayers>& d, int port_slot, std::mt19937_64* rng) {
  flip_slot(d, port_slot);
  flip_slot(d, d.pending_slot);
  d.pending_sell_count += 1;
  d.pending_slot = -1;
  if (can_sell_any(d, d.current_player)) {
    d.phase = kPhaseSellPickMill;
  } else {
    enter_fuel_discard_or_finish(d, rng);
  }
}

template <int NPlayers>
void apply_sell_to_dcm(BrassLancashireData<NPlayers>& d, std::mt19937_64* rng) {
  const int p = d.current_player;
  const int mill_slot = d.pending_slot;
  d.pending_slot = -1;
  if (d.distant_deck_size <= 0) {
    enter_fuel_discard_or_finish(d, rng);
    return;
  }
  const std::int8_t tile_val = d.distant_deck[at(--d.distant_deck_size)];
  d.distant_deck[at(d.distant_deck_size)] = kDcmEmptySlot;
  d.distant_discards[at(d.distant_discard_count++)] = tile_val;
  const int pos = std::min<int>(kDcmClosedPos, static_cast<int>(d.distant_market_pos) - static_cast<int>(tile_val));
  d.distant_market_pos = static_cast<std::int8_t>(pos);
  if (d.distant_market_pos >= kDcmClosedPos) {
    enter_fuel_discard_or_finish(d, rng);
    return;
  }
  advance_income(d, p, kDcmTrack[at(d.distant_market_pos)]);
  flip_slot(d, mill_slot);
  d.pending_sell_count += 1;
  if (can_sell_any(d, p)) {
    d.phase = kPhaseSellPickMill;
  } else {
    enter_fuel_discard_or_finish(d, rng);
  }
}

template <int NPlayers>
void resume_after_resource(BrassLancashireData<NPlayers>& d, std::mt19937_64* rng) {
  const int p = d.current_player;
  const ResumeKind rk = static_cast<ResumeKind>(d.resume_kind);
  d.resume_kind = kResumeNone;
  switch (rk) {
    case kResumeBuild: {
      if (d.pending_iron_left > 0) {
        begin_iron_sourcing(d, d.pending_iron_left, kResumeBuild, rng);
        return;
      }
      finalize_build(d, rng);
      return;
    }
    case kResumeNetworkLink1:
      if (buildable_second_rail_links_mask(d, p) != 0) {
        d.phase = kPhaseNetworkPickLink2;
        return;
      }
      enter_fuel_discard_or_finish(d, rng);
      return;
    case kResumeNetworkLink2:
      enter_fuel_discard_or_finish(d, rng);
      return;
    case kResumeDevelop1: {
      const int lv = d.lowest_level(p, d.pending_ind);
      d.mat_counts[at(p)][at(d.pending_ind)][at(lv)] -= 1;
      d.pending_ind = -1;
      d.pending_develop_count = 1;
      if (can_develop_any(d, p)) {
        d.phase = kPhaseDevelopPick2;
        return;
      }
      enter_fuel_discard_or_finish(d, rng);
      return;
    }
    case kResumeDevelop2: {
      const int lv = d.lowest_level(p, d.pending_ind);
      d.mat_counts[at(p)][at(d.pending_ind)][at(lv)] -= 1;
      d.pending_ind = -1;
      d.pending_develop_count = 2;
      enter_fuel_discard_or_finish(d, rng);
      return;
    }
    case kResumeNone:
      return;
  }
}

template <int NPlayers>
void enter_fuel_discard_or_finish(BrassLancashireData<NPlayers>& d, std::mt19937_64* rng) {
  const int p = d.current_player;
  int distinct = 0, only_ct = -1;
  for (int ct = 0; ct < kNumCardTypes; ++ct) {
    if (d.count_card_type_in_hand(p, ct) > 0) {
      ++distinct;
      only_ct = ct;
    }
  }
  if (distinct == 1) {
    discard_card_type(d, p, only_ct);
    finish_macro_action(d, rng);
  } else {
    d.phase = kPhaseDiscardFuelCard;
  }
}

template <int NPlayers>
void score_era(BrassLancashireData<NPlayers>& d) {
  using Cfg = BrassLancashireConfig<NPlayers>;
  const int link_cat = (d.era == kEraCanal) ? kScoreCanalLink : kScoreRailLink;
  const int ind_cat = (d.era == kEraCanal) ? kScoreCanalInd : kScoreRailInd;

  for (int l = 0; l < kNumLinks; ++l) {
    const int owner = d.link_owner[at(l)];
    if (owner < 0) continue;
    const int gained = link_icons_at(d, kLinks[at(l)].a, false) + link_icons_at(d, kLinks[at(l)].b, false);
    d.vp[at(owner)] += gained;
    d.score_breakdown[at(owner)][at(link_cat)] += gained;
  }
  d.link_owner.fill(-1);
  for (int p = 0; p < Cfg::kPlayers; ++p) d.links_left[at(p)] = kLinksPerPlayer;

  for (int s = 0; s < kNumBoardSlots; ++s) {
    const int owner = d.slot_owner[at(s)];
    if (owner < 0 || d.slot_flipped[at(s)] == 0) continue;
    const int gained = tile_spec(d.slot_industry[at(s)], d.slot_level[at(s)]).vp;
    d.vp[at(owner)] += gained;
    d.score_breakdown[at(owner)][at(ind_cat)] += gained;
  }
}

template <int NPlayers>
void compute_winner(BrassLancashireData<NPlayers>& d) {
  using Cfg = BrassLancashireConfig<NPlayers>;
  auto key = [&](int p) {
    return std::tuple<int, int, int>(d.vp[at(p)], income_level(d.income_space[at(p)]), d.money[at(p)]);
  };
  auto best = key(0);
  int best_p = 0, ties = 1;
  for (int p = 1; p < Cfg::kPlayers; ++p) {
    const auto k = key(p);
    if (k > best) {
      best = k;
      best_p = p;
      ties = 1;
    } else if (k == best) {
      ++ties;
    }
  }
  d.winner = (ties == 1) ? static_cast<std::int8_t>(best_p) : static_cast<std::int8_t>(-1);
}

template <int NPlayers>
void finish_era_transition(BrassLancashireData<NPlayers>& d, std::mt19937_64* rng) {
  using Cfg = BrassLancashireConfig<NPlayers>;
  score_era(d);
  if (d.era == kEraRail) {
    for (int p = 0; p < Cfg::kPlayers; ++p) {
      const int cash_vp = d.money[at(p)] / 10;
      d.vp[at(p)] += cash_vp;
      d.score_breakdown[at(p)][at(kScoreMoneyMinusShortfall)] += cash_vp;
    }
    d.game_over = true;
    compute_winner(d);
    clear_pending(d);
    return;
  }

  for (int s = 0; s < kNumBoardSlots; ++s) {
    if (d.slot_owner[at(s)] >= 0 && d.slot_level[at(s)] == 1) {
      d.slot_owner[at(s)] = -1;
      d.slot_industry[at(s)] = -1;
      d.slot_level[at(s)] = 0;
      d.slot_flipped[at(s)] = 0;
      d.slot_cubes[at(s)] = 0;
    }
  }

  std::mt19937_64 local_rng;
  std::mt19937_64* use_rng = rng;
  if (!use_rng) {
    local_rng.seed(d.reshuffle_seed);
    use_rng = &local_rng;
  }
  auto fy_shuffle = [use_rng](auto& arr) {
    for (int i = static_cast<int>(arr.size()) - 1; i > 0; --i) {
      const int j = static_cast<int>((*use_rng)() % static_cast<std::uint64_t>(i + 1));
      std::swap(arr[at(i)], arr[at(j)]);
    }
  };

  d.distant_market_pos = 0;
  d.distant_discard_count = 0;
  d.distant_discards.fill(kDcmEmptySlot);
  auto dcm_tiles = initial_dcm_tiles<NPlayers>();
  fy_shuffle(dcm_tiles);
  d.distant_deck = dcm_tiles;
  d.distant_deck_size = Cfg::kNumDcmTiles;

  for (int p = 0; p < Cfg::kPlayers; ++p) {
    d.hand_cards[at(p)].fill(0);
    d.hand_size[at(p)] = 0;
    d.public_discard_count[at(p)] = 0;
    d.public_discard[at(p)].fill(-1);
  }
  d.under_deck.fill(-1);
  d.under_deck_size = 0;

  std::array<std::int8_t, Cfg::kDeckSize> new_deck{};
  for (int c = 0; c < Cfg::kDeckSize; ++c) new_deck[at(c)] = static_cast<std::int8_t>(c);
  fy_shuffle(new_deck);
  if (!rng) d.reshuffle_seed = local_rng();

  int top = Cfg::kDeckSize;
  for (int idx = 0; idx < Cfg::kPlayers; ++idx) {
    const int p = d.turn_order[at(idx)];
    for (int k = 0; k < kHandSize; ++k) {
      const int c = new_deck[at(--top)];
      d.hand_cards[at(p)][at(c)] = 1;
    }
    d.hand_size[at(p)] = kHandSize;
  }
  d.deck.fill(-1);
  for (int i = 0; i < top; ++i) d.deck[at(i)] = new_deck[at(i)];
  d.deck_size = static_cast<std::int8_t>(top);
  d.deck_at_round_start = d.deck_size;

  d.era = kEraRail;
  d.round = 1;
  d.turn_idx = 0;
  d.current_player = d.turn_order[0];
  d.actions_left = 2;
  clear_pending(d);
}

template <int NPlayers>
void process_income_from(BrassLancashireData<NPlayers>& d, int start_idx, std::mt19937_64* rng);

template <int NPlayers>
void finish_end_of_round(BrassLancashireData<NPlayers>& d, std::mt19937_64* rng) {
  using Cfg = BrassLancashireConfig<NPlayers>;
  bool all_empty = true;
  for (int p = 0; p < Cfg::kPlayers; ++p) {
    if (d.hand_size[at(p)] > 0) {
      all_empty = false;
      break;
    }
  }
  if ((d.deck_size == 0 && all_empty) || d.round >= Cfg::kRoundsPerEra) {
    finish_era_transition(d, rng);
    return;
  }
  d.round += 1;
  d.turn_idx = 0;
  d.deck_at_round_start = d.deck_size;
  while (d.turn_idx < Cfg::kPlayers) {
    const int p = d.turn_order[at(d.turn_idx)];
    if (d.hand_size[at(p)] > 0) {
      d.current_player = static_cast<std::int8_t>(p);
      d.actions_left = static_cast<std::int8_t>(std::min<int>(2, d.hand_size[at(p)]));
      clear_pending(d);
      return;
    }
    d.turn_idx += 1;
  }
  finish_era_transition(d, rng);
}

template <int NPlayers>
void process_income_from(BrassLancashireData<NPlayers>& d, int start_idx, std::mt19937_64* rng) {
  using Cfg = BrassLancashireConfig<NPlayers>;
  for (int p = start_idx; p < Cfg::kPlayers; ++p) {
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
    bool has_tile = false;
    for (int s = 0; s < kNumBoardSlots; ++s) {
      if (d.slot_owner[at(s)] == p) {
        has_tile = true;
        break;
      }
    }
    if (!has_tile) {
      const int lost = std::min(d.vp[at(p)], owed);
      d.vp[at(p)] -= lost;
      d.score_breakdown[at(p)][at(kScoreMoneyMinusShortfall)] -= lost;
      continue;
    }
    d.pending_shortfall_player = static_cast<std::int8_t>(p);
    d.pending_shortfall_owed = owed;
    d.pending_shortfall_next = static_cast<std::int8_t>(p + 1);
    d.current_player = static_cast<std::int8_t>(p);
    d.phase = kPhaseShortfallSell;
    advance_forced_phases(d, rng);
    return;
  }
  d.pending_shortfall_player = -1;
  d.pending_shortfall_owed = 0;
  d.pending_shortfall_next = 0;
  finish_end_of_round(d, rng);
}

template <int NPlayers>
void start_end_of_round(BrassLancashireData<NPlayers>& d, std::mt19937_64* rng) {
  using Cfg = BrassLancashireConfig<NPlayers>;
  std::stable_sort(d.turn_order.begin(), d.turn_order.end(), [&](std::int8_t a, std::int8_t b) {
    return d.round_spent[at(a)] < d.round_spent[at(b)];
  });
  d.round_spent.fill(0);

  bool all_empty = true;
  for (int p = 0; p < Cfg::kPlayers; ++p) {
    if (d.hand_size[at(p)] > 0) {
      all_empty = false;
      break;
    }
  }
  const bool final_round = (d.deck_size == 0 && all_empty) || (d.round >= Cfg::kRoundsPerEra);
  if (final_round && d.era == kEraRail) {
    finish_era_transition(d, rng);
    return;
  }
  process_income_from(d, 0, rng);
}

template <int NPlayers>
void finish_macro_action(BrassLancashireData<NPlayers>& d, std::mt19937_64* rng) {
  using Cfg = BrassLancashireConfig<NPlayers>;
  const int p = d.current_player;
  const int cost_actions = (d.pending_action == kActDoubleBuild) ? 2 : 1;
  clear_pending(d);
  d.actions_left = static_cast<std::int8_t>(std::max(0, static_cast<int>(d.actions_left) - cost_actions));
  if (d.actions_left > 0 && d.hand_size[at(p)] > 0) return;

  while (d.hand_size[at(p)] < kHandSize && d.deck_size > 0) {
    const int c = d.deck[at(--d.deck_size)];
    d.deck[at(d.deck_size)] = -1;
    if (c >= 0 && c < Cfg::kDeckSize) d.hand_cards[at(p)][at(c)] = 1;
    d.hand_size[at(p)] += 1;
  }

  d.turn_idx += 1;
  while (d.turn_idx < Cfg::kPlayers) {
    const int next_p = d.turn_order[at(d.turn_idx)];
    const int limit = (d.era == kEraCanal && d.round == 1) ? 1 : 2;
    const int acts = std::min<int>(limit, d.hand_size[at(next_p)]);
    if (acts > 0) {
      d.current_player = static_cast<std::int8_t>(next_p);
      d.actions_left = static_cast<std::int8_t>(acts);
      return;
    }
    d.turn_idx += 1;
  }
  start_end_of_round(d, rng);
}

template <int NPlayers>
void apply_shortfall_sell_slot(BrassLancashireData<NPlayers>& d, int slot, std::mt19937_64* rng) {
  const int p = d.pending_shortfall_player;
  const int gain = tile_spec(d.slot_industry[at(slot)], d.slot_level[at(slot)]).cost / 2;
  d.slot_owner[at(slot)] = -1;
  d.slot_industry[at(slot)] = -1;
  d.slot_level[at(slot)] = 0;
  d.slot_flipped[at(slot)] = 0;
  d.slot_cubes[at(slot)] = 0;

  if (gain >= d.pending_shortfall_owed) {
    d.money[at(p)] += gain - d.pending_shortfall_owed;
    d.pending_shortfall_owed = 0;
    process_income_from(d, d.pending_shortfall_next, rng);
    return;
  }
  d.pending_shortfall_owed -= gain;
  bool any_left = false;
  for (int s = 0; s < kNumBoardSlots; ++s) {
    if (d.slot_owner[at(s)] == p) {
      any_left = true;
      break;
    }
  }
  if (!any_left) {
    const int lost = std::min(d.vp[at(p)], d.pending_shortfall_owed);
    d.vp[at(p)] -= lost;
    d.score_breakdown[at(p)][at(kScoreMoneyMinusShortfall)] -= lost;
    d.pending_shortfall_owed = 0;
    process_income_from(d, d.pending_shortfall_next, rng);
  }
}

template <int NPlayers>
void advance_forced_phases(BrassLancashireData<NPlayers>& d, std::mt19937_64* rng) {
  while (!d.game_over) {
    const int p = d.current_player;
    if (d.phase == kPhaseBuildPickCard) {
      int cnt = 0, only_ct = -1;
      for (int ct = 0; ct < kNumCardTypes; ++ct) {
        if (can_build_with_card(d, p, ct, false)) {
          ++cnt;
          only_ct = ct;
        }
      }
      if (cnt == 1) {
        d.pending_card1 = static_cast<std::int8_t>(only_ct);
        discard_card_type(d, p, only_ct);
        d.phase = kPhaseBuildPickSlot;
        continue;
      }
      return;
    }
    if (d.phase == kPhaseDoubleBuildPickCard1 || d.phase == kPhaseDoubleBuildPickCard2) {
      int cnt = 0, only_ct = -1;
      for (int ct = 0; ct < kNumCardTypes; ++ct) {
        if (d.count_card_type_in_hand(p, ct) > 0) {
          ++cnt;
          only_ct = ct;
        }
      }
      if (cnt == 1) {
        discard_card_type(d, p, only_ct);
        if (d.phase == kPhaseDoubleBuildPickCard1) {
          d.pending_card1 = static_cast<std::int8_t>(only_ct);
          d.phase = kPhaseDoubleBuildPickCard2;
        } else {
          d.pending_card2 = static_cast<std::int8_t>(only_ct);
          d.phase = kPhaseBuildPickSlot;
        }
        continue;
      }
      return;
    }
    if (d.phase == kPhaseBuildPickIndustry) {
      const bool is_double = (d.pending_action == kActDoubleBuild);
      int cnt = 0, only_ind = -1;
      for (int ind = 0; ind < kNumIndustries; ++ind) {
        if (can_build_slot_ind(d, p, d.pending_card1, d.pending_slot, ind, is_double, true)) {
          ++cnt;
          only_ind = ind;
        }
      }
      if (cnt == 1) {
        d.pending_ind = static_cast<std::int8_t>(only_ind);
        const TileSpec& sp = tile_spec(only_ind, d.lowest_level(p, only_ind));
        d.pending_iron_left = sp.iron_req;
        if (sp.coal_req > 0) {
          begin_coal_sourcing(d, 1u << kBoardSlots[at(d.pending_slot)].city, -1, sp.coal_req, kResumeBuild, rng);
        } else if (sp.iron_req > 0) {
          begin_iron_sourcing(d, sp.iron_req, kResumeBuild, rng);
        } else {
          finalize_build(d, rng);
        }
        continue;
      }
      return;
    }
    if (d.phase == kPhaseSellPickTarget) {
      int cnt = 0, only_act = -1;
      if (can_sell_mill_to_dcm(d, p, d.pending_slot)) {
        ++cnt;
        only_act = kActSellToDistantMarket;
      }
      for (int port = 0; port < kNumBoardSlots; ++port) {
        if (can_sell_mill_to_port(d, p, d.pending_slot, port)) {
          ++cnt;
          only_act = kActSlotBase + port;
        }
      }
      if (cnt == 1) {
        if (only_act == kActSellToDistantMarket) apply_sell_to_dcm(d, rng);
        else apply_sell_to_port(d, only_act - kActSlotBase, rng);
        continue;
      }
      return;
    }
    if (d.phase == kPhaseShortfallSell) {
      const int sp = d.pending_shortfall_player;
      int cnt = 0, only_s = -1;
      for (int s = 0; s < kNumBoardSlots; ++s) {
        if (d.slot_owner[at(s)] == sp) {
          ++cnt;
          only_s = s;
        }
      }
      if (cnt == 1) {
        apply_shortfall_sell_slot(d, only_s, rng);
        continue;
      }
      return;
    }
    return;
  }
}

template <int NPlayers>
void apply_action_impl(BrassLancashireData<NPlayers>& d, ActionId action, std::mt19937_64* rng) {
  if (d.game_over) throw std::logic_error("brasslancashire: apply_action on terminal state");
  d.ply += 1;
  const int p = d.current_player;

  switch (static_cast<Phase>(d.phase)) {
    case kPhaseChooseAction: {
      d.pending_action = static_cast<std::int8_t>(action);
      if (action == kActBuild) {
        d.phase = kPhaseBuildPickCard;
      } else if (action == kActDoubleBuild) {
        d.phase = kPhaseDoubleBuildPickCard1;
      } else if (action == kActNetwork) {
        d.phase = kPhaseNetworkPickLink1;
      } else if (action == kActDevelop) {
        d.pending_develop_count = 0;
        d.phase = kPhaseDevelopPick1;
      } else if (action == kActSell) {
        d.pending_sell_count = 0;
        d.phase = kPhaseSellPickMill;
      } else if (is_loan_action(action)) {
        d.money[at(p)] += loan_action_amount(action);
        const int target = loan_target_income_space(d.income_space[at(p)], loan_action_levels(action));
        d.income_space[at(p)] = static_cast<std::int8_t>(target);
        enter_fuel_discard_or_finish(d, rng);
      } else if (action == kActPass) {
        enter_fuel_discard_or_finish(d, rng);
      } else {
        throw std::invalid_argument("brasslancashire: invalid macro action " + std::to_string(action));
      }
      advance_forced_phases(d, rng);
      return;
    }
    case kPhaseBuildPickCard: {
      const int ct = action - kActCardBase;
      if (ct < 0 || ct >= kNumCardTypes) throw std::invalid_argument("brasslancashire: invalid build card");
      d.pending_card1 = static_cast<std::int8_t>(ct);
      discard_card_type(d, p, ct);
      d.phase = kPhaseBuildPickSlot;
      advance_forced_phases(d, rng);
      return;
    }
    case kPhaseDoubleBuildPickCard1: {
      const int ct = action - kActCardBase;
      if (ct < 0 || ct >= kNumCardTypes) throw std::invalid_argument("brasslancashire: invalid double card1");
      d.pending_card1 = static_cast<std::int8_t>(ct);
      discard_card_type(d, p, ct);
      d.phase = kPhaseDoubleBuildPickCard2;
      advance_forced_phases(d, rng);
      return;
    }
    case kPhaseDoubleBuildPickCard2: {
      const int ct = action - kActCardBase;
      if (ct < 0 || ct >= kNumCardTypes) throw std::invalid_argument("brasslancashire: invalid double card2");
      d.pending_card2 = static_cast<std::int8_t>(ct);
      discard_card_type(d, p, ct);
      d.phase = kPhaseBuildPickSlot;
      advance_forced_phases(d, rng);
      return;
    }
    case kPhaseBuildPickSlot: {
      const int s = action - kActSlotBase;
      if (s < 0 || s >= kNumBoardSlots) throw std::invalid_argument("brasslancashire: invalid build slot");
      d.pending_slot = static_cast<std::int8_t>(s);
      d.phase = kPhaseBuildPickIndustry;
      advance_forced_phases(d, rng);
      return;
    }
    case kPhaseBuildPickIndustry: {
      const int ind = action - kActIndBase;
      if (ind < 0 || ind >= kNumIndustries) throw std::invalid_argument("brasslancashire: invalid build ind");
      d.pending_ind = static_cast<std::int8_t>(ind);
      const TileSpec& sp = tile_spec(ind, d.lowest_level(p, ind));
      d.pending_iron_left = sp.iron_req;
      if (sp.coal_req > 0) {
        begin_coal_sourcing(d, 1u << kBoardSlots[at(d.pending_slot)].city, -1, sp.coal_req, kResumeBuild, rng);
      } else if (sp.iron_req > 0) {
        begin_iron_sourcing(d, sp.iron_req, kResumeBuild, rng);
      } else {
        finalize_build(d, rng);
      }
      advance_forced_phases(d, rng);
      return;
    }
    case kPhaseDiscardFuelCard: {
      const int ct = action - kActCardBase;
      if (ct < 0 || ct >= kNumCardTypes) throw std::invalid_argument("brasslancashire: invalid fuel card");
      discard_card_type(d, p, ct);
      finish_macro_action(d, rng);
      advance_forced_phases(d, rng);
      return;
    }
    case kPhaseNetworkPickLink1: {
      const int l = action - kActLinkBase;
      if (l < 0 || l >= kNumLinks) throw std::invalid_argument("brasslancashire: invalid link1");
      d.pending_link1 = static_cast<std::int8_t>(l);
      d.link_owner[at(l)] = static_cast<std::int8_t>(p);
      d.links_left[at(p)] -= 1;
      if (d.era == kEraCanal) {
        spend_money(d, p, kCanalLinkCost);
        enter_fuel_discard_or_finish(d, rng);
      } else {
        spend_money(d, p, kRailLinkCost);
        begin_coal_sourcing(d, link_ends_mask(l), l, 1, kResumeNetworkLink1, rng);
      }
      advance_forced_phases(d, rng);
      return;
    }
    case kPhaseNetworkPickLink2: {
      if (action == kActFinishSubAction) {
        enter_fuel_discard_or_finish(d, rng);
        advance_forced_phases(d, rng);
        return;
      }
      const int l = action - kActLinkBase;
      if (l < 0 || l >= kNumLinks) throw std::invalid_argument("brasslancashire: invalid link2");
      d.pending_link2 = static_cast<std::int8_t>(l);
      d.link_owner[at(l)] = static_cast<std::int8_t>(p);
      d.links_left[at(p)] -= 1;
      spend_money(d, p, kRailSecondLinkExtraCost);
      begin_coal_sourcing(d, link_ends_mask(l), l, 1, kResumeNetworkLink2, rng);
      advance_forced_phases(d, rng);
      return;
    }
    case kPhaseDevelopPick1: {
      const int ind = action - kActIndBase;
      if (ind < 0 || ind >= kNumIndustries) throw std::invalid_argument("brasslancashire: invalid dev1");
      d.pending_ind = static_cast<std::int8_t>(ind);
      begin_iron_sourcing(d, 1, kResumeDevelop1, rng);
      advance_forced_phases(d, rng);
      return;
    }
    case kPhaseDevelopPick2: {
      if (action == kActFinishSubAction) {
        enter_fuel_discard_or_finish(d, rng);
        advance_forced_phases(d, rng);
        return;
      }
      const int ind = action - kActIndBase;
      if (ind < 0 || ind >= kNumIndustries) throw std::invalid_argument("brasslancashire: invalid dev2");
      d.pending_ind = static_cast<std::int8_t>(ind);
      begin_iron_sourcing(d, 1, kResumeDevelop2, rng);
      advance_forced_phases(d, rng);
      return;
    }
    case kPhaseSellPickMill: {
      if (action == kActFinishSubAction) {
        enter_fuel_discard_or_finish(d, rng);
        advance_forced_phases(d, rng);
        return;
      }
      const int s = action - kActSlotBase;
      if (s < 0 || s >= kNumBoardSlots) throw std::invalid_argument("brasslancashire: invalid sell mill");
      d.pending_slot = static_cast<std::int8_t>(s);
      d.phase = kPhaseSellPickTarget;
      advance_forced_phases(d, rng);
      return;
    }
    case kPhaseSellPickTarget: {
      if (action == kActSellToDistantMarket) {
        apply_sell_to_dcm(d, rng);
      } else {
        const int port = action - kActSlotBase;
        if (port < 0 || port >= kNumBoardSlots) throw std::invalid_argument("brasslancashire: invalid sell port");
        apply_sell_to_port(d, port, rng);
      }
      advance_forced_phases(d, rng);
      return;
    }
    case kPhasePickCoalSource: {
      const int s = action - kActSlotBase;
      if (s < 0 || s >= kNumBoardSlots) throw std::invalid_argument("brasslancashire: invalid coal slot");
      consume_one_coal(d, s);
      if (d.pending_coal_left > 0) {
        int extra = -1;
        const std::uint32_t origins = current_coal_origins(d, &extra);
        begin_coal_sourcing(d, origins, extra, d.pending_coal_left, static_cast<ResumeKind>(d.resume_kind), rng);
      } else {
        resume_after_resource(d, rng);
      }
      advance_forced_phases(d, rng);
      return;
    }
    case kPhasePickIronSource: {
      const int s = action - kActSlotBase;
      if (s < 0 || s >= kNumBoardSlots) throw std::invalid_argument("brasslancashire: invalid iron slot");
      consume_one_iron(d, s);
      if (d.pending_iron_left > 0) {
        begin_iron_sourcing(d, d.pending_iron_left, static_cast<ResumeKind>(d.resume_kind), rng);
      } else {
        resume_after_resource(d, rng);
      }
      advance_forced_phases(d, rng);
      return;
    }
    case kPhaseShortfallSell: {
      const int s = action - kActSlotBase;
      if (s < 0 || s >= kNumBoardSlots) throw std::invalid_argument("brasslancashire: invalid shortfall slot");
      apply_shortfall_sell_slot(d, s, rng);
      advance_forced_phases(d, rng);
      return;
    }
    default:
      throw std::logic_error("brasslancashire: unknown phase " + std::to_string(d.phase));
  }
}

}  // namespace

template <int NPlayers>
void BrassLancashireRules<NPlayers>::apply_action(IGameState& state, ActionId action) const {
  auto& st = checked_cast<BrassLancashireState<NPlayers>>(state);
  apply_action_impl(st.data, action, nullptr);
}

template <int NPlayers>
void BrassLancashireRules<NPlayers>::do_action_fast_impl(IGameState& state,
                                                          ActionId action,
                                                          std::mt19937_64& rng) const {
  auto& st = checked_cast<BrassLancashireState<NPlayers>>(state);
  apply_action_impl(st.data, action, &rng);
}

template <int NPlayers>
UndoToken BrassLancashireRules<NPlayers>::do_action_deterministic_impl(IGameState& state,
                                                                       ActionId action) const {
  auto& st = checked_cast<BrassLancashireState<NPlayers>>(state);
  st.undo_stack_.push_back(st.data);
  UndoToken tok;
  tok.undo_depth = static_cast<std::uint32_t>(st.undo_stack_.size());
  apply_action_impl(st.data, action, nullptr);
  return tok;
}

template <int NPlayers>
void BrassLancashireRules<NPlayers>::undo_action_impl(IGameState& state,
                                                      const UndoToken& /*token*/) const {
  auto& st = checked_cast<BrassLancashireState<NPlayers>>(state);
  if (st.undo_stack_.empty()) return;
  st.data = st.undo_stack_.back();
  st.undo_stack_.pop_back();
}

template class BrassLancashireRules<2>;
template class BrassLancashireRules<3>;
template class BrassLancashireRules<4>;

}  // namespace board_ai::brasslancashire
