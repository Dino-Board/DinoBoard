#include "brass_rule_heuristic.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <random>
#include <vector>

#include "../brass_rules.h"

namespace board_ai::brass {

namespace {

inline std::size_t at(int i) { return static_cast<std::size_t>(i); }

// 2-player Brass: Birmingham tuned evaluation weights (public board + player mat + cash/income).
// Strictly zero access to any player's hidden hand cards.
float player_value(const BrassData& d, int seat, std::uint32_t merch_reach,
                   std::uint8_t accepted_mask, bool any_merch_beer) {
  const int rounds_this_era = std::max(0, kRoundsPerEra - static_cast<int>(d.round));
  const int rounds_left = rounds_this_era + (d.era == kEraCanal ? kRoundsPerEra : 0);
  // income_curve = 2.0 normalized so full game (2 * kRoundsPerEra) is unchanged.
  const float full_rounds = static_cast<float>(2 * kRoundsPerEra);
  const float income_horizon =
      (rounds_left > 0) ? (static_cast<float>(rounds_left * rounds_left) / full_rounds) : 0.0f;
  const float spendable = std::min(1.0f, static_cast<float>(rounds_left) / 8.0f);
  constexpr float kFlipHorizon = 1.5f;
  constexpr float kCanalDouble = 0.75f;
  constexpr float kUnflipped = 0.375f;
  constexpr float kSellReady = 0.478f;
  constexpr float kIncomeW = 0.04219f;
  constexpr float kDebtW = 0.09495f;

  float value = static_cast<float>(d.vp[at(seat)]);
  const int inc = income_level(d.income_space[at(seat)]);

  int own_beer = 0;
  int waiting = 0;
  std::uint32_t own_towns = 0;
  int merch_connected_towns = 0;

  for (int s = 0; s < kNumBoardSlots; ++s) {
    if (d.slot_owner[at(s)] != seat) continue;
    const int ind = d.slot_industry[at(s)];
    const int town = kBoardSlots[at(s)].town;
    if (!(own_towns & (1u << town))) {
      own_towns |= (1u << town);
      if (merch_reach & (1u << town)) ++merch_connected_towns;
    }
    if (ind == kIndBrewery && d.slot_resources[at(s)] > 0) own_beer += d.slot_resources[at(s)];
    if (!d.slot_flipped[at(s)] && is_sellable_industry(ind)) ++waiting;
  }

  const bool beer_avail = any_merch_beer || (own_beer > 0);

  for (int s = 0; s < kNumBoardSlots; ++s) {
    if (d.slot_owner[at(s)] != seat) continue;
    const int ind = d.slot_industry[at(s)];
    const int lv = d.slot_level[at(s)];
    const auto& sp = tile_spec(ind, lv);
    if (d.slot_flipped[at(s)]) {
      const bool scores_twice = (d.era == kEraCanal && lv >= 2);
      value += static_cast<float>(sp.vp) * (scores_twice ? 2.0f : 1.0f);
      continue;
    }

    const int inc_gain =
        income_level(std::min(kMaxIncomeSpace, static_cast<int>(d.income_space[at(seat)]) + sp.income_spaces)) - inc;
    float vp_val = static_cast<float>(sp.vp);
    if (d.era == kEraCanal && lv >= 2) {
      vp_val *= 1.0f + kCanalDouble * std::min(1.0f, static_cast<float>(rounds_this_era) / kFlipHorizon);
    }
    float promise = vp_val + static_cast<float>(inc_gain) * income_horizon * kIncomeW;
    const int horizon = (d.era == kEraCanal && lv >= 2) ? (rounds_this_era + kRoundsPerEra) : rounds_this_era;
    promise *= std::min(1.0f, static_cast<float>(horizon) / kFlipHorizon);

    if (is_sellable_industry(ind)) {
      const int town = kBoardSlots[at(s)].town;
      const bool ready = ((merch_reach & (1u << town)) != 0) && ((accepted_mask & ind_bit(ind)) != 0) && beer_avail;
      value += promise * (ready ? kSellReady : kUnflipped);
    } else {
      value += promise * kUnflipped;
    }
  }

  // Links: flipped icons + expected unflipped icons.
  const float flip_odds = (d.era == kEraCanal ? 0.35f : 0.90f);
  for (int l = 0; l < kNumLinks; ++l) {
    if (d.link_owner[at(l)] != seat) continue;
    const auto& lk = kLinks[at(l)];
    for (int i = 0; i < lk.num_ends; ++i) {
      const int end = lk.ends[at(i)];
      const int flipped_ic = link_icons_at(d, end, false);
      const int all_ic = link_icons_at(d, end, true);
      value += static_cast<float>(flipped_ic) + static_cast<float>(all_ic - flipped_ic) * flip_odds;
    }
  }

  // Merchant access & own beer capacity (capped by waiting sellables).
  value += static_cast<float>(merch_connected_towns) * 0.90f;
  value += static_cast<float>(std::min(own_beer, waiting)) * 1.50f;
  if (d.era == kEraRail && own_beer > waiting && d.links_left[at(seat)] >= 2) value += 3.0f;

  // Cash (low instrumental value) + liquidity curve + income + debt + links held.
  value += static_cast<float>(d.money[at(seat)]) * 0.045f * spendable;
  const float eff_cash = static_cast<float>(std::max(0, d.money[at(seat)]));
  value += 8.0f * spendable * (1.0f - std::exp(-eff_cash / 8.438f));

  value += static_cast<float>(inc) * income_horizon * kIncomeW;
  if (inc < 0) value += static_cast<float>(inc) * static_cast<float>(rounds_left) * kDebtW;
  value += static_cast<float>(d.links_left[at(seat)]) * 0.30f;

  // Public wild cards in hand.
  value += static_cast<float>(d.wild_loc_in_hand[at(seat)] + d.wild_ind_in_hand[at(seat)]) * 0.50f;

  // Mat potential & canal-only blocking penalty.
  const float canal_room = (d.era == kEraCanal)
                               ? (kCanalDouble * std::min(1.0f, static_cast<float>(rounds_this_era) / kFlipHorizon))
                               : 0.0f;
  for (int ind = 0; ind < kNumIndustries; ++ind) {
    const int lv = d.lowest_level(seat, ind);
    if (lv <= 0) continue;
    const auto& sp = tile_spec(ind, lv);
    float vp = static_cast<float>(sp.vp);
    if (lv >= 2) vp *= (1.0f + canal_room);
    value += vp * 0.125f * spendable;
    if (d.era == kEraRail && !sp.rail_era) {
      value -= 3.0f;
    } else if (d.era == kEraCanal && !sp.rail_era) {
      const float urg = 1.0f - static_cast<float>(rounds_this_era) / static_cast<float>(kRoundsPerEra);
      value -= 3.0f * urg;
    }
  }

  return value;
}

// Expendability score for discarding a fuel card (higher = better to discard).
float fuel_discard_score(const BrassData& d, int p, int kind) {
  const auto& spec = kCardKindSpecs[at(kind)];
  if (spec.is_wild) return -100.0f;
  const int cnt = d.count_card_kind_in_hand(p, kind);
  float score = static_cast<float>(cnt - 1) * 15.0f;
  if (spec.is_location) {
    const int town = spec.town;
    const int start = kTownSlotStart[at(town)];
    const int scnt = kTownSlotCount[at(town)];
    int empty = 0, my_here = 0;
    for (int i = 0; i < scnt; ++i) {
      if (d.slot_owner[at(start + i)] < 0) ++empty;
      else if (d.slot_owner[at(start + i)] == p) ++my_here;
    }
    if (empty == 0) score += 20.0f;
    if (d.era == kEraCanal && my_here > 0) score += 12.0f;
    if (town == kLocBirmingham || town == kLocCoalbrookdale || town == kLocCoventry) score -= 4.0f;
  } else {
    const int lv = d.lowest_level(p, spec.industry);
    if (lv <= 0 || !tile_buildable_in(tile_spec(spec.industry, lv), d.era)) score += 18.0f;
    if (spec.industry == kIndBrewery) score -= 5.0f;
  }
  return score;
}

// Complete a single macro action to evaluate its exact resulting board state.
float eval_macro_branch(const BrassState& st, const BrassRules& rules, int me, int start_era,
                        int start_round, int start_acts_left, int depth) {
  const auto& d = st.data;
  if (d.terminal || depth >= 14 ||
      (d.phase == kPhaseChooseAction &&
       (d.current_player != me || d.era != start_era || d.round != start_round ||
        d.actions_left != start_acts_left))) {
    return evaluate_brass_position(d, me);
  }

  std::vector<ActionId> leg;
  rules.legal_actions_into(st, &leg);
  if (leg.empty()) return evaluate_brass_position(d, me);

  // Fast deterministic choice for fuel discard / scout cards / resource tie-breaks.
  if (d.phase == kPhaseDiscardFuelCard || d.phase == kPhaseScoutPickCard) {
    ActionId best_a = leg[0];
    float best_sc = -1e9f;
    for (ActionId a : leg) {
      const float sc = fuel_discard_score(d, d.current_player, a - kActCardBase);
      if (sc > best_sc) { best_sc = sc; best_a = a; }
    }
    BrassState nxt = st;
    rules.apply_action(nxt, best_a);
    return eval_macro_branch(nxt, rules, me, start_era, start_round, start_acts_left, depth + 1);
  }

  // Resource source tie-breaks: prefer own resource / merchant beer to flip own tile.
  if (d.phase == kPhasePickCoalSource || d.phase == kPhasePickIronSource || d.phase == kPhasePickBeerSource) {
    ActionId best_a = leg[0];
    float best_sc = -1e9f;
    for (ActionId a : leg) {
      float sc = 0.0f;
      if (a == kActUseMerchantBeer) {
        sc = 5.0f;
      } else if (a >= kActSlotBase && a < kActSlotBase + kNumBoardSlots) {
        const int s = a - kActSlotBase;
        sc = (d.slot_owner[at(s)] == me) ? 10.0f : -5.0f;
        if (d.slot_resources[at(s)] == 1) sc += (d.slot_owner[at(s)] == me) ? 3.0f : -3.0f;
      }
      if (sc > best_sc) { best_sc = sc; best_a = a; }
    }
    BrassState nxt = st;
    rules.apply_action(nxt, best_a);
    return eval_macro_branch(nxt, rules, me, start_era, start_round, start_acts_left, depth + 1);
  }

  // When picking Build card during lookahead, keep distinct best candidates (cap 6).
  if (d.phase == kPhaseBuildPickSlot || d.phase == kPhaseNetworkPickLink1 || d.phase == kPhaseNetworkPickLink2) {
    std::vector<std::pair<float, ActionId>> cands;
    cands.reserve(leg.size());
    for (ActionId a : leg) {
      float hint = 0.0f;
      if (a == kActDone) {
        hint = 1000.0f;
      } else if (a >= kActLinkBase && a < kActLinkBase + kNumLinks) {
        const auto& lk = kLinks[at(a - kActLinkBase)];
        for (int i = 0; i < lk.num_ends; ++i) {
          hint += static_cast<float>(link_icons_at(d, lk.ends[at(i)], false)) * 2.0f +
                  static_cast<float>(link_icons_at(d, lk.ends[at(i)], true));
        }
      } else if (a >= kActSlotBase && a < kActSlotBase + kNumBoardSlots) {
        const auto& bs = kBoardSlots[at(a - kActSlotBase)];
        hint = bs.is_single ? 2.0f : 1.0f;
        if (bs.town == kLocBirmingham || bs.town == kLocCoalbrookdale || bs.town == kLocCoventry) hint += 2.0f;
      }
      cands.emplace_back(hint, a);
    }
    const std::size_t cap = (d.phase == kPhaseNetworkPickLink2) ? 10 : 18;
    if (cands.size() > cap) {
      std::partial_sort(cands.begin(), cands.begin() + static_cast<std::ptrdiff_t>(cap), cands.end(),
                        [](const auto& x, const auto& y) { return x.first > y.first; });
      cands.resize(cap);
    }
    float best = -std::numeric_limits<float>::infinity();
    for (const auto& [_, a] : cands) {
      BrassState nxt = st;
      rules.apply_action(nxt, a);
      const float v = eval_macro_branch(nxt, rules, me, start_era, start_round, start_acts_left, depth + 1);
      if (v > best) best = v;
    }
    return best;
  }

  float best = -std::numeric_limits<float>::infinity();
  for (ActionId a : leg) {
    BrassState nxt = st;
    rules.apply_action(nxt, a);
    const float v = eval_macro_branch(nxt, rules, me, start_era, start_round, start_acts_left, depth + 1);
    if (v > best) best = v;
  }
  return best;
}

}  // namespace

float evaluate_brass_position(const BrassData& d, int seat) {
  if (d.terminal) {
    if (d.winner == seat) return 1000.0f + static_cast<float>(d.vp[at(seat)] - d.vp[at(1 - seat)]);
    if (d.winner == 1 - seat) return -1000.0f + static_cast<float>(d.vp[at(seat)] - d.vp[at(1 - seat)]);
    return 0.0f;
  }
  std::uint32_t active_merch_locs = 0;
  std::uint8_t accepted_mask = 0;
  bool any_merch_beer = false;
  for (int ms = 0; ms < kNumMerchantSlots; ++ms) {
    const int mk = d.merchant_kind[at(ms)];
    if (mk == kMerchBlank) continue;
    active_merch_locs |= (1u << kMerchantSlotSpecs[at(ms)].merchant_loc);
    if (mk == kMerchAny) accepted_mask |= kMCot | kMMan | kMPot;
    else if (mk == kMerchCotton) accepted_mask |= kMCot;
    else if (mk == kMerchManufacturer) accepted_mask |= kMMan;
    else if (mk == kMerchPottery) accepted_mask |= kMPot;
    if (d.merchant_beer[at(ms)] > 0) any_merch_beer = true;
  }
  const std::uint32_t merch_reach = active_merch_locs ? connected_mask(d, active_merch_locs) : 0;
  const float my_v = player_value(d, seat, merch_reach, accepted_mask, any_merch_beer);
  const float opp_v = player_value(d, 1 - seat, merch_reach, accepted_mask, any_merch_beer);
  return my_v - 0.225f * opp_v;
}

HeuristicResult BrassRuleHeuristic::pick(IGameState& masked_state,
                                         const IBeliefTracker* /*tracker*/,
                                         const IGameRules& rules,
                                         std::uint64_t rng_seed) const {
  const auto& st = checked_cast<BrassState>(masked_state);
  const auto& br = dynamic_cast<const BrassRules&>(rules);
  std::vector<ActionId> leg;
  br.legal_actions_into(st, &leg);
  HeuristicResult res;
  if (leg.empty()) return res;
  res.actions = leg;
  res.scores.assign(leg.size(), 0.0);
  if (leg.size() == 1) {
    res.scores[0] = 1.0;
    return res;
  }

  const int me = st.data.current_player;
  const int start_era = st.data.era;
  const int start_round = st.data.round;
  const int start_acts_left = st.data.actions_left;

  std::mt19937_64 rng(rng_seed ^ 0x9e3779b97f4a7c15ULL);
  std::uniform_real_distribution<double> tiny(0.0, 1e-4);

  if (st.data.phase == kPhaseShortfallSell) {
    for (std::size_t i = 0; i < leg.size(); ++i) {
      BrassState next = st;
      br.apply_action(next, leg[i]);
      res.scores[i] = static_cast<double>(evaluate_brass_position(next.data, me)) + tiny(rng);
    }
    return res;
  }

  if (st.data.phase == kPhaseDiscardFuelCard || st.data.phase == kPhaseScoutPickCard) {
    for (std::size_t i = 0; i < leg.size(); ++i) {
      res.scores[i] = static_cast<double>(fuel_discard_score(st.data, me, leg[i] - kActCardBase)) + tiny(rng);
    }
    return res;
  }

  for (std::size_t i = 0; i < leg.size(); ++i) {
    BrassState next = st;
    br.apply_action(next, leg[i]);
    float val = eval_macro_branch(next, br, me, start_era, start_round, start_acts_left, 0);
    // Apply tuned BrassBot action priors at root choice.
    if (st.data.phase == kPhaseChooseAction) {
      if (leg[i] == kActPass) val -= 0.5f;
      else if (leg[i] == kActLoan) val += 1.5f;
    }
    res.scores[i] = static_cast<double>(val) + tiny(rng);
  }
  return res;
}

}  // namespace board_ai::brass
