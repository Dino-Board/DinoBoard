#include "brasslancashire_encoder.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "brasslancashire_belief.h"
#include "brasslancashire_rules.h"
#include "brasslancashire_state.h"

namespace board_ai::brasslancashire {

namespace {

inline std::size_t at(int i) { return static_cast<std::size_t>(i); }

inline float clampf(float v, float lo, float hi) { return std::max(lo, std::min(hi, v)); }

template <int NPlayers>
struct EraActionBudget {
  std::array<int, NPlayers> rem_actions{};
  std::array<int, NPlayers> rem_cards{};
};

template <int NPlayers>
EraActionBudget<NPlayers> compute_era_action_budget(const BrassLancashireData<NPlayers>& d) {
  using Cfg = BrassLancashireConfig<NPlayers>;
  EraActionBudget<NPlayers> out{};
  if (d.game_over) return out;

  std::array<int, NPlayers> sim_hand{};
  for (int p = 0; p < NPlayers; ++p) {
    sim_hand[at(p)] = std::max(0, static_cast<int>(d.hand_size[at(p)]));
  }
  int deck_rem = std::max(0, static_cast<int>(d.deck_size));

  auto in_progress_cards_needed = [&]() -> int {
    switch (d.phase) {
      case kPhaseBuildPickCard: return 1;
      case kPhaseDoubleBuildPickCard1: return 2;
      case kPhaseDoubleBuildPickCard2: return 1;
      case kPhaseBuildPickSlot:
      case kPhaseBuildPickIndustry: return 0;
      case kPhasePickCoalSource:
      case kPhasePickIronSource:
        return (d.resume_kind == kResumeBuild) ? 0 : 1;
      default:
        return (d.phase == kPhaseChooseAction) ? 0 : 1;
    }
  };

  if (d.phase != kPhaseShortfallSell) {
    for (int idx = static_cast<int>(d.turn_idx); idx < NPlayers; ++idx) {
      const int p = d.turn_order[at(idx)];
      int acts = 0, cards = 0;
      if (idx == d.turn_idx) {
        if (d.phase == kPhaseChooseAction) {
          acts = std::min<int>(d.actions_left, sim_hand[at(p)]);
          cards = acts;
        } else if (d.actions_left > 0) {
          const int in_prog_acts = (d.pending_action == kActDoubleBuild) ? 2 : 1;
          const int need_cards = in_progress_cards_needed();
          const int rem_acts_after = std::max(0, static_cast<int>(d.actions_left) - in_prog_acts);
          const int rem_hand_after = std::max(0, sim_hand[at(p)] - need_cards);
          const int extra_acts = std::min(rem_acts_after, rem_hand_after);
          acts = in_prog_acts + extra_acts;
          cards = std::min(sim_hand[at(p)], need_cards + extra_acts);
        }
      } else {
        const int limit = (d.era == kEraCanal && d.round == 1) ? 1 : 2;
        acts = std::min(limit, sim_hand[at(p)]);
        cards = acts;
      }
      out.rem_actions[at(p)] += acts;
      out.rem_cards[at(p)] += cards;
      sim_hand[at(p)] = std::max(0, sim_hand[at(p)] - cards);
      const int draw = std::min(kHandSize - sim_hand[at(p)], deck_rem);
      sim_hand[at(p)] += draw;
      deck_rem -= draw;
    }
  }

  auto next_order = d.turn_order;
  std::stable_sort(next_order.begin(), next_order.end(), [&](std::int8_t a, std::int8_t b) {
    return d.round_spent[at(a)] < d.round_spent[at(b)];
  });

  for (int r = static_cast<int>(d.round) + 1; r <= Cfg::kRoundsPerEra; ++r) {
    bool any_hand = false;
    for (int p = 0; p < NPlayers; ++p) {
      if (sim_hand[at(p)] > 0) {
        any_hand = true;
        break;
      }
    }
    if (!any_hand && deck_rem == 0) break;
    for (int idx = 0; idx < NPlayers; ++idx) {
      const int p = next_order[at(idx)];
      const int acts = std::min(2, sim_hand[at(p)]);
      out.rem_actions[at(p)] += acts;
      out.rem_cards[at(p)] += acts;
      sim_hand[at(p)] -= acts;
      const int draw = std::min(kHandSize - sim_hand[at(p)], deck_rem);
      sim_hand[at(p)] += draw;
      deck_rem -= draw;
    }
  }
  return out;
}

struct VirtualBoard {
  std::array<std::int8_t, kNumBoardSlots> slot_owner{};
  std::array<std::int8_t, kNumBoardSlots> slot_ind{};
  std::array<std::int8_t, kNumBoardSlots> slot_lv{};
  std::array<std::int8_t, kNumBoardSlots> slot_flipped{};
  std::array<std::int8_t, kNumBoardSlots> slot_cubes{};
  std::array<std::int8_t, kNumLinks> link_owner{};
  int coal_market = 0;
  int iron_market = 0;
  bool virtual_link_enabled = false;

  template <int NPlayers>
  void init(const BrassLancashireData<NPlayers>& d) {
    slot_owner = d.slot_owner;
    slot_ind = d.slot_industry;
    slot_lv = d.slot_level;
    slot_flipped = d.slot_flipped;
    slot_cubes = d.slot_cubes;
    link_owner = d.link_owner;
    coal_market = d.coal_market;
    iron_market = d.iron_market;
    virtual_link_enabled = d.virtual_link_enabled;
  }

  std::array<std::int8_t, kNumLocations> distances(std::uint32_t origins, int extra_link = -1) const {
    std::array<std::int8_t, kNumLocations> dist{};
    dist.fill(-1);
    std::array<int, kNumLocations> q{};
    int head = 0, tail = 0;
    for (int loc = 0; loc < kNumLocations; ++loc) {
      if ((origins & (1u << loc)) != 0) {
        dist[at(loc)] = 0;
        q[at(tail++)] = loc;
      }
    }
    while (head < tail) {
      const int u = q[at(head++)];
      const std::int8_t nd = static_cast<std::int8_t>(dist[at(u)] + 1);
      for (int i = 0; i < kNumLinks; ++i) {
        if (link_owner[at(i)] < 0 && i != extra_link) continue;
        const auto& lk = kLinks[at(i)];
        const int v = (lk.a == u) ? lk.b : ((lk.b == u) ? lk.a : -1);
        if (v >= 0 && dist[at(v)] < 0) {
          dist[at(v)] = nd;
          q[at(tail++)] = v;
        }
      }
      if (virtual_link_enabled) {
        const int v = (u == kLocLiverpool) ? kLocBirkenhead : ((u == kLocBirkenhead) ? kLocLiverpool : -1);
        if (v >= 0 && dist[at(v)] < 0) {
          dist[at(v)] = nd;
          q[at(tail++)] = v;
        }
      }
    }
    return dist;
  }

  std::uint32_t connected(std::uint32_t origins, int extra_link = -1) const {
    const auto dist = distances(origins, extra_link);
    std::uint32_t m = 0;
    for (int loc = 0; loc < kNumLocations; ++loc) {
      if (dist[at(loc)] >= 0) m |= (1u << loc);
    }
    return m;
  }

  bool is_trade_loc(int loc) const {
    if (loc < 0 || loc >= kNumLocations) return false;
    if ((kExternalTradeLocsMask & (1u << loc)) != 0) return true;
    if (!is_city_loc(loc)) return false;
    const auto& ls = kLocations[at(loc)];
    for (int s = ls.slot_start; s < ls.slot_start + ls.slot_count; ++s) {
      if (slot_ind[at(s)] == kIndPort) return true;
    }
    return false;
  }

  bool is_trade_conn(std::uint32_t origins, int extra_link = -1) const {
    const std::uint32_t m = connected(origins, extra_link);
    for (int loc = 0; loc < kNumLocations; ++loc) {
      if ((m & (1u << loc)) != 0 && is_trade_loc(loc)) return true;
    }
    return false;
  }

  int cubes_all(int ind) const {
    int tot = (ind == kIndCoalMine) ? coal_market : iron_market;
    for (int s = 0; s < kNumBoardSlots; ++s) {
      if (slot_ind[at(s)] == ind) tot += slot_cubes[at(s)];
    }
    return tot;
  }

  int min_coal(std::uint32_t origins, int need, int extra_link = -1) const {
    if (need <= 0) return 0;
    const auto dist = distances(origins, extra_link);
    int board = 0;
    for (int s = 0; s < kNumBoardSlots; ++s) {
      if (slot_ind[at(s)] == kIndCoalMine && slot_flipped[at(s)] == 0 && slot_cubes[at(s)] > 0) {
        if (dist[at(kBoardSlots[at(s)].city)] >= 0) board += slot_cubes[at(s)];
      }
    }
    if (board >= need) return 0;
    bool trade = false;
    for (int loc = 0; loc < kNumLocations; ++loc) {
      if (dist[at(loc)] >= 0 && is_trade_loc(loc)) {
        trade = true;
        break;
      }
    }
    if (!trade) return -1;
    return market_buy_cost(coal_market, need - board, kCoalMarketCap, kCoalMarketPrices, kCoalEmptyPrice);
  }

  int min_iron(int need) const {
    if (need <= 0) return 0;
    int board = 0;
    for (int s = 0; s < kNumBoardSlots; ++s) {
      if (slot_ind[at(s)] == kIndIronWorks && slot_flipped[at(s)] == 0 && slot_cubes[at(s)] > 0) {
        board += slot_cubes[at(s)];
      }
    }
    if (board >= need) return 0;
    return market_buy_cost(iron_market, need - board, kIronMarketCap, kIronMarketPrices, kIronEmptyPrice);
  }

  void consume_coal(std::uint32_t origins, int need, int extra_link = -1) {
    for (int k = 0; k < need; ++k) {
      const auto dist = distances(origins, extra_link);
      int best_d = 127, best_s = -1;
      for (int s = 0; s < kNumBoardSlots; ++s) {
        if (slot_ind[at(s)] == kIndCoalMine && slot_flipped[at(s)] == 0 && slot_cubes[at(s)] > 0) {
          const int dv = dist[at(kBoardSlots[at(s)].city)];
          if (dv >= 0 && dv < best_d) {
            best_d = dv;
            best_s = s;
          }
        }
      }
      if (best_s >= 0) {
        if (--slot_cubes[at(best_s)] == 0) slot_flipped[at(best_s)] = 1;
      } else if (coal_market > 0) {
        --coal_market;
      }
    }
  }

  void consume_iron(int need) {
    for (int k = 0; k < need; ++k) {
      int best_s = -1;
      for (int s = 0; s < kNumBoardSlots; ++s) {
        if (slot_ind[at(s)] == kIndIronWorks && slot_flipped[at(s)] == 0 && slot_cubes[at(s)] > 0) {
          best_s = s;
          break;
        }
      }
      if (best_s >= 0) {
        if (--slot_cubes[at(best_s)] == 0) slot_flipped[at(best_s)] = 1;
      } else if (iron_market > 0) {
        --iron_market;
      }
    }
  }

  int canonical_empty(int city, int ind) const {
    const auto& ls = kLocations[at(city)];
    const std::uint8_t bit = ind_bit(ind);
    for (int pass = 0; pass < 2; ++pass) {
      for (int s = ls.slot_start; s < ls.slot_start + ls.slot_count; ++s) {
        if (slot_owner[at(s)] >= 0) continue;
        if ((kBoardSlots[at(s)].allowed_mask & bit) == 0) continue;
        if (pass == 0 && !kBoardSlots[at(s)].is_single) continue;
        return s;
      }
    }
    return -1;
  }
};

template <int NPlayers>
struct RealizabilityPlan {
  EraActionBudget<NPlayers> budget{};
  std::array<bool, kNumBoardSlots> mill_sellable{};
  std::array<bool, kNumBoardSlots> port_paired{};
  std::array<bool, kNumBoardSlots> unflipped_realizable{};
  std::array<float, kNumBoardSlots> unflipped_vp{};
  std::array<float, kNumBoardSlots> unflipped_inc{};
  std::array<int, NPlayers> sellable_mills_cnt{};
  std::array<int, NPlayers> sell_action_cost{};
  std::array<int, NPlayers> sell_card_cost{};
  std::array<float, NPlayers> realizable_unflipped_ind_vp{};
  std::array<float, NPlayers> realizable_canal_surv_unflipped_vp{};
  std::array<std::array<float, kNumIndustries>, NPlayers> ind_unflipped_vp{};
  std::array<float, kNumLocations> loc_unflipped_vp{};
  std::array<std::array<bool, 2>, kNumBoardSlots> slot_build{};
  std::array<std::array<float, 2>, kNumBoardSlots> slot_build_vp{};
  std::array<bool, kNumLinks> link_selected{};
  std::array<bool, kNumLinks> link1_selected{};
  std::array<bool, kNumLinks> link2_selected{};
  std::array<int, kNumCardTypes> card_copies{};
  std::array<float, kNumCardTypes> card_builds{};
  std::array<float, kNumCardTypes> card_double_share{};
  std::array<float, kNumCardTypes> card_vp{};
  std::array<float, kNumCardTypes> card_net_gain{};
  std::array<int, kNumLocations> loc_build_cnt{};
  std::array<float, kNumLocations> loc_build_vp{};
  std::array<int, kNumLocations> loc_link_cnt{};
  std::array<float, kNumLocations> loc_link_vp{};
  std::array<int, kNumIndustries> ind_build_cnt{};
  std::array<float, kNumIndustries> ind_build_vp{};
  std::array<float, NPlayers> realizable_future_vp{};
  std::array<float, NPlayers> realizable_link_vp{};
  int total_realizable_sellable_mills = 0;
};

template <int NPlayers>
void run_cotton_mill_matching(const BrassLancashireData<NPlayers>& d,
                              const VirtualBoard& vb,
                              float dcm_avg_step,
                              float dcm_crash_prob,
                              RealizabilityPlan<NPlayers>* plan) {
  std::uint64_t v_open_ports = 0;
  for (int s = 0; s < kNumBoardSlots; ++s) {
    if (d.slot_owner[at(s)] >= 0 && d.slot_industry[at(s)] == kIndPort && d.slot_flipped[at(s)] == 0) {
      v_open_ports |= (1ULL << s);
    }
  }
  float v_dcm_pos = static_cast<float>(d.distant_market_pos);
  int v_dcm_tiles_left = static_cast<int>(d.distant_deck_size);
  const float dcm_step = (dcm_avg_step > 0.0f) ? dcm_avg_step : 2.5f;
  const bool dcm_initial_crash = (dcm_crash_prob >= 1.0f);

  const int start_idx = std::max(0, std::min(NPlayers - 1, static_cast<int>(d.turn_idx)));
  for (int off = 0; off < NPlayers; ++off) {
    const int p = d.turn_order[at((start_idx + off) % NPlayers)];
    const bool in_sell =
        (d.current_player == p &&
         (d.phase == kPhaseSellPickMill || d.phase == kPhaseSellPickTarget));
    const bool can_sell_p =
        in_sell || (plan->budget.rem_actions[at(p)] >= 1 && plan->budget.rem_cards[at(p)] >= 1);
    if (!can_sell_p) continue;

    struct MillCand {
      int slot;
      float score;
    };
    std::array<MillCand, kNumBoardSlots> mills{};
    int n_mills = 0;
    for (int s = 0; s < kNumBoardSlots; ++s) {
      if (d.slot_owner[at(s)] != p || d.slot_industry[at(s)] != kIndCottonMill ||
          d.slot_flipped[at(s)] != 0) {
        continue;
      }
      const int lv = d.slot_level[at(s)];
      const auto& sp = tile_spec(kIndCottonMill, lv);
      float sc = static_cast<float>(sp.vp) * ((d.era == kEraCanal && lv >= 2) ? 2.0f : 1.0f) +
                 0.5f * static_cast<float>(sp.income);
      if (d.current_player == p && d.phase == kPhaseSellPickTarget && d.pending_slot == s) {
        sc += 1000.0f;
      }
      mills[at(n_mills++)] = {s, sc};
    }
    std::sort(mills.begin(), mills.begin() + n_mills, [](const MillCand& a, const MillCand& b) {
      if (a.score != b.score) return a.score > b.score;
      return a.slot < b.slot;
    });

    bool sold_any = false;
    for (int i = 0; i < n_mills; ++i) {
      const int ms = mills[at(i)].slot;
      const auto& msp = tile_spec(kIndCottonMill, d.slot_level[at(ms)]);
      const std::uint32_t reach = vb.connected(1u << kBoardSlots[at(ms)].city);

      int best_port = -1;
      int best_port_rank = 100000;
      for (int ps = 0; ps < kNumBoardSlots; ++ps) {
        if ((v_open_ports & (1ULL << ps)) == 0) continue;
        if ((reach & (1u << kBoardSlots[at(ps)].city)) == 0) continue;
        const int p_vp = tile_spec(kIndPort, d.slot_level[at(ps)]).vp;
        const int rank = (d.slot_owner[at(ps)] == p) ? (-100 - p_vp) : p_vp;
        if (rank < best_port_rank) {
          best_port_rank = rank;
          best_port = ps;
        }
      }

      if (best_port >= 0) {
        v_open_ports &= ~(1ULL << best_port);
        const auto& psp = tile_spec(kIndPort, d.slot_level[at(best_port)]);
        plan->mill_sellable[at(ms)] = true;
        plan->unflipped_realizable[at(ms)] = true;
        plan->unflipped_vp[at(ms)] = static_cast<float>(msp.vp);
        plan->unflipped_inc[at(ms)] = static_cast<float>(msp.income);
        plan->port_paired[at(best_port)] = true;
        plan->unflipped_realizable[at(best_port)] = true;
        plan->unflipped_vp[at(best_port)] = static_cast<float>(psp.vp);
        plan->unflipped_inc[at(best_port)] = static_cast<float>(psp.income);
        plan->sellable_mills_cnt[at(p)] += 1;
        plan->total_realizable_sellable_mills += 1;
        sold_any = true;
      } else if (v_dcm_pos < static_cast<float>(kDcmClosedPos) && v_dcm_tiles_left > 0 &&
                 vb.is_trade_conn(1u << kBoardSlots[at(ms)].city) &&
                 !(v_dcm_pos == static_cast<float>(d.distant_market_pos) && dcm_initial_crash)) {
        v_dcm_pos += dcm_step;
        v_dcm_tiles_left -= 1;
        plan->mill_sellable[at(ms)] = true;
        plan->unflipped_realizable[at(ms)] = true;
        plan->unflipped_vp[at(ms)] = static_cast<float>(msp.vp);
        plan->unflipped_inc[at(ms)] = static_cast<float>(msp.income);
        plan->sellable_mills_cnt[at(p)] += 1;
        plan->total_realizable_sellable_mills += 1;
        sold_any = true;
      }
    }
    if (sold_any) {
      plan->sell_action_cost[at(p)] = 1;
      plan->sell_card_cost[at(p)] = 1;
    }
  }

  int total_rem_all = 0;
  for (int p = 0; p < NPlayers; ++p) total_rem_all += plan->budget.rem_actions[at(p)];
  if (total_rem_all > 0) {
    for (int s = 0; s < kNumBoardSlots; ++s) {
      const int owner = d.slot_owner[at(s)];
      if (owner < 0 || d.slot_flipped[at(s)] != 0) continue;
      const int ind = d.slot_industry[at(s)];
      if (!is_resource_industry(ind)) continue;
      if (d.slot_cubes[at(s)] <= 2 * total_rem_all) {
        const auto& sp = tile_spec(ind, d.slot_level[at(s)]);
        plan->unflipped_realizable[at(s)] = true;
        plan->unflipped_vp[at(s)] = static_cast<float>(sp.vp);
        plan->unflipped_inc[at(s)] = static_cast<float>(sp.income);
      }
    }
  }

  for (int s = 0; s < kNumBoardSlots; ++s) {
    if (!plan->unflipped_realizable[at(s)]) continue;
    const int owner = d.slot_owner[at(s)];
    const int ind = d.slot_industry[at(s)];
    const int lv = d.slot_level[at(s)];
    const float vp = plan->unflipped_vp[at(s)];
    plan->realizable_unflipped_ind_vp[at(owner)] += vp;
    if (lv >= 2) plan->realizable_canal_surv_unflipped_vp[at(owner)] += vp;
    plan->ind_unflipped_vp[at(owner)][at(ind)] += vp;
    plan->loc_unflipped_vp[at(kBoardSlots[at(s)].city)] += vp;
  }
}

template <int NPlayers>
struct GreedyCandidate {
  int kind = 0;  // 1 = single build, 2 = double build, 3 = network
  int ct1 = -1;
  int ct2 = -1;
  int slot = -1;
  int ind = -1;
  int link1 = -1;
  int link2 = -1;
  int act_cost = 1;
  int card_cost = 1;
  int money_cost = 0;
  int cash_back = 0;
  float cand_vp = 0.0f;
  float per_act_score = -1e9f;
};

template <int NPlayers>
void run_joint_build_link_allocator(const BrassLancashireData<NPlayers>& d,
                                    int me,
                                    const std::array<int, kNumCardTypes>& my_card_cnt,
                                    VirtualBoard& vb,
                                    RealizabilityPlan<NPlayers>* plan) {
  int v_money = d.money[at(me)];
  int v_actions = std::max(0, plan->budget.rem_actions[at(me)] - plan->sell_action_cost[at(me)]);
  int v_cards = std::max(0, plan->budget.rem_cards[at(me)] - plan->sell_card_cost[at(me)]);
  int v_links_left = d.links_left[at(me)];
  std::array<int, kNumCardTypes> v_hand = my_card_cnt;
  auto v_mat = d.mat_counts[at(me)];
  std::uint32_t v_net = player_network_mask(d, me);
  std::array<bool, kNumCities> v_city_used{};
  for (int s = 0; s < kNumBoardSlots; ++s) {
    if (vb.slot_owner[at(s)] == me) v_city_used[at(kBoardSlots[at(s)].city)] = true;
  }

  auto v_lowest_lv = [&](int ind) -> int {
    for (int lv = kIndustryMinLevel[at(ind)]; lv <= kIndustryMaxLevel[at(ind)]; ++lv) {
      if (v_mat[at(ind)][at(lv)] > 0) return lv;
    }
    return -1;
  };
  auto sum_v_hand = [&]() -> int {
    int s = 0;
    for (int ct = 0; ct < kNumCardTypes; ++ct) s += v_hand[at(ct)];
    return s;
  };
  auto v_loc_dots = [&](int loc) -> int {
    if (is_external_loc(loc)) return kLocations[at(loc)].printed_link_vp;
    const auto& ls = kLocations[at(loc)];
    int dots = 0;
    for (int s = ls.slot_start; s < ls.slot_start + ls.slot_count; ++s) {
      if (vb.slot_owner[at(s)] >= 0 && (vb.slot_flipped[at(s)] != 0 || plan->unflipped_realizable[at(s)])) {
        dots += tile_spec(vb.slot_ind[at(s)], vb.slot_lv[at(s)]).link_dots;
      }
    }
    return dots;
  };

  auto eval_build_slot_ind = [&](int s, int ind, int act_cost, int card_cost, int ct1, int ct2,
                                 bool skip_res_paid, GreedyCandidate<NPlayers>* best) {
    const auto& bs = kBoardSlots[at(s)];
    if ((bs.allowed_mask & ind_bit(ind)) == 0) return;
    const int lv = v_lowest_lv(ind);
    if (lv < 0) return;
    const auto& sp = tile_spec(ind, lv);
    if (!tile_buildable_in(sp, d.era)) return;
    const bool already_city = (d.era == kEraCanal && v_city_used[at(bs.city)]);
    if (vb.slot_owner[at(s)] < 0) {
      if (already_city || vb.canonical_empty(bs.city, ind) != s) return;
    } else {
      if (vb.slot_ind[at(s)] != ind || vb.slot_lv[at(s)] >= lv) return;
      if (vb.slot_owner[at(s)] != me && (!is_resource_industry(ind) || vb.cubes_all(ind) != 0 || already_city)) {
        return;
      }
    }
    const int coal_need = skip_res_paid ? d.pending_coal_left : sp.coal_req;
    const int iron_need = skip_res_paid ? d.pending_iron_left : sp.iron_req;
    const int coal_c = vb.min_coal(1u << bs.city, coal_need);
    if (coal_c < 0) return;
    const int iron_c = vb.min_iron(iron_need);
    const int tot_cost = sp.cost + coal_c + iron_c;
    if (tot_cost > v_money) return;

    int cash_back = 0;
    bool flips_now = sp.flip_on_build;
    if (ind == kIndIronWorks) {
      int placed = 0;
      cash_back = iron_sell_revenue(vb.iron_market, sp.cubes, &placed);
      if (placed >= sp.cubes) flips_now = true;
    } else if (ind == kIndCoalMine && vb.is_trade_conn(1u << bs.city)) {
      int placed = 0;
      cash_back = coal_sell_revenue(vb.coal_market, sp.cubes, &placed);
      if (placed >= sp.cubes) flips_now = true;
    }
    const float era_mult = (d.era == kEraCanal && lv >= 2) ? 2.0f : 1.0f;
    float cand_vp = 0.0f;
    if (flips_now) {
      cand_vp = static_cast<float>(sp.vp);
    } else if (ind == kIndCottonMill) {
      const bool has_next_act = (v_actions - act_cost >= 1 && v_cards - card_cost >= 1);
      if (has_next_act && vb.is_trade_conn(1u << bs.city)) cand_vp = static_cast<float>(sp.vp);
      else if (d.era == kEraCanal && lv >= 2) cand_vp = 0.35f * static_cast<float>(sp.vp);
    } else if (v_actions - act_cost >= 1 || is_resource_industry(ind)) {
      cand_vp = 0.5f * static_cast<float>(sp.vp);
    }
    const float inc_w = (d.era == kEraCanal) ? 0.7f : 0.3f;
    const float net_sc = cand_vp * era_mult + inc_w * static_cast<float>(sp.income) +
                         0.1f * static_cast<float>(cash_back) -
                         0.05f * static_cast<float>(tot_cost) + (ct2 < 0 ? 0.15f : 0.0f);
    const float pa = net_sc / static_cast<float>(std::max(1, act_cost));
    if (pa > best->per_act_score) {
      *best = {ct2 >= 0 ? 2 : 1, ct1, ct2, s, ind, -1, -1, act_cost, card_cost, tot_cost, cash_back, cand_vp, pa};
    }
  };

  auto apply_cand = [&](const GreedyCandidate<NPlayers>& c) {
    v_actions = std::max(0, v_actions - c.act_cost);
    v_cards = std::max(0, v_cards - c.card_cost);
    v_money = v_money - c.money_cost + c.cash_back;
    if (c.kind == 1 || c.kind == 2) {
      if (c.card_cost > 0 && c.ct1 >= 0 && v_hand[at(c.ct1)] > 0) --v_hand[at(c.ct1)];
      if (c.card_cost > 1 && c.ct2 >= 0 && v_hand[at(c.ct2)] > 0) --v_hand[at(c.ct2)];
      const int lv = v_lowest_lv(c.ind);
      const auto& sp = tile_spec(c.ind, lv);
      const auto& bs = kBoardSlots[at(c.slot)];
      vb.consume_coal(1u << bs.city, sp.coal_req);
      vb.consume_iron(sp.iron_req);
      v_mat[at(c.ind)][at(lv)] -= 1;
      vb.slot_owner[at(c.slot)] = static_cast<std::int8_t>(me);
      vb.slot_ind[at(c.slot)] = static_cast<std::int8_t>(c.ind);
      vb.slot_lv[at(c.slot)] = static_cast<std::int8_t>(lv);
      vb.slot_cubes[at(c.slot)] = sp.cubes;
      bool flipped = sp.flip_on_build;
      if (c.ind == kIndIronWorks) {
        int placed = 0;
        iron_sell_revenue(vb.iron_market, sp.cubes, &placed);
        vb.iron_market += static_cast<std::int8_t>(placed);
        vb.slot_cubes[at(c.slot)] -= static_cast<std::int8_t>(placed);
        if (vb.slot_cubes[at(c.slot)] == 0) flipped = true;
      } else if (c.ind == kIndCoalMine && vb.is_trade_conn(1u << bs.city)) {
        int placed = 0;
        coal_sell_revenue(vb.coal_market, sp.cubes, &placed);
        vb.coal_market += static_cast<std::int8_t>(placed);
        vb.slot_cubes[at(c.slot)] -= static_cast<std::int8_t>(placed);
        if (vb.slot_cubes[at(c.slot)] == 0) flipped = true;
      }
      vb.slot_flipped[at(c.slot)] = flipped ? 1 : 0;
      v_city_used[at(bs.city)] = true;
      v_net |= (1u << bs.city);

      const int opt_idx = (bs.ind0 == c.ind) ? 0 : 1;
      plan->slot_build[at(c.slot)][at(opt_idx)] = true;
      plan->slot_build_vp[at(c.slot)][at(opt_idx)] += c.cand_vp;
      plan->loc_build_cnt[at(bs.city)] += 1;
      plan->loc_build_vp[at(bs.city)] += c.cand_vp;
      plan->ind_build_cnt[at(c.ind)] += 1;
      plan->ind_build_vp[at(c.ind)] += c.cand_vp;
      plan->realizable_future_vp[at(me)] += c.cand_vp;
      if (c.kind == 1 && c.ct1 >= 0) {
        plan->card_copies[at(c.ct1)] += 1;
        plan->card_builds[at(c.ct1)] += 1.0f;
        plan->card_vp[at(c.ct1)] += c.cand_vp;
        plan->card_net_gain[at(c.ct1)] += c.cand_vp + 0.5f * static_cast<float>(sp.income);
      } else if (c.kind == 2) {
        const std::array<int, 2> cts = {c.ct1, c.ct2};
        for (int ct : cts) {
          if (ct < 0) continue;
          plan->card_copies[at(ct)] += 1;
          plan->card_builds[at(ct)] += 0.5f;
          plan->card_double_share[at(ct)] += 0.5f;
          plan->card_vp[at(ct)] += 0.5f * c.cand_vp;
          plan->card_net_gain[at(ct)] += 0.5f * (c.cand_vp + 0.5f * static_cast<float>(sp.income));
        }
      }
    } else if (c.kind == 3) {
      if (c.card_cost > 0 && v_cards < sum_v_hand()) {
        int drop_ct = -1;
        for (int ct = 0; ct < kNumCardTypes; ++ct) {
          if (v_hand[at(ct)] > 0) {
            drop_ct = ct;
            if (is_location_card_type(ct) && !v_city_used[at(ct)]) break;
          }
        }
        if (drop_ct >= 0) --v_hand[at(drop_ct)];
      }
      const std::array<int, 2> lks = {c.link1, c.link2};
      for (int lk_idx : lks) {
        if (lk_idx < 0) continue;
        const auto& lk = kLinks[at(lk_idx)];
        const std::uint32_t ends = (1u << lk.a) | (1u << lk.b);
        if (d.era == kEraRail) vb.consume_coal(ends, 1, lk_idx);
        vb.link_owner[at(lk_idx)] = static_cast<std::int8_t>(me);
        --v_links_left;
        v_net |= ends;
        const float lvp = static_cast<float>(v_loc_dots(lk.a) + v_loc_dots(lk.b));
        plan->link_selected[at(lk_idx)] = true;
        if (lk_idx == c.link1) plan->link1_selected[at(lk_idx)] = true;
        else plan->link2_selected[at(lk_idx)] = true;
        plan->loc_link_cnt[at(lk.a)] += 1;
        plan->loc_link_cnt[at(lk.b)] += 1;
        plan->loc_link_vp[at(lk.a)] += 0.5f * lvp;
        plan->loc_link_vp[at(lk.b)] += 0.5f * lvp;
        plan->realizable_future_vp[at(me)] += lvp;
      }
    }
  };

  auto eval_network = [&](int act_cost, int card_cost, GreedyCandidate<NPlayers>* best) {
    if (v_links_left <= 0 || v_net == 0) return;
    for (int l1 = 0; l1 < kNumLinks; ++l1) {
      const auto& lk1 = kLinks[at(l1)];
      if (vb.link_owner[at(l1)] >= 0) continue;
      if ((d.era == kEraCanal && !lk1.canal) || (d.era == kEraRail && !lk1.rail)) continue;
      const std::uint32_t e1 = (1u << lk1.a) | (1u << lk1.b);
      if ((v_net & e1) == 0) continue;
      const int c1 = (d.era == kEraCanal) ? kCanalLinkCost
                                          : (kRailLinkCost + std::max(0, vb.min_coal(e1, 1, l1)));
      if (d.era == kEraRail && vb.min_coal(e1, 1, l1) < 0) continue;
      if (c1 > v_money) continue;
      const float vp1 = static_cast<float>(v_loc_dots(lk1.a) + v_loc_dots(lk1.b));
      const float pa1 = (vp1 - 0.05f * static_cast<float>(c1)) / static_cast<float>(std::max(1, act_cost));
      if (pa1 > best->per_act_score) {
        *best = {3, -1, -1, -1, -1, l1, -1, act_cost, card_cost, c1, 0, vp1, pa1};
      }
      if (d.era == kEraRail && v_links_left >= 2 && v_money >= kRailDoubleLinkCost) {
        const std::uint32_t net2 = v_net | e1;
        for (int l2 = l1 + 1; l2 < kNumLinks; ++l2) {
          const auto& lk2 = kLinks[at(l2)];
          if (vb.link_owner[at(l2)] >= 0 || !lk2.rail) continue;
          const std::uint32_t e2 = (1u << lk2.a) | (1u << lk2.b);
          if ((net2 & e2) == 0) continue;
          const int coal2 = vb.min_coal(e2, 1, l2);
          if (coal2 < 0) continue;
          const int c2 = c1 + kRailSecondLinkExtraCost + coal2;
          if (c2 > v_money) continue;
          const float vp2 = vp1 + static_cast<float>(v_loc_dots(lk2.a) + v_loc_dots(lk2.b));
          const float pa2 = (vp2 - 0.05f * static_cast<float>(c2)) / static_cast<float>(std::max(1, act_cost));
          if (pa2 > best->per_act_score) {
            *best = {3, -1, -1, -1, -1, l1, l2, act_cost, card_cost, c2, 0, vp2, pa2};
          }
        }
      }
    }
  };

  auto pick_two_fuel_cards = [&](int fixed_ct1, int* out_ct1, int* out_ct2) -> bool {
    *out_ct1 = fixed_ct1;
    *out_ct2 = -1;
    if (fixed_ct1 >= 0) {
      for (int ct = 0; ct < kNumCardTypes; ++ct) {
        if (v_hand[at(ct)] > 0) {
          *out_ct2 = ct;
          return true;
        }
      }
      return false;
    }
    for (int ct = 0; ct < kNumCardTypes; ++ct) {
      for (int k = 0; k < v_hand[at(ct)]; ++k) {
        if (*out_ct1 < 0) *out_ct1 = ct;
        else {
          *out_ct2 = ct;
          return true;
        }
      }
    }
    return false;
  };

  // Resolve any in-progress macro action first (0 extra action budget beyond its committed cost).
  if (d.current_player == me && d.phase != kPhaseChooseAction && d.phase != kPhaseShortfallSell) {
    if (d.phase == kPhaseBuildPickSlot || d.phase == kPhaseBuildPickIndustry ||
        ((d.phase == kPhasePickCoalSource || d.phase == kPhasePickIronSource) &&
         d.resume_kind == kResumeBuild)) {
      const bool is_dbl = (d.pending_action == kActDoubleBuild);
      const int act_c = is_dbl ? 2 : 1;
      GreedyCandidate<NPlayers> best{};
      for (int s = 0; s < kNumBoardSlots; ++s) {
        if (d.pending_slot >= 0 && d.pending_slot != s) continue;
        for (int ind = 0; ind < kNumIndustries; ++ind) {
          if (d.pending_ind >= 0 && d.pending_ind != ind) continue;
          if (!is_dbl && d.pending_card1 >= 0) {
            if (is_location_card_type(d.pending_card1) && kBoardSlots[at(s)].city != d.pending_card1) continue;
            if (is_industry_card_type(d.pending_card1)) {
              if (card_type_industry(d.pending_card1) != ind) continue;
              if (v_net != 0 && (v_net & (1u << kBoardSlots[at(s)].city)) == 0) continue;
            }
          }
          eval_build_slot_ind(s, ind, act_c, 0, d.pending_card1, d.pending_card2,
                              d.pending_ind >= 0, &best);
        }
      }
      if (best.kind != 0) apply_cand(best);
      else v_actions = std::max(0, v_actions - act_c);
    } else if (d.phase == kPhaseBuildPickCard) {
      GreedyCandidate<NPlayers> best{};
      for (int ct = 0; ct < kNumCardTypes; ++ct) {
        if (v_hand[at(ct)] <= 0) continue;
        for (int s = 0; s < kNumBoardSlots; ++s) {
          if (is_location_card_type(ct) && kBoardSlots[at(s)].city != ct) continue;
          for (int ind = 0; ind < kNumIndustries; ++ind) {
            if (is_industry_card_type(ct)) {
              if (card_type_industry(ct) != ind) continue;
              if (v_net != 0 && (v_net & (1u << kBoardSlots[at(s)].city)) == 0) continue;
            }
            eval_build_slot_ind(s, ind, 1, 1, ct, -1, false, &best);
          }
        }
      }
      if (best.kind != 0) apply_cand(best);
      else {
        v_actions = std::max(0, v_actions - 1);
        v_cards = std::max(0, v_cards - 1);
      }
    } else if (d.phase == kPhaseDoubleBuildPickCard1 || d.phase == kPhaseDoubleBuildPickCard2) {
      int ct1 = -1, ct2 = -1;
      const int fixed = (d.phase == kPhaseDoubleBuildPickCard2) ? d.pending_card1 : -1;
      const int card_c = (d.phase == kPhaseDoubleBuildPickCard2) ? 1 : 2;
      bool applied = false;
      if (pick_two_fuel_cards(fixed, &ct1, &ct2)) {
        GreedyCandidate<NPlayers> best{};
        for (int s = 0; s < kNumBoardSlots; ++s) {
          for (int ind = 0; ind < kNumIndustries; ++ind) {
            eval_build_slot_ind(s, ind, 2, card_c, ct1, ct2, false, &best);
          }
        }
        if (best.kind != 0) {
          apply_cand(best);
          applied = true;
        }
      }
      if (!applied) {
        v_actions = std::max(0, v_actions - 2);
        v_cards = std::max(0, v_cards - card_c);
      }
    } else if (d.phase == kPhaseNetworkPickLink1 || d.phase == kPhaseNetworkPickLink2 ||
               ((d.phase == kPhasePickCoalSource || d.phase == kPhasePickIronSource) &&
                (d.resume_kind == kResumeNetworkLink1 || d.resume_kind == kResumeNetworkLink2))) {
      GreedyCandidate<NPlayers> best{};
      eval_network(1, 1, &best);
      if (best.kind != 0) apply_cand(best);
      else {
        v_actions = std::max(0, v_actions - 1);
        v_cards = std::max(0, v_cards - 1);
      }
    } else if (d.phase != kPhaseSellPickMill && d.phase != kPhaseSellPickTarget) {
      v_actions = std::max(0, v_actions - 1);
      v_cards = std::max(0, v_cards - 1);
    }
  }

  for (int step = 0; step < 24 && v_actions > 0 && v_cards > 0; ++step) {
    GreedyCandidate<NPlayers> best{};
    for (int ct = 0; ct < kNumCardTypes; ++ct) {
      if (v_hand[at(ct)] <= 0) continue;
      if (is_location_card_type(ct)) {
        const auto& ls = kLocations[at(ct)];
        for (int s = ls.slot_start; s < ls.slot_start + ls.slot_count; ++s) {
          for (int ind = 0; ind < kNumIndustries; ++ind) {
            eval_build_slot_ind(s, ind, 1, 1, ct, -1, false, &best);
          }
        }
      } else {
        const int ind = card_type_industry(ct);
        for (int s = 0; s < kNumBoardSlots; ++s) {
          if (v_net != 0 && (v_net & (1u << kBoardSlots[at(s)].city)) == 0) continue;
          eval_build_slot_ind(s, ind, 1, 1, ct, -1, false, &best);
        }
      }
    }
    if (v_actions >= 2 && v_cards >= 2 && sum_v_hand() >= 2) {
      int ct1 = -1, ct2 = -1;
      if (pick_two_fuel_cards(-1, &ct1, &ct2)) {
        for (int s = 0; s < kNumBoardSlots; ++s) {
          for (int ind = 0; ind < kNumIndustries; ++ind) {
            eval_build_slot_ind(s, ind, 2, 2, ct1, ct2, false, &best);
          }
        }
      }
    }
    eval_network(1, 1, &best);
    if (best.kind == 0 || best.per_act_score <= 0.0f) break;
    apply_cand(best);
  }

  for (int l = 0; l < kNumLinks; ++l) {
    const int owner = d.link_owner[at(l)];
    if (owner < 0) continue;
    const auto& lk = kLinks[at(l)];
    plan->realizable_link_vp[at(owner)] += static_cast<float>(v_loc_dots(lk.a) + v_loc_dots(lk.b));
  }
  for (int l = 0; l < kNumLinks; ++l) {
    if (!plan->link_selected[at(l)]) continue;
    const auto& lk = kLinks[at(l)];
    plan->realizable_link_vp[at(me)] += static_cast<float>(v_loc_dots(lk.a) + v_loc_dots(lk.b));
  }

  // Strictly public-only opponent future VP upper-bound (never touches hidden hand_cards[opp]).
  for (int p = 0; p < NPlayers; ++p) {
    if (p == me) continue;
    int oa = std::max(0, plan->budget.rem_actions[at(p)] - plan->sell_action_cost[at(p)]);
    int oc = std::max(0, plan->budget.rem_cards[at(p)] - plan->sell_card_cost[at(p)]);
    int om = d.money[at(p)];
    auto omat = d.mat_counts[at(p)];
    while (oa > 0 && oc > 0) {
      float best_vp = 0.0f;
      int best_ind = -1, best_lv = -1, best_cost = 0, best_act = 1;
      for (int ind = 0; ind < kNumIndustries; ++ind) {
        int lv = -1;
        for (int k = kIndustryMinLevel[at(ind)]; k <= kIndustryMaxLevel[at(ind)]; ++k) {
          if (omat[at(ind)][at(k)] > 0) {
            lv = k;
            break;
          }
        }
        if (lv < 0) continue;
        const auto& sp = tile_spec(ind, lv);
        if (!tile_buildable_in(sp, d.era)) continue;
        const int c = sp.cost + sp.coal_req * coal_buy_price(d.coal_market) +
                      sp.iron_req * iron_buy_price(d.iron_market);
        if (c > om) continue;
        const float evp = static_cast<float>(sp.vp) * ((d.era == kEraCanal && lv >= 2) ? 2.0f : 1.0f);
        if (evp > best_vp) {
          best_vp = evp;
          best_ind = ind;
          best_lv = lv;
          best_cost = c;
          best_act = 1;
        }
      }
      if (best_ind < 0 || best_vp <= 0.0f) break;
      omat[at(best_ind)][at(best_lv)] -= 1;
      om -= best_cost;
      oa -= best_act;
      oc -= best_act;
      plan->realizable_future_vp[at(p)] += best_vp;
    }
  }
}

template <int NPlayers>
bool is_slot_ind_placement_legal(const BrassLancashireData<NPlayers>& d,
                                 int p,
                                 int card_type,
                                 int slot,
                                 int ind,
                                 bool is_double,
                                 bool card_already_discarded,
                                 std::uint32_t net) {
  if (slot < 0 || slot >= kNumBoardSlots || ind < 0 || ind >= kNumIndustries) return false;
  const auto& bspec = kBoardSlots[at(slot)];
  if ((bspec.allowed_mask & ind_bit(ind)) == 0) return false;
  const int lv = d.lowest_level(p, ind);
  if (lv < 0 || !tile_buildable_in(tile_spec(ind, lv), d.era)) return false;

  if (!is_double) {
    if (card_type < 0 || card_type >= kNumCardTypes) return false;
    if (!card_already_discarded && d.count_card_type_in_hand(p, card_type) <= 0) return false;
    if (is_location_card_type(card_type)) {
      if (card_type_city(card_type) != bspec.city) return false;
    } else if (is_industry_card_type(card_type)) {
      if (card_type_industry(card_type) != ind) return false;
      if (net != 0 && (net & (1u << bspec.city)) == 0) return false;
    } else {
      return false;
    }
  }

  bool already_here = false;
  if (d.era == kEraCanal) {
    const auto& lspec = kLocations[at(bspec.city)];
    for (int s2 = lspec.slot_start; s2 < lspec.slot_start + lspec.slot_count; ++s2) {
      if (d.slot_owner[at(s2)] == p) {
        already_here = true;
        break;
      }
    }
  }
  if (d.slot_owner[at(slot)] < 0) {
    return !already_here && canonical_empty_slot_for(d, bspec.city, ind) == slot;
  }
  if (d.slot_industry[at(slot)] != ind || d.slot_level[at(slot)] >= lv) return false;
  if (d.slot_owner[at(slot)] != p) {
    return is_resource_industry(ind) && cubes_everywhere(d, ind) == 0 && !already_here;
  }
  return true;
}

template <int NPlayers>
RealizabilityPlan<NPlayers> compute_realizability_plan(
    const BrassLancashireData<NPlayers>& d,
    int me,
    const std::array<int, kNumCardTypes>& my_card_cnt,
    float dcm_avg_step,
    float dcm_crash_prob) {
  RealizabilityPlan<NPlayers> plan{};
  plan.budget = compute_era_action_budget(d);
  VirtualBoard vb{};
  vb.init(d);
  run_cotton_mill_matching(d, vb, dcm_avg_step, dcm_crash_prob, &plan);
  run_joint_build_link_allocator(d, me, my_card_cnt, vb, &plan);
  return plan;
}

}  // namespace

template <int NPlayers>
BrassLancashireTokenEncoder<NPlayers>::BrassLancashireTokenEncoder() {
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
  layout_.graph_sparse_mask = false;
  layout_.global_token_types = 0;

  auto bind = [&](int anchor_idx, int head, int action) {
    layout_.anchor_action[at(anchor_idx * kNumPointerHeads + head)] = action;
  };

  for (int a = 0; a <= kActFinishSubAction; ++a) {
    bind(kAnchorGlobal, a, a);
  }
  for (int ind = 0; ind < kNumIndustries; ++ind) {
    bind(kAnchorIndBase + ind, 0, kActIndBase + ind);
  }
  for (int s = 0; s < kNumBoardSlots; ++s) {
    bind(kAnchorSlotBase + s, 0, kActSlotBase + s);
  }
  for (int l = 0; l < kNumLinks; ++l) {
    bind(kAnchorLinkBase + l, 0, kActLinkBase + l);
  }
  for (int ct = 0; ct < kNumCardTypes; ++ct) {
    bind(kAnchorCardBase + ct, 0, kActCardBase + ct);
  }
}

template <int NPlayers>
std::string BrassLancashireTokenEncoder<NPlayers>::layout_json() {
  return "{\"token_dim\":80,\"header\":4,"
         "\"header_fields\":[\"valid\",\"entity\",\"anchor\",\"type\"],"
         "\"num_heads\":11,\"relation_key_column\":76,\"relation_link_column\":77,"
         "\"relation_link_count\":3,\"relation_max_id\":30,"
         "\"graph_sparse_mask\":false,\"global_token_types\":0,"
         "\"types\":[\"global\",\"player\",\"industry\",\"location\","
         "\"board_slot\",\"link\",\"card_type\"]}";
}

template <int NPlayers>
void BrassLancashireTokenEncoder<NPlayers>::encode_features(
    const IGameState& masked_state,
    int perspective_player,
    const IBeliefTracker* tracker,
    std::vector<float>* out) const {
  const auto& st = checked_cast<const BrassLancashireState<NPlayers>>(masked_state);
  const auto& d = st.data;
  const int me = perspective_player;
  const auto* bt = dynamic_cast<const BrassLancashireBeliefTracker<NPlayers>*>(tracker);
  static const BrassLancashireBeliefMemory<NPlayers> kEmptyMem{};
  const auto& mem = bt ? bt->memory() : kEmptyMem;

  out->clear();
  out->reserve(static_cast<std::size_t>(1 + NPlayers + 5 * NPlayers + kNumLocations +
                                        kNumBoardSlots + kNumLinks + kNumCardTypes) *
               kTokenDim);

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

  // ---- Precompute strictly public board & turn-order summaries (never reads hidden fields) ----
  std::array<std::uint32_t, NPlayers> player_nets{};
  for (int p = 0; p < NPlayers; ++p) {
    player_nets[at(p)] = player_network_mask(d, p);
  }

  std::uint32_t coal_mine_locs = 0;
  std::uint32_t unflipped_port_locs = 0;
  std::uint32_t trade_locs = 0;
  for (int s = 0; s < kNumBoardSlots; ++s) {
    if (d.slot_owner[at(s)] < 0) continue;
    const int city = kBoardSlots[at(s)].city;
    if (d.slot_industry[at(s)] == kIndCoalMine && d.slot_flipped[at(s)] == 0 &&
        d.slot_cubes[at(s)] > 0) {
      coal_mine_locs |= (1u << city);
    }
    if (d.slot_industry[at(s)] == kIndPort && d.slot_flipped[at(s)] == 0) {
      unflipped_port_locs |= (1u << city);
    }
  }
  for (int loc = 0; loc < kNumLocations; ++loc) {
    if (is_trade_location(d, loc)) trade_locs |= (1u << loc);
  }
  const auto coal_dist = coal_mine_locs
                             ? distances_from(d, coal_mine_locs)
                             : [] {
                                 std::array<std::int8_t, kNumLocations> a;
                                 a.fill(-1);
                                 return a;
                               }();
  const std::uint32_t trade_reach_all = trade_locs ? connected_mask(d, trade_locs) : 0u;
  const std::uint32_t unflipped_port_reach_all =
      unflipped_port_locs ? connected_mask(d, unflipped_port_locs) : 0u;

  // Connected-component decomposition across all 25 locations for O(1) port & coal-cost lookup.
  std::array<int, kNumLocations> loc_comp{};
  loc_comp.fill(-1);
  int num_comps = 0;
  for (int start = 0; start < kNumLocations; ++start) {
    if (loc_comp[at(start)] >= 0) continue;
    const std::uint32_t cm = connected_mask(d, 1u << start);
    for (int loc = 0; loc < kNumLocations; ++loc) {
      if ((cm & (1u << loc)) != 0) loc_comp[at(loc)] = num_comps;
    }
    ++num_comps;
  }
  std::array<int, kNumLocations> comp_board_coal{}, comp_my_ports{}, comp_opp_ports{};
  std::array<bool, kNumLocations> comp_has_trade{};
  for (int loc = 0; loc < kNumLocations; ++loc) {
    if (is_trade_location(d, loc)) comp_has_trade[at(loc_comp[at(loc)])] = true;
  }
  int total_board_coal = 0, total_board_iron = 0;
  int total_unflipped_ports = 0;
  for (int s = 0; s < kNumBoardSlots; ++s) {
    const int owner = d.slot_owner[at(s)];
    if (owner < 0) continue;
    const int c = loc_comp[at(kBoardSlots[at(s)].city)];
    const int ind = d.slot_industry[at(s)];
    if (d.slot_flipped[at(s)] == 0) {
      if (ind == kIndCoalMine && d.slot_cubes[at(s)] > 0) {
        comp_board_coal[at(c)] += d.slot_cubes[at(s)];
        total_board_coal += d.slot_cubes[at(s)];
      } else if (ind == kIndIronWorks && d.slot_cubes[at(s)] > 0) {
        total_board_iron += d.slot_cubes[at(s)];
      } else if (ind == kIndPort) {
        ++total_unflipped_ports;
        if (owner == me) ++comp_my_ports[at(c)];
        else ++comp_opp_ports[at(c)];
      }
    }
  }
  const int market_coal1 = coal_buy_price(d.coal_market);
  std::array<int, kNumLocations> loc_coal1_cost{};
  for (int loc = 0; loc < kNumLocations; ++loc) {
    const int c = loc_comp[at(loc)];
    if (comp_board_coal[at(c)] > 0) loc_coal1_cost[at(loc)] = 0;
    else if (comp_has_trade[at(c)]) loc_coal1_cost[at(loc)] = market_coal1;
    else loc_coal1_cost[at(loc)] = -1;
  }

  // Turn order ranks (current and predicted next round via stable_sort on round_spent) + budgets.
  std::array<int, NPlayers> cur_turn_rank{};
  std::array<int, NPlayers> pred_next_turn_rank{};
  auto next_order = d.turn_order;
  std::stable_sort(next_order.begin(), next_order.end(), [&](std::int8_t a, std::int8_t b) {
    return d.round_spent[at(a)] < d.round_spent[at(b)];
  });
  for (int r = 0; r < NPlayers; ++r) {
    cur_turn_rank[at(d.turn_order[at(r)])] = r;
    pred_next_turn_rank[at(next_order[at(r)])] = r;
  }
  std::array<int, NPlayers> budget_for_first{}, spare_budget_rank{};
  int min_spent = d.round_spent[0], max_spent = d.round_spent[0];
  for (int p = 0; p < NPlayers; ++p) {
    min_spent = std::min(min_spent, d.round_spent[at(p)]);
    max_spent = std::max(max_spent, d.round_spent[at(p)]);
    int b1 = 1000, bs = 1000;
    bool has_behind = false;
    for (int q = 0; q < NPlayers; ++q) {
      if (q == p) continue;
      const int max_extra =
          (cur_turn_rank[at(q)] < cur_turn_rank[at(p)] ? d.round_spent[at(q)] - 1 : d.round_spent[at(q)]) -
          d.round_spent[at(p)];
      b1 = std::min(b1, max_extra);
      if (pred_next_turn_rank[at(q)] > pred_next_turn_rank[at(p)]) {
        bs = std::min(bs, max_extra);
        has_behind = true;
      }
    }
    budget_for_first[at(p)] = b1;
    spare_budget_rank[at(p)] = has_behind ? std::max(0, bs) : 0;
  }

  // Per-player standing link VP, flipped/unflipped industry VP, Canal Lv2+ surviving VP.
  std::array<std::array<int, kNumIndustries>, NPlayers> built_cnt{}, flipped_cnt{}, unflipped_cnt{};
  std::array<std::array<int, kNumIndustries>, NPlayers> unflipped_ind_raw_vp{};
  std::array<int, kNumLocations> loc_raw_unflipped_vp{};
  std::array<int, NPlayers> standing_link_vp{};
  std::array<int, NPlayers> standing_flipped_ind_vp{};
  std::array<int, NPlayers> canal_surviving_flipped_vp{};
  std::array<int, NPlayers> unflipped_ports_cnt{};
  std::array<int, NPlayers> canal_vanishing_lv1_cnt{};

  for (int s = 0; s < kNumBoardSlots; ++s) {
    const int owner = d.slot_owner[at(s)];
    if (owner < 0) continue;
    const int ind = d.slot_industry[at(s)];
    const int lv = d.slot_level[at(s)];
    const auto& sp = tile_spec(ind, lv);
    built_cnt[at(owner)][at(ind)] += 1;
    if (lv == 1) canal_vanishing_lv1_cnt[at(owner)] += 1;
    if (d.slot_flipped[at(s)] != 0) {
      flipped_cnt[at(owner)][at(ind)] += 1;
      standing_flipped_ind_vp[at(owner)] += sp.vp;
      if (lv >= 2) canal_surviving_flipped_vp[at(owner)] += sp.vp;
    } else {
      unflipped_cnt[at(owner)][at(ind)] += 1;
      unflipped_ind_raw_vp[at(owner)][at(ind)] += sp.vp;
      loc_raw_unflipped_vp[at(kBoardSlots[at(s)].city)] += sp.vp;
      if (ind == kIndPort) unflipped_ports_cnt[at(owner)] += 1;
    }
  }
  for (int l = 0; l < kNumLinks; ++l) {
    const int owner = d.link_owner[at(l)];
    if (owner < 0) continue;
    const auto& lk = kLinks[at(l)];
    standing_link_vp[at(owner)] += link_icons_at(d, lk.a, false) + link_icons_at(d, lk.b, false);
  }

  // Exact Distant Cotton Market remaining-tile statistics (from public initial_dcm_tiles - distant_discards).
  float dcm_avg_step = 0.0f;
  float dcm_crash_prob = (d.distant_market_pos >= kDcmClosedPos) ? 1.0f : 0.0f;
  float dcm_expected_inc = 0.0f;
  {
    const auto dcm_init = initial_dcm_tiles<NPlayers>();
    std::array<bool, Cfg::kNumDcmTiles> used{};
    const int disc_n = std::min<int>(d.distant_discard_count, Cfg::kNumDcmTiles);
    for (int i = 0; i < disc_n; ++i) {
      const std::int8_t val = d.distant_discards[at(i)];
      for (int j = 0; j < Cfg::kNumDcmTiles; ++j) {
        if (!used[at(j)] && dcm_init[at(j)] == val) {
          used[at(j)] = true;
          break;
        }
      }
    }
    int rem_cnt = 0, sum_step = 0, crash_cnt = 0, sum_inc = 0;
    for (int j = 0; j < Cfg::kNumDcmTiles; ++j) {
      if (used[at(j)]) continue;
      ++rem_cnt;
      const int step = -static_cast<int>(dcm_init[at(j)]);
      sum_step += step;
      const int nxt_pos = static_cast<int>(d.distant_market_pos) + step;
      if (nxt_pos >= kDcmClosedPos) {
        ++crash_cnt;
      } else {
        sum_inc += kDcmTrack[at(nxt_pos)];
      }
    }
    if (rem_cnt > 0 && d.distant_market_pos < kDcmClosedPos) {
      dcm_avg_step = static_cast<float>(sum_step) / static_cast<float>(rem_cnt);
      dcm_crash_prob = static_cast<float>(crash_cnt) / static_cast<float>(rem_cnt);
      dcm_expected_inc = static_cast<float>(sum_inc) / static_cast<float>(rem_cnt);
    } else if (rem_cnt > 0) {
      dcm_avg_step = static_cast<float>(sum_step) / static_cast<float>(rem_cnt);
    }
  }

  // Public discard counts per player & card_type, plus ONLY perspective_player's own hand counts.
  std::array<std::array<int, kNumCardTypes>, NPlayers> disc_by_player{};
  std::array<int, kNumCardTypes> total_disc_cnt{};
  for (int p = 0; p < NPlayers; ++p) {
    const int cnt = std::min<int>(d.public_discard_count[at(p)], BrassLancashireData<NPlayers>::kMaxPlayerDiscards);
    for (int i = 0; i < cnt; ++i) {
      const int ct = d.public_discard[at(p)][at(i)];
      if (ct >= 0 && ct < kNumCardTypes) {
        disc_by_player[at(p)][at(ct)] += 1;
        total_disc_cnt[at(ct)] += 1;
      }
    }
  }
  std::array<int, kNumCardTypes> my_card_cnt{};
  int total_unseen_cards = 0;
  for (int ct = 0; ct < kNumCardTypes; ++ct) {
    my_card_cnt[at(ct)] = d.count_card_type_in_hand(me, ct);
    total_unseen_cards +=
        std::max(0, kCardTypeCounts<NPlayers>[at(ct)] - my_card_cnt[at(ct)] - total_disc_cnt[at(ct)]);
  }
  int opp_hands_total = 0;
  for (int rel = 1; rel < NPlayers; ++rel) {
    opp_hands_total += std::max(0, static_cast<int>(d.hand_size[at((me + rel) % NPlayers)]));
  }
  const float unseen_deck_share =
      (total_unseen_cards > 0)
          ? clampf(static_cast<float>(d.deck_size + d.under_deck_size) /
                       static_cast<float>(total_unseen_cards),
                   0.0f, 1.0f)
          : 0.0f;
  const bool is_perfect_endgame = (d.deck_size + d.under_deck_size == 0);
  const bool coal_depleted = (cubes_everywhere(d, kIndCoalMine) == 0);
  const bool iron_depleted = (cubes_everywhere(d, kIndIronWorks) == 0);
  const auto plan = compute_realizability_plan(d, me, my_card_cnt, dcm_avg_step, dcm_crash_prob);

  // ---- 0. Global Token (1 token, anchor 1 + kAnchorGlobal) ----
  {
    float* f = push_token(kEntGlobal, 1 + kAnchorGlobal, kTypeGlobal, 0, 0, 0, 0);
    const int rounds_left_era = std::max(0, Cfg::kRoundsPerEra - static_cast<int>(d.round));
    const int rounds_left_total = rounds_left_era + (d.era == kEraCanal ? Cfg::kRoundsPerEra : 0);
    const int loan_rounds_left =
        (d.era == kEraCanal)
            ? (rounds_left_era + Cfg::kLastRailLoanRound)
            : std::max(0, Cfg::kLastRailLoanRound - static_cast<int>(d.round) + 1);
    f[0] = (d.era == kEraRail) ? 1.0f : 0.0f;
    f[1] = static_cast<float>(d.round) / static_cast<float>(Cfg::kRoundsPerEra);
    f[2] = static_cast<float>(rounds_left_era) / static_cast<float>(Cfg::kRoundsPerEra);
    f[3] = static_cast<float>(rounds_left_total) / static_cast<float>(2 * Cfg::kRoundsPerEra);
    f[4] = static_cast<float>(d.actions_left) / 2.0f;
    f[5] = (d.current_player == me) ? 1.0f : 0.0f;
    f[6] = static_cast<float>(d.turn_idx) / static_cast<float>(NPlayers);
    f[7] = static_cast<float>(NPlayers) / 4.0f;
    f[8] = loans_allowed(d) ? 1.0f : 0.0f;
    f[9] = d.virtual_link_enabled ? 1.0f : 0.0f;
    f[10] = static_cast<float>(d.coal_market) / static_cast<float>(kCoalMarketCap);
    f[11] = static_cast<float>(coal_buy_price(d.coal_market)) / 5.0f;
    f[12] = static_cast<float>(d.iron_market) / static_cast<float>(kIronMarketCap);
    f[13] = static_cast<float>(iron_buy_price(d.iron_market)) / 5.0f;
    f[14] = static_cast<float>(cubes_everywhere(d, kIndCoalMine)) / 20.0f;
    f[15] = static_cast<float>(cubes_everywhere(d, kIndIronWorks)) / 16.0f;
    f[16] = static_cast<float>(d.deck_size) / static_cast<float>(Cfg::kDeckSize);
    f[17] = static_cast<float>(d.under_deck_size) / static_cast<float>(Cfg::kRailRothschildCount);
    f[18] = static_cast<float>(d.distant_market_pos) / static_cast<float>(kDcmClosedPos);
    f[19] = (d.distant_market_pos >= kDcmClosedPos || d.distant_deck_size <= 0) ? 1.0f : 0.0f;
    f[20] = (d.distant_market_pos < kDcmClosedPos)
                ? static_cast<float>(kDcmTrack[at(d.distant_market_pos)]) / 3.0f
                : 0.0f;
    f[21] = static_cast<float>(d.distant_deck_size) / static_cast<float>(Cfg::kNumDcmTiles);
    f[22] = dcm_avg_step / 4.0f;
    f[23] = dcm_crash_prob;
    f[24] = dcm_expected_inc / 3.0f;
    if (d.phase >= 0 && d.phase <= 15) f[25 + d.phase] = 1.0f;
    if (d.resume_kind >= 0 && d.resume_kind <= 5) f[41 + d.resume_kind] = 1.0f;
    f[47] = (d.pending_action >= 0) ? static_cast<float>(d.pending_action + 1) / 11.0f : 0.0f;
    f[48] = static_cast<float>(d.pending_coal_left) / 2.0f;
    f[49] = static_cast<float>(d.pending_iron_left) / 2.0f;
    f[50] = static_cast<float>(d.pending_sell_count) / 4.0f;
    f[51] = static_cast<float>(d.pending_develop_count) / 2.0f;
    f[52] = clampf(static_cast<float>(d.pending_shortfall_owed) / 25.0f, 0.0f, 1.0f);
    f[53] = (d.pending_card1 >= 0) ? 1.0f : 0.0f;
    f[54] = (d.pending_card2 >= 0) ? 1.0f : 0.0f;
    f[55] = static_cast<float>(d.ply) / 100.0f;
    f[56] = static_cast<float>(loan_rounds_left) / 16.0f;
    f[57] = (d.era == kEraRail && d.round == Cfg::kLastRailLoanRound) ? 1.0f : 0.0f;
    f[58] = coal_depleted ? 1.0f : 0.0f;
    f[59] = iron_depleted ? 1.0f : 0.0f;
    f[60] = static_cast<float>(total_board_coal) / 20.0f;
    f[61] = static_cast<float>(total_board_iron) / 16.0f;
    f[62] = static_cast<float>(total_unseen_cards) / static_cast<float>(Cfg::kDeckSize);
    f[63] = is_perfect_endgame ? 1.0f : 0.0f;
    f[64] = static_cast<float>(opp_hands_total) / static_cast<float>(3 * kHandSize);
    f[65] = static_cast<float>(total_unflipped_ports) / 8.0f;
    f[66] = static_cast<float>(plan.total_realizable_sellable_mills) / 8.0f;
    f[67] = (d.era == kEraRail && d.phase == kPhaseNetworkPickLink2) ? 1.0f : 0.0f;
    f[68] = (d.era == kEraCanal && d.round == Cfg::kRoundsPerEra) ? 1.0f : 0.0f;
    f[69] = (d.era == kEraRail && d.round == Cfg::kRoundsPerEra) ? 1.0f : 0.0f;
    f[70] = clampf(static_cast<float>(max_spent - min_spent) / 30.0f, 0.0f, 2.0f);
    f[71] = (d.pending_coal_left + d.pending_iron_left > 0) ? 1.0f : 0.0f;
  }

  // ---- 1. Player Tokens (NPlayers tokens, ordered from perspective_player = rel 0) ----
  const bool me_can_double_build =
      (d.current_player == me && d.phase == kPhaseChooseAction && can_double_build(d, me));
  for (int rel = 0; rel < NPlayers; ++rel) {
    const int p = (me + rel) % NPlayers;
    float* f = push_token(kEntPlayerBase + rel, 0, kTypePlayer, 0, 0, 0, 0);
    const int inc_lv = income_level(d.income_space[at(p)]);
    const int total_rem_flipped =
        standing_flipped_ind_vp[at(p)] +
        (d.era == kEraCanal ? canal_surviving_flipped_vp[at(p)] : 0);
    f[0] = (rel == 0) ? 1.0f : 0.0f;
    f[1] = static_cast<float>(rel) / static_cast<float>(NPlayers);
    f[2] = (d.current_player == p) ? 1.0f : 0.0f;
    f[3] = static_cast<float>(cur_turn_rank[at(p)]) / static_cast<float>(NPlayers);
    f[4] = (cur_turn_rank[at(p)] == 0) ? 1.0f : 0.0f;
    f[5] = static_cast<float>(pred_next_turn_rank[at(p)]) / static_cast<float>(NPlayers);
    f[6] = (pred_next_turn_rank[at(p)] == 0) ? 1.0f : 0.0f;
    f[7] = clampf(static_cast<float>(d.money[at(p)]) / 40.0f, 0.0f, 3.0f);
    f[8] = clampf(static_cast<float>(plan.budget.rem_actions[at(p)]) / 20.0f, 0.0f, 1.0f);
    f[9] = clampf(static_cast<float>(d.round_spent[at(p)]) / 30.0f, 0.0f, 2.5f);
    f[10] = static_cast<float>(d.income_space[at(p)]) / static_cast<float>(kMaxIncomeSpace);
    f[11] = static_cast<float>(inc_lv) / 30.0f;
    f[12] = (loans_allowed(d) && inc_lv - 3 >= kMinIncomeLevel) ? 1.0f : 0.0f;
    f[13] = static_cast<float>(d.vp[at(p)]) / 150.0f;
    f[14] = static_cast<float>(standing_link_vp[at(p)]) / 60.0f;
    f[15] = plan.realizable_link_vp[at(p)] / 60.0f;
    f[16] = static_cast<float>(standing_flipped_ind_vp[at(p)]) / 80.0f;
    f[17] = plan.realizable_unflipped_ind_vp[at(p)] / 60.0f;
    f[18] = static_cast<float>(canal_surviving_flipped_vp[at(p)]) / 60.0f;
    f[19] = plan.realizable_canal_surv_unflipped_vp[at(p)] / 60.0f;
    f[20] = static_cast<float>(total_rem_flipped) / 120.0f;
    f[21] = static_cast<float>(d.links_left[at(p)]) / static_cast<float>(kLinksPerPlayer);
    f[22] = static_cast<float>(kLinksPerPlayer - d.links_left[at(p)]) /
            static_cast<float>(kLinksPerPlayer);
    f[23] = static_cast<float>(d.hand_size[at(p)]) / static_cast<float>(kHandSize);
    f[24] = static_cast<float>(d.public_discard_count[at(p)]) /
            static_cast<float>(Cfg::kRoundsPerEra * 2);
    f[25] = static_cast<float>(d.score_breakdown[at(p)][at(kScoreCanalLink)]) / 60.0f;
    f[26] = static_cast<float>(d.score_breakdown[at(p)][at(kScoreCanalInd)]) / 60.0f;
    f[27] = static_cast<float>(d.score_breakdown[at(p)][at(kScoreRailLink)]) / 60.0f;
    f[28] = static_cast<float>(d.score_breakdown[at(p)][at(kScoreRailInd)]) / 80.0f;
    f[29] = static_cast<float>(d.score_breakdown[at(p)][at(kScoreMoneyMinusShortfall)]) / 20.0f;
    for (int ind = 0; ind < kNumIndustries; ++ind) {
      f[30 + ind] = static_cast<float>(built_cnt[at(p)][at(ind)]) / 6.0f;
      f[35 + ind] = static_cast<float>(flipped_cnt[at(p)][at(ind)]) / 6.0f;
      f[40 + ind] = static_cast<float>(unflipped_cnt[at(p)][at(ind)]) / 4.0f;
      const int lv = d.lowest_level(p, ind);
      f[45 + ind] = (lv > 0) ? static_cast<float>(lv) / 4.0f : 0.0f;
    }
    f[50] = static_cast<float>(plan.sellable_mills_cnt[at(p)]) / 4.0f;
    f[51] = static_cast<float>(unflipped_ports_cnt[at(p)]) / 4.0f;
    f[52] = clampf(plan.realizable_future_vp[at(p)] / 60.0f, 0.0f, 2.0f);
    f[53] = (d.pending_shortfall_player == p) ? 1.0f : 0.0f;
    f[54] = clampf(static_cast<float>(d.round_spent[at(p)] - d.round_spent[at(me)]) / 30.0f, -1.0f, 1.0f);
    f[55] = clampf(static_cast<float>(d.vp[at(p)] - d.vp[at(me)]) / 50.0f, -1.0f, 1.0f);
    f[56] = clampf(static_cast<float>(budget_for_first[at(p)]) / 25.0f, -1.0f, 1.0f);
    f[57] = (budget_for_first[at(p)] >= 0) ? 1.0f : 0.0f;
    f[58] = (cur_turn_rank[at(p)] == NPlayers - 1 && pred_next_turn_rank[at(p)] == 0) ? 1.0f : 0.0f;
    f[59] = clampf(static_cast<float>(spare_budget_rank[at(p)]) / 25.0f, 0.0f, 1.0f);
    f[60] = static_cast<float>(spaces_to_next_income_level(d.income_space[at(p)])) / 4.0f;
    f[61] = (inc_lv < 0) ? 1.0f : 0.0f;
    f[62] = clampf(static_cast<float>(std::max(0, -(d.money[at(p)] + inc_lv))) / 20.0f, 0.0f, 1.0f);
    f[63] = (d.money[at(p)] + inc_lv < 0) ? 1.0f : 0.0f;
    f[64] = clampf(static_cast<float>(d.money[at(p)] + inc_lv) / 40.0f, -0.5f, 3.0f);
    f[65] = (static_cast<float>(canal_surviving_flipped_vp[at(p)]) +
             plan.realizable_canal_surv_unflipped_vp[at(p)]) /
            80.0f;
    f[66] = (d.era == kEraCanal) ? static_cast<float>(canal_vanishing_lv1_cnt[at(p)]) / 8.0f : 0.0f;
    f[67] = static_cast<float>(d.mat_counts[at(p)][at(kIndShipyard)][0]) / 2.0f;
    f[68] = (rel == 0 && me_can_double_build) ? 1.0f : 0.0f;
    f[69] = (bt && rel > 0) ? mem.old_card_retention_ratio(p, d.hand_size[at(p)]) : 0.0f;
    f[70] = bt ? clampf(static_cast<float>(mem.double_build_count[at(p)]) / 4.0f, 0.0f, 1.0f) : 0.0f;
    f[71] = bt ? clampf(static_cast<float>(mem.develop_count[at(p)]) / 6.0f, 0.0f, 1.0f) : 0.0f;
  }

  // ---- 2. IndustryTrack Tokens (5 * NPlayers tokens, rel_key = 26 + ind) ----
  const bool me_can_iron1 = (min_iron_cost(d, 1) <= d.money[at(me)]);
  const bool me_can_develop_indep = (me_can_iron1 && can_develop_any(d, me));
  const bool me_can_double_indep = can_double_build(d, me);
  std::array<bool, kNumLocations> comp_has_my_unsellable_mill{};
  for (int s = 0; s < kNumBoardSlots; ++s) {
    if (d.slot_owner[at(s)] == me && d.slot_industry[at(s)] == kIndCottonMill &&
        d.slot_flipped[at(s)] == 0 && !can_sell_mill(d, me, s)) {
      comp_has_my_unsellable_mill[at(loc_comp[at(kBoardSlots[at(s)].city)])] = true;
    }
  }
  std::array<bool, kNumBoardSlots> slot_affordable_indep{}, can_build_slot_indep{};
  std::array<bool, kNumIndustries> can_build_ind_indep{};
  std::array<bool, kNumCities> can_build_city_indep{};
  for (int s = 0; s < kNumBoardSlots; ++s) {
    const int city = kBoardSlots[at(s)].city;
    for (int ind = 0; ind < kNumIndustries; ++ind) {
      if (!is_slot_ind_placement_legal(d, me, -1, s, ind, true, true, player_nets[at(me)])) continue;
      const int cost = build_cost_total(d, me, s, ind);
      const bool afford = (cost >= 0 && cost <= d.money[at(me)]);
      if (afford) slot_affordable_indep[at(s)] = true;
      bool can_here = (me_can_double_indep && afford);
      if (!can_here && afford) {
        const int ind_ct = kCardTypeIndBase + ind;
        can_here = (my_card_cnt[at(city)] > 0 &&
                    can_build_slot_ind(d, me, city, s, ind, false, false)) ||
                   (my_card_cnt[at(ind_ct)] > 0 &&
                    can_build_slot_ind(d, me, ind_ct, s, ind, false, false));
      }
      if (can_here) {
        can_build_slot_indep[at(s)] = true;
        can_build_ind_indep[at(ind)] = true;
        can_build_city_indep[at(city)] = true;
      }
    }
  }
  for (int rel = 0; rel < NPlayers; ++rel) {
    const int p = (me + rel) % NPlayers;
    for (int ind = 0; ind < kNumIndustries; ++ind) {
      const int anchor_1based = (rel == 0) ? (1 + kAnchorIndBase + ind) : 0;
      float* f = push_token(kEntIndBase + rel * kNumIndustries + ind, anchor_1based,
                            kTypeIndustry, 26 + ind, 0, 0, 0);
      f[ind] = 1.0f;
      f[5] = (rel == 0) ? 1.0f : 0.0f;
      f[6] = static_cast<float>(rel) / static_cast<float>(NPlayers);
      const int lv = d.lowest_level(p, ind);
      if (lv >= 0) {
        const auto& sp = tile_spec(ind, lv);
        const int max_lv = kIndustryMaxLevel[at(ind)];
        f[7] = 1.0f;
        f[8] = static_cast<float>(lv) / 4.0f;
        f[9] = static_cast<float>(d.mat_counts[at(p)][at(ind)][at(lv)]) / 3.0f;
        f[10] = tile_buildable_in(sp, d.era) ? 1.0f : 0.0f;
        f[11] = static_cast<float>(sp.cost) / 25.0f;
        f[12] = static_cast<float>(sp.coal_req);
        f[13] = static_cast<float>(sp.iron_req);
        f[14] = static_cast<float>(sp.cubes) / 6.0f;
        f[15] = static_cast<float>(sp.income) / 7.0f;
        f[16] = static_cast<float>(sp.vp) / 18.0f;
        f[17] = (lv >= 2) ? 1.0f : 0.0f;
        f[18] = sp.flip_on_build ? 1.0f : 0.0f;
        f[19] = static_cast<float>(d.total_mat_tiles_for_ind(p, ind)) / 12.0f;
        f[41] = (d.era == kEraCanal && lv == 1) ? 1.0f : 0.0f;
        f[42] = (d.era == kEraCanal && lv >= 2) ? 1.0f : 0.0f;
        const int mkt_est = sp.cost + sp.coal_req * market_coal1 + sp.iron_req * iron_buy_price(d.iron_market);
        f[52] = clampf(static_cast<float>(mkt_est) / 30.0f, 0.0f, 1.5f);
        if (lv < max_lv) {
          const auto& nxt = tile_spec(ind, lv + 1);
          f[20] = 1.0f;
          f[21] = static_cast<float>(nxt.vp) / 18.0f;
          f[22] = static_cast<float>(nxt.cost) / 25.0f;
          f[23] = static_cast<float>(nxt.income) / 7.0f;
          f[24] = tile_buildable_in(nxt, d.era) ? 1.0f : 0.0f;
        }
        if (lv + 2 <= max_lv) {
          f[25] = static_cast<float>(tile_spec(ind, lv + 2).vp) / 18.0f;
        }
      }
      f[26] = static_cast<float>(built_cnt[at(p)][at(ind)]) / 6.0f;
      f[27] = static_cast<float>(flipped_cnt[at(p)][at(ind)]) / 6.0f;
      f[28] = static_cast<float>(unflipped_cnt[at(p)][at(ind)]) / 4.0f;
      for (int s_lv = 0; s_lv < kNumTileLevelSlots; ++s_lv) {
        f[29 + s_lv] = static_cast<float>(d.mat_counts[at(p)][at(ind)][at(s_lv)]) / 3.0f;
      }
      if (rel == 0) {
        f[34] = (d.pending_ind == ind) ? 1.0f : 0.0f;
        f[35] = (d.current_player == me && d.phase == kPhaseBuildPickIndustry &&
                 d.pending_slot >= 0 &&
                 can_build_slot_ind(d, me, d.pending_card1, d.pending_slot, ind,
                                    d.pending_action == kActDoubleBuild, true))
                    ? 1.0f
                    : 0.0f;
        f[36] = (d.current_player == me &&
                 (d.phase == kPhaseDevelopPick1 || d.phase == kPhaseDevelopPick2) &&
                 lv >= 0 && me_can_iron1)
                    ? 1.0f
                    : 0.0f;
        f[47] = (d.pending_action == kActDevelop && d.pending_ind == ind) ? 1.0f : 0.0f;
      }
      if (ind == kIndShipyard) {
        f[43] = static_cast<float>(d.mat_counts[at(p)][at(kIndShipyard)][0]) / 2.0f;
        f[44] = (d.mat_counts[at(p)][at(kIndShipyard)][0] == 0) ? 1.0f : 0.0f;
      }
      f[45] = (ind == kIndCoalMine && coal_depleted) ? 1.0f : 0.0f;
      f[46] = (ind == kIndIronWorks && iron_depleted) ? 1.0f : 0.0f;
      const int ct = kCardTypeIndBase + ind;
      const int tot = kCardTypeCounts<NPlayers>[at(ct)];
      if (tot > 0) {
        const int u = std::max(0, tot - my_card_cnt[at(ct)] - total_disc_cnt[at(ct)]);
        f[37] = static_cast<float>(tot) / 8.0f;
        f[38] = static_cast<float>(my_card_cnt[at(ct)]) / static_cast<float>(tot);
        f[39] = static_cast<float>(total_disc_cnt[at(ct)]) / static_cast<float>(tot);
        f[40] = static_cast<float>(u) / static_cast<float>(tot);
        const float exp_opp =
            (total_unseen_cards > 0)
                ? static_cast<float>(u * opp_hands_total) / static_cast<float>(total_unseen_cards)
                : 0.0f;
        f[48] = clampf(exp_opp / 4.0f, 0.0f, 1.0f);
        f[49] = prob_any_opp_holds(total_unseen_cards, u, opp_hands_total);
        f[50] = unseen_deck_share;
        f[51] = (is_perfect_endgame && u > 0) ? 1.0f : 0.0f;
      }
      f[53] = static_cast<float>(unflipped_cnt[at(p)][at(ind)]) / 4.0f;
      f[54] = (rel == 0) ? clampf(static_cast<float>(plan.ind_build_cnt[at(ind)]) / 4.0f, 0.0f, 1.0f) : 0.0f;
      f[55] = (rel == 0) ? clampf(plan.ind_build_vp[at(ind)] / 18.0f, 0.0f, 3.0f) : 0.0f;
      f[56] = clampf(plan.ind_unflipped_vp[at(p)][at(ind)] / 18.0f, 0.0f, 3.0f);
      f[57] = clampf(static_cast<float>(plan.budget.rem_actions[at(p)]) / 20.0f, 0.0f, 1.0f);
      f[58] = (rel == 0 && plan.ind_build_cnt[at(ind)] > 0) ? 1.0f : 0.0f;
      f[59] = (rel == 0 && can_build_ind_indep[at(ind)]) ? 1.0f : 0.0f;
      f[60] = static_cast<float>(unflipped_ind_raw_vp[at(p)][at(ind)]) / 18.0f;
      f[61] = (rel == 0 && lv >= 0 && me_can_develop_indep) ? 1.0f : 0.0f;
    }
  }

  // ---- 3. Location Tokens (25 tokens: 19 cities + 6 external, rel_key = 1 + loc) ----
  std::array<int, kNumLocations> loc_era_deg{}, loc_built_adj{}, loc_realizable_dots{};
  for (int s = 0; s < kNumBoardSlots; ++s) {
    if (d.slot_owner[at(s)] < 0) continue;
    if (d.slot_flipped[at(s)] != 0 || plan.unflipped_realizable[at(s)]) {
      loc_realizable_dots[at(kBoardSlots[at(s)].city)] +=
          tile_spec(d.slot_industry[at(s)], d.slot_level[at(s)]).link_dots;
    }
  }
  for (int loc = kFirstExternalLoc; loc < kNumLocations; ++loc) {
    loc_realizable_dots[at(loc)] = kLocations[at(loc)].printed_link_vp;
  }
  for (int l = 0; l < kNumLinks; ++l) {
    const auto& lk = kLinks[at(l)];
    if ((d.era == kEraCanal && lk.canal) || (d.era == kEraRail && lk.rail)) {
      loc_era_deg[at(lk.a)] += 1;
      loc_era_deg[at(lk.b)] += 1;
    }
    if (d.link_owner[at(l)] >= 0) {
      loc_built_adj[at(lk.a)] += 1;
      loc_built_adj[at(lk.b)] += 1;
    }
  }
  std::array<int, kNumCities> empty_slots_in_city{};
  std::array<int, kNumCities> city_single_empty{}, city_multi_empty{};
  std::array<std::array<bool, NPlayers>, kNumCities> city_has_tile{};
  std::array<std::uint8_t, kNumCities> city_open_ind_mask{};
  for (int loc = 0; loc < kNumLocations; ++loc) {
    float* f = push_token(kEntLocBase + loc, 0, kTypeLocation, 1 + loc, 0, 0, 0);
    const auto& lspec = kLocations[at(loc)];
    const int comp = loc_comp[at(loc)];
    const int c1 = loc_coal1_cost[at(loc)];
    f[0] = lspec.is_city ? 1.0f : 0.0f;
    f[1] = lspec.is_city ? 0.0f : 1.0f;
    f[2] = lspec.is_external_market ? 1.0f : 0.0f;
    f[3] = is_trade_location(d, loc) ? 1.0f : 0.0f;
    f[4] = static_cast<float>(link_icons_at(d, loc, false)) / 6.0f;
    f[5] = static_cast<float>(loc_realizable_dots[at(loc)]) / 6.0f;
    const int cd = coal_dist[at(loc)];
    f[6] = (cd >= 0) ? 1.0f : 0.0f;
    f[7] = (cd >= 0) ? (1.0f / (1.0f + static_cast<float>(cd))) : 0.0f;
    f[8] = (trade_reach_all & (1u << loc)) ? 1.0f : 0.0f;
    f[9] = (unflipped_port_reach_all & (1u << loc)) ? 1.0f : 0.0f;
    for (int rel = 0; rel < NPlayers; ++rel) {
      const int p = (me + rel) % NPlayers;
      f[10 + rel] = (player_nets[at(p)] & (1u << loc)) ? 1.0f : 0.0f;
    }
    f[39] = (c1 >= 0) ? 1.0f : 0.0f;
    f[40] = (c1 >= 0) ? (static_cast<float>(c1) / 5.0f) : 1.0f;
    f[41] = clampf(static_cast<float>(comp_my_ports[at(comp)]) / 4.0f, 0.0f, 1.0f);
    f[42] = clampf(static_cast<float>(comp_opp_ports[at(comp)]) / 4.0f, 0.0f, 1.0f);
    f[53] = ((d.pending_link1 >= 0 &&
              (kLinks[at(d.pending_link1)].a == loc || kLinks[at(d.pending_link1)].b == loc)) ||
             (d.pending_link2 >= 0 &&
              (kLinks[at(d.pending_link2)].a == loc || kLinks[at(d.pending_link2)].b == loc)))
                ? 1.0f
                : 0.0f;
    if (lspec.is_city) {
      int emp = 0, emp_single = 0, emp_multi = 0;
      std::uint8_t open_mask = 0;
      std::array<int, NPlayers> seat_slots{};
      std::array<int, kNumIndustries> ind_built{};
      for (int s = lspec.slot_start; s < lspec.slot_start + lspec.slot_count; ++s) {
        const int owner = d.slot_owner[at(s)];
        if (owner < 0) {
          ++emp;
          if (kBoardSlots[at(s)].is_single) ++emp_single;
          else ++emp_multi;
          open_mask |= kBoardSlots[at(s)].allowed_mask;
        } else {
          seat_slots[at(owner)] += 1;
          city_has_tile[at(loc)][at(owner)] = true;
          ind_built[at(d.slot_industry[at(s)])] += 1;
        }
      }
      empty_slots_in_city[at(loc)] = emp;
      city_single_empty[at(loc)] = emp_single;
      city_multi_empty[at(loc)] = emp_multi;
      city_open_ind_mask[at(loc)] = open_mask;
      f[14] = static_cast<float>(lspec.slot_count) / 4.0f;
      f[15] = static_cast<float>(emp) / 4.0f;
      for (int rel = 0; rel < NPlayers; ++rel) {
        const int p = (me + rel) % NPlayers;
        f[16 + rel] = static_cast<float>(seat_slots[at(p)]) / 4.0f;
        f[43 + rel] = city_has_tile[at(loc)][at(p)] ? 1.0f : 0.0f;
      }
      for (int ind = 0; ind < kNumIndustries; ++ind) {
        f[20 + ind] = (open_mask & ind_bit(ind)) ? 1.0f : 0.0f;
        f[25 + ind] = static_cast<float>(ind_built[at(ind)]) / 4.0f;
      }
      const int tot = kCardTypeCounts<NPlayers>[at(loc)];
      f[38] = (tot == 0) ? 1.0f : 0.0f;
      if (tot > 0) {
        const int u = std::max(0, tot - my_card_cnt[at(loc)] - total_disc_cnt[at(loc)]);
        f[30] = static_cast<float>(tot) / 4.0f;
        f[31] = static_cast<float>(my_card_cnt[at(loc)]) / static_cast<float>(tot);
        f[32] = static_cast<float>(total_disc_cnt[at(loc)]) / static_cast<float>(tot);
        f[33] = static_cast<float>(u) / static_cast<float>(tot);
        const float exp_opp =
            (total_unseen_cards > 0)
                ? static_cast<float>(u * opp_hands_total) / static_cast<float>(total_unseen_cards)
                : 0.0f;
        f[49] = clampf(exp_opp / 4.0f, 0.0f, 1.0f);
        f[50] = prob_any_opp_holds(total_unseen_cards, u, opp_hands_total);
        f[51] = (is_perfect_endgame && u > 0) ? 1.0f : 0.0f;
        f[52] = static_cast<float>(u) / 4.0f;
      }
      f[34] = (d.pending_slot >= 0 && kBoardSlots[at(d.pending_slot)].city == loc) ? 1.0f : 0.0f;
      f[35] = (d.pending_card1 == loc || d.pending_card2 == loc) ? 1.0f : 0.0f;
      f[47] = static_cast<float>(emp_single) / 4.0f;
      f[48] = static_cast<float>(emp_multi) / 4.0f;
      if (bt) {
        float max_db_conf = 0.0f, max_missed = 0.0f;
        bool any_reached = false;
        for (int rel = 1; rel < NPlayers; ++rel) {
          const int opp = (me + rel) % NPlayers;
          const int d_db = mem.draws_since_db_city[at(opp)][at(loc)];
          if (d_db >= 0) {
            max_db_conf = std::max(max_db_conf, std::exp(-0.35f * static_cast<float>(d_db)));
          }
          max_missed = std::max(max_missed, clampf(static_cast<float>(mem.missed_build_opp[at(opp)][at(loc)]) / 6.0f, 0.0f, 1.0f));
          if (mem.link_reached_unbuilt[at(opp)][at(loc)]) any_reached = true;
        }
        f[54] = max_db_conf;
        f[55] = max_missed;
        f[56] = any_reached ? 1.0f : 0.0f;
      }
    }
    f[36] = static_cast<float>(loc_era_deg[at(loc)]) / 6.0f;
    f[37] = static_cast<float>(loc_built_adj[at(loc)]) / 6.0f;
    f[57] = clampf(static_cast<float>(plan.loc_build_cnt[at(loc)]) / 4.0f, 0.0f, 1.0f);
    f[58] = (plan.loc_build_cnt[at(loc)] > 0) ? 1.0f : 0.0f;
    f[59] = clampf(plan.loc_build_vp[at(loc)] / 18.0f, 0.0f, 3.0f);
    f[60] = clampf(plan.loc_unflipped_vp[at(loc)] / 18.0f, 0.0f, 3.0f);
    f[61] = (plan.loc_link_cnt[at(loc)] > 0) ? 1.0f : 0.0f;
    f[62] = clampf(plan.loc_link_vp[at(loc)] / 10.0f, 0.0f, 2.0f);
    f[63] = static_cast<float>(loc_raw_unflipped_vp[at(loc)]) / 18.0f;
    f[64] = static_cast<float>(link_icons_at(d, loc, true)) / 6.0f;
    f[65] = (lspec.is_city && can_build_city_indep[at(loc)]) ? 1.0f : 0.0f;
  }

  // ---- 4. BoardSlot Tokens (43 tokens, rel_links -> [1+city, 26+ind0, 26+ind1 or 0]) ----
  std::uint64_t coal_source_mask = 0;
  if (d.current_player == me && d.phase == kPhasePickCoalSource) {
    std::uint32_t origins = 0;
    int extra_link = -1;
    if (d.resume_kind == kResumeBuild && d.pending_slot >= 0 && d.pending_slot < kNumBoardSlots) {
      origins = 1u << kBoardSlots[at(d.pending_slot)].city;
    } else if (d.resume_kind == kResumeNetworkLink1 && d.pending_link1 >= 0 && d.pending_link1 < kNumLinks) {
      origins = (1u << kLinks[at(d.pending_link1)].a) | (1u << kLinks[at(d.pending_link1)].b);
      extra_link = d.pending_link1;
    } else if (d.resume_kind == kResumeNetworkLink2 && d.pending_link2 >= 0 && d.pending_link2 < kNumLinks) {
      origins = (1u << kLinks[at(d.pending_link2)].a) | (1u << kLinks[at(d.pending_link2)].b);
      extra_link = d.pending_link2;
    }
    if (origins != 0) coal_source_mask = closest_coal_mines_mask(d, origins, extra_link);
  }
  const std::uint64_t iron_source_mask =
      (d.current_player == me && d.phase == kPhasePickIronSource) ? available_iron_works_mask(d) : 0ULL;

  for (int s = 0; s < kNumBoardSlots; ++s) {
    const auto& bs = kBoardSlots[at(s)];
    const int link0 = 1 + bs.city;
    const int link1 = 26 + bs.ind0;
    const int link2 = (bs.ind1 >= 0) ? (26 + bs.ind1) : 0;
    float* f = push_token(kEntSlotBase + s, 1 + kAnchorSlotBase + s, kTypeBoardSlot,
                          0, link0, link1, link2);
    for (int ind = 0; ind < kNumIndustries; ++ind) {
      f[ind] = (bs.allowed_mask & ind_bit(ind)) ? 1.0f : 0.0f;
    }
    f[5] = bs.is_single ? 1.0f : 0.0f;
    const int owner = d.slot_owner[at(s)];
    f[6] = (owner < 0) ? 1.0f : 0.0f;
    if (owner >= 0) {
      const int rel_owner = (owner - me + NPlayers) % NPlayers;
      f[7 + rel_owner] = 1.0f;
      f[11] = (owner == me) ? 1.0f : 0.0f;
      f[12] = (owner != me) ? 1.0f : 0.0f;
      const int ind = d.slot_industry[at(s)];
      const int lv = d.slot_level[at(s)];
      const auto& sp = tile_spec(ind, lv);
      f[13 + ind] = 1.0f;
      f[18] = static_cast<float>(lv) / 4.0f;
      f[19] = (d.slot_flipped[at(s)] != 0) ? 1.0f : 0.0f;
      f[20] = (d.slot_flipped[at(s)] == 0) ? 1.0f : 0.0f;
      f[21] = static_cast<float>(d.slot_cubes[at(s)]) / 6.0f;
      if (is_resource_industry(ind) && d.slot_flipped[at(s)] == 0 && sp.cubes > 0) {
        f[22] = static_cast<float>(d.slot_cubes[at(s)]) / static_cast<float>(sp.cubes);
      }
      f[23] = (d.slot_flipped[at(s)] != 0) ? (static_cast<float>(sp.vp) / 18.0f) : 0.0f;
      f[24] = (d.slot_flipped[at(s)] != 0) ? (static_cast<float>(sp.income) / 7.0f) : 0.0f;
      f[25] = (d.era == kEraCanal && lv == 1) ? 1.0f : 0.0f;
      f[26] = (d.era == kEraCanal && lv >= 2) ? 1.0f : 0.0f;
      f[27] = static_cast<float>(sp.cost / 2) / 12.0f;
      if (ind == kIndCottonMill && d.slot_flipped[at(s)] == 0) {
        f[28] = (unflipped_port_reach_all & (1u << bs.city)) ? 1.0f : 0.0f;
        f[29] = (trade_reach_all & (1u << bs.city)) ? 1.0f : 0.0f;
        f[30] = plan.mill_sellable[at(s)] ? 1.0f : 0.0f;
      }
      const int my_lv = d.lowest_level(me, ind);
      const bool my_era_ok = (my_lv > lv && tile_buildable_in(tile_spec(ind, my_lv), d.era));
      f[58] = (owner != me && my_era_ok && is_resource_industry(ind) &&
               cubes_everywhere(d, ind) == 0 &&
               !(d.era == kEraCanal && city_has_tile[at(bs.city)][at(me)]))
                  ? 1.0f
                  : 0.0f;
      f[59] = (owner == me && my_era_ok) ? 1.0f : 0.0f;
      if (d.slot_flipped[at(s)] == 0 && plan.unflipped_realizable[at(s)]) {
        f[68] = plan.unflipped_vp[at(s)] / 18.0f;
        f[69] = plan.unflipped_inc[at(s)] / 7.0f;
      }
      f[70] = (d.slot_flipped[at(s)] == 0) ? (static_cast<float>(sp.vp) / 18.0f) : 0.0f;
      f[71] = (ind == kIndPort && plan.port_paired[at(s)]) ? 1.0f : 0.0f;
    } else {
      auto encode_opt = [&](int opt_ind, int opt_idx, int base_col) {
        if (opt_ind < 0) return;
        const int cost = build_cost_total(d, me, s, opt_ind);
        f[base_col + 0] = (cost >= 0) ? 1.0f : 0.0f;
        f[base_col + 1] = (cost >= 0) ? clampf(static_cast<float>(cost) / 30.0f, 0.0f, 1.5f) : 0.0f;
        f[base_col + 2] = plan.slot_build[at(s)][at(opt_idx)] ? 1.0f : 0.0f;
        f[base_col + 3] = clampf(plan.slot_build_vp[at(s)][at(opt_idx)] / 18.0f, 0.0f, 2.0f);
      };
      encode_opt(bs.ind0, 0, 33);
      encode_opt(bs.ind1, 1, 37);
    }
    f[31] = slot_affordable_indep[at(s)] ? 1.0f : 0.0f;
    f[32] = can_build_slot_indep[at(s)] ? 1.0f : 0.0f;
    f[66] = (plan.slot_build[at(s)][0] || plan.slot_build[at(s)][1]) ? 1.0f : 0.0f;
    f[67] = clampf((plan.slot_build_vp[at(s)][0] + plan.slot_build_vp[at(s)][1]) / 18.0f, 0.0f, 2.0f);
    f[41] = (d.pending_slot == s) ? 1.0f : 0.0f;
    bool slot_legal = false;
    if (d.current_player == me) {
      if (d.phase == kPhaseBuildPickSlot) {
        const bool is_double = (d.pending_action == kActDoubleBuild);
        for (int ind = 0; ind < kNumIndustries; ++ind) {
          if (can_build_slot_ind(d, me, d.pending_card1, s, ind, is_double, true)) {
            slot_legal = true;
            break;
          }
        }
      } else if (d.phase == kPhaseSellPickMill) {
        slot_legal = can_sell_mill(d, me, s);
      } else if (d.phase == kPhaseSellPickTarget) {
        slot_legal = can_sell_mill_to_port(d, me, d.pending_slot, s);
      } else if (d.phase == kPhasePickCoalSource) {
        slot_legal = ((coal_source_mask & (1ULL << s)) != 0);
      } else if (d.phase == kPhasePickIronSource) {
        slot_legal = ((iron_source_mask & (1ULL << s)) != 0);
      } else if (d.phase == kPhaseShortfallSell) {
        slot_legal = (owner == me);
      }
    }
    f[42] = slot_legal ? 1.0f : 0.0f;
    f[43] = (kCardTypeCounts<NPlayers>[at(bs.city)] == 0) ? 1.0f : 0.0f;
    for (int rel = 0; rel < NPlayers; ++rel) {
      const int p = (me + rel) % NPlayers;
      f[44 + rel] = (player_nets[at(p)] & (1u << bs.city)) ? 1.0f : 0.0f;
      f[48 + rel] = city_has_tile[at(bs.city)][at(p)] ? 1.0f : 0.0f;
    }
    const int c1_slot = loc_coal1_cost[at(bs.city)];
    const int cd_slot = coal_dist[at(bs.city)];
    const int comp_slot = loc_comp[at(bs.city)];
    f[52] = (c1_slot >= 0) ? 1.0f : 0.0f;
    f[53] = (c1_slot >= 0) ? (static_cast<float>(c1_slot) / 5.0f) : 1.0f;
    f[54] = (cd_slot >= 0) ? (1.0f / (1.0f + static_cast<float>(cd_slot))) : 0.0f;
    f[55] = (trade_reach_all & (1u << bs.city)) ? 1.0f : 0.0f;
    f[56] = clampf(static_cast<float>(comp_my_ports[at(comp_slot)]) / 4.0f, 0.0f, 1.0f);
    f[57] = clampf(static_cast<float>(comp_opp_ports[at(comp_slot)]) / 4.0f, 0.0f, 1.0f);
    f[60] = (d.pending_slot == s && (d.phase == kPhaseBuildPickIndustry || d.resume_kind == kResumeBuild))
                ? 1.0f
                : 0.0f;
    f[61] = (d.pending_slot == s && d.phase == kPhaseSellPickTarget) ? 1.0f : 0.0f;
    f[62] = ((coal_source_mask & (1ULL << s)) != 0) ? 1.0f : 0.0f;
    f[63] = ((iron_source_mask & (1ULL << s)) != 0) ? 1.0f : 0.0f;
    f[64] = (owner < 0 && bs.is_single) ? 1.0f : 0.0f;
    f[65] = (owner < 0 && !bs.is_single) ? 1.0f : 0.0f;
  }

  // ---- 5. Link Tokens (all 36 links, rel_links -> [1+a, 1+b, 0]) ----
  const std::uint64_t my_buildable_links1 = buildable_links_mask(d, me);
  const std::uint64_t my_buildable_links2 = buildable_second_rail_links_mask(d, me);
  for (int l = 0; l < kNumLinks; ++l) {
    const auto& lk = kLinks[at(l)];
    const int owner = d.link_owner[at(l)];
    float* f = push_token(kEntLinkBase + l, 1 + kAnchorLinkBase + l, kTypeLink,
                          0, 1 + lk.a, 1 + lk.b, 0);
    f[0] = lk.canal ? 1.0f : 0.0f;
    f[1] = lk.rail ? 1.0f : 0.0f;
    f[2] = ((d.era == kEraCanal && lk.canal) || (d.era == kEraRail && lk.rail)) ? 1.0f : 0.0f;
    f[3] = (owner < 0) ? 1.0f : 0.0f;
    if (owner >= 0) {
      const int rel_owner = (owner - me + NPlayers) % NPlayers;
      f[4 + rel_owner] = 1.0f;
      f[8] = (owner == me) ? 1.0f : 0.0f;
      f[9] = (owner != me) ? 1.0f : 0.0f;
    }
    const int cur_dots = link_icons_at(d, lk.a, false) + link_icons_at(d, lk.b, false);
    const int real_dots = loc_realizable_dots[at(lk.a)] + loc_realizable_dots[at(lk.b)];
    const bool link_realizable = (owner >= 0 || plan.link_selected[at(l)]);
    f[10] = (owner >= 0) ? (static_cast<float>(cur_dots) / 10.0f) : 0.0f;
    f[11] = link_realizable ? (static_cast<float>(real_dots) / 10.0f) : 0.0f;
    f[12] = (is_external_loc(lk.a) || is_external_loc(lk.b)) ? 1.0f : 0.0f;
    f[13] = (kLocations[at(lk.a)].is_external_market ||
             kLocations[at(lk.b)].is_external_market)
                ? 1.0f
                : 0.0f;
    const std::uint32_t ends = (1u << lk.a) | (1u << lk.b);
    f[14] = ((player_nets[at(me)] & ends) != 0) ? 1.0f : 0.0f;
    f[15] = ((player_nets[at(me)] & ends) == ends) ? 1.0f : 0.0f;
    f[16] = plan.link1_selected[at(l)] ? 1.0f : 0.0f;
    f[17] = plan.link2_selected[at(l)] ? 1.0f : 0.0f;
    f[18] = ((trade_reach_all & ends) != 0) ? 1.0f : 0.0f;
    f[19] = (d.pending_link1 == l || d.pending_link2 == l) ? 1.0f : 0.0f;
    if (d.era == kEraRail && owner < 0 && lk.rail) {
      const int c1 = min_coal_cost(d, ends, 1, l);
      f[20] = (c1 >= 0) ? 1.0f : 0.0f;
      f[21] = (c1 >= 0) ? clampf(static_cast<float>(kRailLinkCost + c1) / 15.0f, 0.0f, 1.5f) : 0.0f;
      f[22] = (coal_dist[at(lk.a)] == 0 || coal_dist[at(lk.b)] == 0) ? 1.0f : 0.0f;
      f[32] = (c1 >= 0) ? clampf(static_cast<float>(kRailSecondLinkExtraCost + c1) / 15.0f, 0.0f, 1.5f) : 0.0f;
      f[37] = ((d.phase == kPhaseNetworkPickLink2 && (my_buildable_links2 & (1ULL << l)) != 0) ||
               (d.links_left[at(me)] >= 2 && c1 >= 0 &&
                (kRailSecondLinkExtraCost + c1) <= d.money[at(me)]))
                  ? 1.0f
                  : 0.0f;
    }
    f[33] = plan.link_selected[at(l)] ? 1.0f : 0.0f;
    f[34] = plan.link_selected[at(l)] ? (static_cast<float>(real_dots) / 10.0f) : 0.0f;
    f[35] = (owner >= 0) ? (static_cast<float>(real_dots) / 10.0f) : 0.0f;
    f[36] = ((my_buildable_links1 & (1ULL << l)) != 0) ? 1.0f : 0.0f;
    f[38] = static_cast<float>(cur_dots) / 10.0f;
    f[39] = static_cast<float>(link_icons_at(d, lk.a, true) + link_icons_at(d, lk.b, true)) / 10.0f;
    for (int rel = 0; rel < NPlayers; ++rel) {
      const int p = (me + rel) % NPlayers;
      f[23 + rel] = ((player_nets[at(p)] & ends) != 0) ? 1.0f : 0.0f;
    }
    f[27] = (d.pending_link1 == l && d.phase == kPhaseNetworkPickLink2) ? 1.0f : 0.0f;
    f[28] = (d.current_player == me &&
             ((d.phase == kPhaseNetworkPickLink1 && (my_buildable_links1 & (1ULL << l))) ||
              (d.phase == kPhaseNetworkPickLink2 && (my_buildable_links2 & (1ULL << l)))))
                ? 1.0f
                : 0.0f;
    f[29] = (is_trade_location(d, lk.a) || is_trade_location(d, lk.b)) ? 1.0f : 0.0f;
    const int ca = loc_comp[at(lk.a)];
    const int cb = loc_comp[at(lk.b)];
    const bool ca_sell = comp_has_trade[at(ca)] || (comp_my_ports[at(ca)] + comp_opp_ports[at(ca)] > 0);
    const bool cb_sell = comp_has_trade[at(cb)] || (comp_my_ports[at(cb)] + comp_opp_ports[at(cb)] > 0);
    f[30] = ((comp_has_my_unsellable_mill[at(ca)] && cb_sell) ||
             (comp_has_my_unsellable_mill[at(cb)] && ca_sell))
                ? 1.0f
                : 0.0f;
    f[31] = (((player_nets[at(me)] & (1u << lk.a)) != 0 && comp_board_coal[at(cb)] > 0 &&
              comp_board_coal[at(ca)] == 0) ||
             ((player_nets[at(me)] & (1u << lk.b)) != 0 && comp_board_coal[at(ca)] > 0 &&
              comp_board_coal[at(cb)] == 0))
                ? 1.0f
                : 0.0f;
  }

  // ---- 6. CardType Tokens (all 24 card types, rel_links -> [1+city or 26+ind, 0, 0]) ----
  for (int ct = 0; ct < kNumCardTypes; ++ct) {
    const int link0 = is_location_card_type(ct) ? (1 + ct) : (26 + card_type_industry(ct));
    float* f = push_token(kEntCardBase + ct, 1 + kAnchorCardBase + ct, kTypeCardType,
                          0, link0, 0, 0);
    const int tot = kCardTypeCounts<NPlayers>[at(ct)];
    const int my_cnt = my_card_cnt[at(ct)];
    const int u = (tot > 0) ? std::max(0, tot - my_cnt - total_disc_cnt[at(ct)]) : 0;
    f[0] = is_location_card_type(ct) ? 1.0f : 0.0f;
    f[1] = is_industry_card_type(ct) ? 1.0f : 0.0f;
    f[2] = (tot > 0) ? 1.0f : 0.0f;
    f[3] = static_cast<float>(tot) / 8.0f;
    f[4] = static_cast<float>(my_cnt) / 4.0f;
    f[5] = (my_cnt > 0) ? 1.0f : 0.0f;
    if (tot > 0) {
      f[6] = static_cast<float>(my_cnt) / static_cast<float>(tot);
      f[7] = static_cast<float>(total_disc_cnt[at(ct)]) / static_cast<float>(tot);
      f[8] = static_cast<float>(u) / static_cast<float>(tot);
      for (int rel = 0; rel < NPlayers; ++rel) {
        const int p = (me + rel) % NPlayers;
        f[9 + rel] = static_cast<float>(disc_by_player[at(p)][at(ct)]) / static_cast<float>(tot);
      }
      const float exp_opp =
          (total_unseen_cards > 0)
              ? static_cast<float>(u * opp_hands_total) / static_cast<float>(total_unseen_cards)
              : 0.0f;
      f[19] = static_cast<float>(u) / 8.0f;
      f[20] = clampf(exp_opp / 4.0f, 0.0f, 1.0f);
      f[21] = prob_any_opp_holds(total_unseen_cards, u, opp_hands_total);
      f[22] = unseen_deck_share;
      f[23] = (is_perfect_endgame && u > 0) ? 1.0f : 0.0f;
    }
    f[24] = (is_location_card_type(ct) && tot == 0) ? 1.0f : 0.0f;
    f[13] = (my_cnt > 0 && can_build_with_card(d, me, ct, false)) ? 1.0f : 0.0f;
    f[40] = can_build_with_card(d, me, ct, true) ? 1.0f : 0.0f;
    {
      bool has_slot = false, affordable = false, coal_ok = false, iron_ok = false, sell_synergy = false;
      int min_cost = -1;
      auto check_slot_ind = [&](int s, int ind) {
        if (!is_slot_ind_placement_legal(d, me, ct, s, ind, false, true, player_nets[at(me)])) return;
        has_slot = true;
        const auto& sp = tile_spec(ind, d.lowest_level(me, ind));
        const int city = kBoardSlots[at(s)].city;
        const int coal_c = min_coal_cost(d, 1u << city, sp.coal_req);
        const int iron_c = min_iron_cost(d, sp.iron_req);
        if (coal_c >= 0 && coal_c <= d.money[at(me)]) coal_ok = true;
        if (iron_c <= d.money[at(me)]) iron_ok = true;
        if (coal_c >= 0) {
          const int tot_c = sp.cost + coal_c + iron_c;
          if (tot_c <= d.money[at(me)]) affordable = true;
          if (min_cost < 0 || tot_c < min_cost) min_cost = tot_c;
        }
        if ((ind == kIndCottonMill &&
             ((trade_reach_all & (1u << city)) != 0 || (unflipped_port_reach_all & (1u << city)) != 0)) ||
            (ind == kIndPort && comp_has_my_unsellable_mill[at(loc_comp[at(city)])]) ||
            (ind == kIndCoalMine && (trade_reach_all & (1u << city)) != 0)) {
          sell_synergy = true;
        }
      };
      if (is_location_card_type(ct)) {
        const auto& ls = kLocations[at(ct)];
        for (int s = ls.slot_start; s < ls.slot_start + ls.slot_count; ++s) {
          for (int ind = 0; ind < kNumIndustries; ++ind) check_slot_ind(s, ind);
        }
      } else {
        const int ind = card_type_industry(ct);
        for (int s = 0; s < kNumBoardSlots; ++s) check_slot_ind(s, ind);
      }
      f[41] = has_slot ? 1.0f : 0.0f;
      f[42] = affordable ? 1.0f : 0.0f;
      f[43] = coal_ok ? 1.0f : 0.0f;
      f[44] = iron_ok ? 1.0f : 0.0f;
      f[45] = sell_synergy ? 1.0f : 0.0f;
      f[46] = (min_cost >= 0) ? clampf(static_cast<float>(min_cost) / 30.0f, 0.0f, 1.5f) : 0.0f;
      f[47] = (my_cnt > 0 && (me_can_double_indep || my_buildable_links1 != 0)) ? 1.0f : 0.0f;
      f[48] = (plan.card_builds[at(ct)] > 0.0f) ? 1.0f : 0.0f;
    }
    if (is_location_card_type(ct)) {
      f[14] = static_cast<float>(empty_slots_in_city[at(ct)]) / 4.0f;
      f[15] = (player_nets[at(me)] & (1u << ct)) ? 1.0f : 0.0f;
      f[35] = ((city_open_ind_mask[at(ct)] & (ind_bit(kIndPort) | ind_bit(kIndCottonMill))) != 0)
                  ? 1.0f
                  : 0.0f;
    } else {
      const int ind = card_type_industry(ct);
      const int lv = d.lowest_level(me, ind);
      f[16] = (lv >= 0 && tile_buildable_in(tile_spec(ind, lv), d.era)) ? 1.0f : 0.0f;
      f[17] = (player_nets[at(me)] != 0) ? 1.0f : 0.0f;
      f[35] = (ind == kIndPort || ind == kIndCottonMill) ? 1.0f : 0.0f;
    }
    f[18] = (d.pending_card1 == ct || d.pending_card2 == ct) ? 1.0f : 0.0f;
    f[25] = clampf(plan.card_double_share[at(ct)], 0.0f, 1.0f);
    const bool card_legal_now =
        (d.current_player == me && my_cnt > 0 &&
         ((d.phase == kPhaseBuildPickCard && can_build_with_card(d, me, ct, false)) ||
          d.phase == kPhaseDoubleBuildPickCard1 ||
          (d.phase == kPhaseDoubleBuildPickCard2 && (my_cnt - (d.pending_card1 == ct ? 1 : 0)) > 0) ||
          d.phase == kPhaseDiscardFuelCard));
    f[26] = card_legal_now ? 1.0f : 0.0f;
    f[27] = (d.pending_card1 == ct) ? 1.0f : 0.0f;
    f[28] = (d.pending_card2 == ct) ? 1.0f : 0.0f;
    for (int rel = 1; rel < NPlayers; ++rel) {
      const int opp = (me + rel) % NPlayers;
      if (bt) {
        const int d_db = is_location_card_type(ct)
                             ? mem.draws_since_db_city[at(opp)][at(ct)]
                             : mem.draws_since_db_ind[at(opp)][at(card_type_industry(ct))];
        f[28 + rel] = (d_db >= 0) ? std::exp(-0.35f * static_cast<float>(d_db)) : 0.0f;
      }
      f[31 + rel] = (plan.budget.rem_actions[at(opp)] > 0 && plan.budget.rem_cards[at(opp)] > 0 &&
                     can_build_with_card(d, opp, ct, true))
                        ? 1.0f
                        : 0.0f;
    }
    f[36] = clampf(static_cast<float>(plan.card_copies[at(ct)]) / 4.0f, 0.0f, 1.0f);
    f[37] = plan.card_builds[at(ct)];
    f[38] = clampf(plan.card_vp[at(ct)] / 18.0f, 0.0f, 3.0f);
    f[39] = clampf(plan.card_net_gain[at(ct)] / 25.0f, 0.0f, 3.0f);
  }
}

template class BrassLancashireTokenEncoder<2>;
template class BrassLancashireTokenEncoder<3>;
template class BrassLancashireTokenEncoder<4>;

}  // namespace board_ai::brasslancashire
