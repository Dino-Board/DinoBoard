#include "wingspan_rules.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "../../engine/core/viz_runtime.h"

namespace board_ai::wingspan {

namespace {

constexpr std::int8_t kMaxVoluntaryRerolls = 3;

inline std::size_t at(int i) { return static_cast<std::size_t>(i); }

inline int popcount5(int mask) noexcept {
  int c = 0;
  for (int i = 0; i < 5; ++i) c += (mask >> i) & 1;
  return c;
}

bool has_food_in_feeder(const WingspanState& st, FoodType f) noexcept {
  if (f < 0 || f >= kNumFoods) return false;
  if (st.has_feeder_die(static_cast<DieFace>(f))) return true;
  if ((f == kFoodInvertebrate || f == kFoodSeed) && st.has_feeder_die(kDieInvOrSeed)) return true;
  return false;
}

bool has_any_masked_food_in_feeder(const WingspanState& st, std::uint8_t mask) noexcept {
  for (int f = 0; f < kNumFoods; ++f) {
    if (((mask >> f) & 1u) != 0u && has_food_in_feeder(st, static_cast<FoodType>(f))) return true;
  }
  return false;
}

void append_feeder_die_actions(const WingspanState& st, std::uint8_t mask,
                               std::vector<ActionId>& out) {
  for (int f = 0; f < kNumFoods; ++f) {
    if (((mask >> f) & 1u) != 0u && st.has_feeder_die(static_cast<DieFace>(f))) {
      out.push_back(kActFeederDieBase + f);
    }
  }
  if (st.has_feeder_die(kDieInvOrSeed)) {
    if ((mask & (1u << kFoodInvertebrate)) != 0u) out.push_back(kActFeederInvOrSeedAsInv);
    if ((mask & (1u << kFoodSeed)) != 0u) out.push_back(kActFeederInvOrSeedAsSeed);
  }
}

// Exact O(1) satisfiability for remaining AND-cost (rem[0..4], wild_rem, sub_half) from avail[0..4].
bool can_satisfy_and_state(const std::array<std::int8_t, kNumFoods>& avail,
                           const std::array<std::int8_t, kNumFoods>& rem,
                           int wild_rem, int sub_half) noexcept {
  int s = 0;
  int tot_avail = 0;
  int max_match = 0;
  for (int i = 0; i < kNumFoods; ++i) {
    if (rem[at(i)] < 0 || avail[at(i)] < 0) return false;
    s += rem[at(i)];
    tot_avail += avail[at(i)];
    max_match += std::min<int>(rem[at(i)], avail[at(i)]);
  }
  if (wild_rem < 0 || sub_half < 0 || sub_half > 1) return false;
  if (sub_half > s) return false;
  if (sub_half == 0) {
    const int m = std::min(s, max_match);
    return tot_avail >= 2 * s + wild_rem - m;
  }
  // sub_half == 1: must pick a 2nd non-required token f2 (rem[f2] == 0) and a target slot g (rem[g] > 0).
  for (int f2 = 0; f2 < kNumFoods; ++f2) {
    if (rem[at(f2)] != 0 || avail[at(f2)] <= 0) continue;
    auto av2 = avail;
    av2[at(f2)]--;
    for (int g = 0; g < kNumFoods; ++g) {
      if (rem[at(g)] <= 0) continue;
      auto r2 = rem;
      r2[at(g)]--;
      if (can_satisfy_and_state(av2, r2, wild_rem, 0)) return true;
    }
  }
  return false;
}

bool exact_payment_meets(const BirdSpec& spec,
                         const std::array<std::int8_t, kNumFoods>& paid) noexcept {
  if (spec.is_or_cost) {
    int tot = 0;
    int match = 0;
    for (int i = 0; i < kNumFoods; ++i) {
      tot += paid[at(i)];
      if (spec.food_cost[at(i)] > 0) match += paid[at(i)];
    }
    return (tot == 1 && match == 1) || (tot == 2 && match == 0);
  }
  int extra = 0;
  int unfulfilled = 0;
  for (int i = 0; i < kNumFoods; ++i) {
    const int need = spec.food_cost[at(i)];
    const int m = std::min<int>(need, paid[at(i)]);
    unfulfilled += need - m;
    extra += paid[at(i)] - m;
  }
  return extra == 2 * unfulfilled + spec.wild_food_cost;
}

// Returns 0 = unaffordable, 1 = unique payment written to *unique_out, 2 = >=2 distinct payments.
int count_bird_food_payments_cap2(const std::array<std::int8_t, kNumFoods>& avail,
                                  const BirdSpec& spec,
                                  std::array<std::int8_t, kNumFoods>* unique_out) noexcept {
  if (spec.total_food_cost == 0 && !spec.is_or_cost) {
    if (unique_out) unique_out->fill(0);
    return 1;
  }
  int found = 0;
  std::array<std::int8_t, kNumFoods> cur{};
  const int max_tot = spec.is_or_cost ? 2 : (2 * (spec.total_food_cost - spec.wild_food_cost) + spec.wild_food_cost);
  const int min_tot = spec.is_or_cost ? 1 : spec.total_food_cost;
  auto dfs = [&](auto& self, int idx, int tot) -> void {
    if (found >= 2 || tot > max_tot) return;
    if (idx == kNumFoods) {
      if (tot >= min_tot && exact_payment_meets(spec, cur)) {
        if (found == 0 && unique_out) *unique_out = cur;
        ++found;
      }
      return;
    }
    const int hi = std::min<int>(avail[at(idx)], max_tot - tot);
    for (int k = 0; k <= hi && found < 2; ++k) {
      cur[at(idx)] = static_cast<std::int8_t>(k);
      self(self, idx + 1, tot + k);
    }
    cur[at(idx)] = 0;
  };
  dfs(dfs, 0, 0);
  return found;
}

int choose_sub_target_slot(const std::array<std::int8_t, kNumFoods>& av_after,
                           const std::array<std::int8_t, kNumFoods>& rem,
                           int wild_rem) noexcept {
  int fallback = -1;
  for (int g = 0; g < kNumFoods; ++g) {
    if (rem[at(g)] <= 0) continue;
    auto r2 = rem;
    r2[at(g)]--;
    if (can_satisfy_and_state(av_after, r2, wild_rem, 0)) {
      if (av_after[at(g)] < rem[at(g)]) return g;
      if (fallback < 0) fallback = g;
    }
  }
  return fallback;
}

bool is_legal_next_pay_food(const WingspanData& d, int p, int f) noexcept {
  if (f < 0 || f >= kNumFoods || d.food[at(p)][at(f)] <= 0) return false;
  if (d.pending_is_or_cost != 0) {
    if (d.pending_sub_half == 0) {
      if (d.pending_food_rem[at(f)] > 0) return true;
      int non_listed = 0;
      for (int g = 0; g < kNumFoods; ++g) {
        if (d.pending_food_rem[at(g)] == 0) non_listed += d.food[at(p)][at(g)];
      }
      return non_listed >= 2;
    }
    return d.pending_food_rem[at(f)] == 0;
  }
  auto av2 = d.food[at(p)];
  av2[at(f)]--;
  if (d.pending_sub_half != 0) {
    if (d.pending_food_rem[at(f)] != 0) return false;
    return choose_sub_target_slot(av2, d.pending_food_rem, d.pending_wild_rem) >= 0;
  }
  if (d.pending_food_rem[at(f)] > 0) {
    auto r2 = d.pending_food_rem;
    r2[at(f)]--;
    return can_satisfy_and_state(av2, r2, d.pending_wild_rem, 0);
  }
  if (d.pending_wild_rem > 0 &&
      can_satisfy_and_state(av2, d.pending_food_rem, d.pending_wild_rem - 1, 0)) {
    return true;
  }
  return can_satisfy_and_state(av2, d.pending_food_rem, d.pending_wild_rem, 1);
}

// Deducts 1 unit of food `f` and advances pending payment state; returns true iff payment is complete.
bool apply_next_pay_food(WingspanData& d, int p, int f) {
  d.food[at(p)][at(f)]--;
  if (d.pending_is_or_cost != 0) {
    if (d.pending_sub_half == 0 && d.pending_food_rem[at(f)] == 0) {
      d.pending_sub_half = 1;
      return false;
    }
    d.pending_food_rem.fill(0);
    d.pending_is_or_cost = 0;
    d.pending_sub_half = 0;
    return true;
  }
  const auto& av2 = d.food[at(p)];
  if (d.pending_sub_half != 0) {
    const int g = choose_sub_target_slot(av2, d.pending_food_rem, d.pending_wild_rem);
    if (g < 0) throw std::logic_error("wingspan: invalid 2-for-1 second food");
    d.pending_food_rem[at(g)]--;
    d.pending_sub_half = 0;
  } else if (d.pending_food_rem[at(f)] > 0) {
    d.pending_food_rem[at(f)]--;
  } else if (d.pending_wild_rem > 0 &&
             can_satisfy_and_state(av2, d.pending_food_rem, d.pending_wild_rem - 1, 0)) {
    d.pending_wild_rem--;
  } else {
    d.pending_sub_half = 1;
    return false;
  }
  int rem_sum = d.pending_wild_rem;
  for (int i = 0; i < kNumFoods; ++i) rem_sum += d.pending_food_rem[at(i)];
  return rem_sum == 0;
}

bool has_filtered_egg_room(const WingspanData& d, int p, NestType nest_filter, int exclude_slot,
                           std::uint16_t laid_slot_mask = 0) noexcept {
  for (int h = 0; h < kNumHabitats; ++h) {
    for (int c = 0; c < d.hab_count[at(p)][at(h)]; ++c) {
      const int slot = h * kMaxHabitatSlots + c;
      if (slot == exclude_slot) continue;
      if (((laid_slot_mask >> slot) & 1u) != 0u) continue;
      const int b = d.slot_bird[at(p)][at(h)][at(c)];
      if (b < 0) continue;
      if (d.slot_eggs[at(p)][at(h)][at(c)] >= kBirdSpecs[at(b)].egg_limit) continue;
      if (nest_filter != kNestNone && !NestMatches(kBirdSpecs[at(b)].nest, nest_filter)) continue;
      return true;
    }
  }
  return false;
}

bool has_egg_to_pay(const WingspanData& d, int p, int exclude_slot) noexcept {
  for (int h = 0; h < kNumHabitats; ++h) {
    for (int c = 0; c < d.hab_count[at(p)][at(h)]; ++c) {
      if (h * kMaxHabitatSlots + c == exclude_slot) continue;
      if (d.slot_eggs[at(p)][at(h)][at(c)] > 0) return true;
    }
  }
  return false;
}

bool any_card_to_draw(const WingspanData& d) noexcept {
  for (int i = 0; i < kTraySize; ++i) {
    if (d.tray_birds[at(i)] >= 0) return true;
  }
  return (d.bird_deck_size + d.bird_discard_size) > 0;
}

void add_bird_to_hand(WingspanData& d, int p, int bird_id) noexcept {
  if (bird_id >= 0 && bird_id < kNumBirds) {
    if (d.hand_has_bird[at(p)][at(bird_id)] != 1) {
      d.hand_has_bird[at(p)][at(bird_id)] = 1;
      d.hand_count[at(p)]++;
    }
  }
}

void add_public_bird_to_hand(WingspanData& d, int p, int bird_id) noexcept {
  if (bird_id >= 0 && bird_id < kNumBirds) {
    add_bird_to_hand(d, p, bird_id);
    if (d.hand_has_bird[at(p)][at(bird_id)] == 1) {
      d.hand_known_public[at(p)][at(bird_id)] = 1;
      d.hand_maybe_public[at(p)][at(bird_id)] = 0;
    }
  }
}

void remove_bird_from_hand(WingspanData& d, int p, int bird_id) {
  if (bird_id < 0 || bird_id >= kNumBirds || d.hand_has_bird[at(p)][at(bird_id)] != 1) {
    throw std::invalid_argument("wingspan: bird not in hand");
  }
  d.hand_has_bird[at(p)][at(bird_id)] = 0;
  d.hand_count[at(p)]--;
}

void remove_public_bird_from_hand(WingspanData& d, int p, int bird_id) {
  remove_bird_from_hand(d, p, bird_id);
  d.hand_known_public[at(p)][at(bird_id)] = 0;
  d.hand_maybe_public[at(p)][at(bird_id)] = 0;
  int known_cnt = 0;
  for (int b = 0; b < kNumBirds; ++b) {
    if (d.hand_known_public[at(p)][at(b)] == 1) ++known_cnt;
  }
  if (d.hand_count[at(p)] <= 0 || known_cnt >= d.hand_count[at(p)]) {
    if (d.hand_count[at(p)] <= 0) d.hand_known_public[at(p)].fill(0);
    d.hand_maybe_public[at(p)].fill(0);
  }
}

void remove_hidden_tucked_bird_from_hand(WingspanData& d, int p, int bird_id) {
  remove_bird_from_hand(d, p, bird_id);
  if (d.hand_count[at(p)] == 0) {
    for (int b = 0; b < kNumBirds; ++b) {
      if (d.hand_known_public[at(p)][at(b)] == 1) {
        d.bird_known_tucked[at(b)] = 1;
        d.hand_known_public[at(p)][at(b)] = 0;
      }
    }
    d.hand_maybe_public[at(p)].fill(0);
  } else {
    for (int b = 0; b < kNumBirds; ++b) {
      if (d.hand_known_public[at(p)][at(b)] == 1) {
        d.hand_maybe_public[at(p)][at(b)] = 1;
        d.hand_known_public[at(p)][at(b)] = 0;
      }
    }
  }
}

FoodType take_feeder_action_die(WingspanState& st, ActionId action, std::mt19937_64& rng) {
  FoodType gained = kFoodNone;
  DieFace face = kDieInvertebrate;
  if (action >= kActFeederDieBase && action < kActFeederDieBase + kNumFoods) {
    gained = static_cast<FoodType>(action - kActFeederDieBase);
    face = static_cast<DieFace>(gained);
  } else if (action == kActFeederInvOrSeedAsInv) {
    gained = kFoodInvertebrate;
    face = kDieInvOrSeed;
  } else if (action == kActFeederInvOrSeedAsSeed) {
    gained = kFoodSeed;
    face = kDieInvOrSeed;
  } else {
    throw std::invalid_argument("wingspan: invalid feeder die action");
  }
  if (!st.remove_feeder_die(face)) {
    throw std::invalid_argument("wingspan: requested die face not in feeder");
  }
  if (st.data.feeder_count <= 0) {
    st.roll_all_feeder_dice(rng);
  }
  return gained;
}

void credit_supply_food(WingspanData& d, int player, FoodType f, int amount) noexcept {
  if (f < 0 || f >= kNumFoods || amount <= 0) return;
  d.food[at(player)][at(f)] = static_cast<std::int8_t>(d.food[at(player)][at(f)] + amount);
  if (player == d.turn_owner && d.active_habitat == kHabForest) {
    d.turn_gained_food_mask |= static_cast<std::uint8_t>(1u << static_cast<int>(f));
  }
}

void pop_pink_front(WingspanData& d) noexcept {
  if (d.pink_q_len <= 0) return;
  for (int i = 0; i + 1 < d.pink_q_len; ++i) {
    d.pink_q_player[at(i)] = d.pink_q_player[at(i + 1)];
    d.pink_q_slot[at(i)] = d.pink_q_slot[at(i + 1)];
    d.pink_q_kind[at(i)] = d.pink_q_kind[at(i + 1)];
  }
  const int last = --d.pink_q_len;
  d.pink_q_player[at(last)] = -1;
  d.pink_q_slot[at(last)] = -1;
  d.pink_q_kind[at(last)] = 0;
}

void enqueue_pink_reactors(WingspanState& st, int rp, PowerKind kind_filter,
                           Habitat played_hab, std::uint8_t gained_food_mask) noexcept {
  auto& d = st.data;
  for (int h = 0; h < kNumHabitats; ++h) {
    for (int c = 0; c < d.hab_count[at(rp)][at(h)]; ++c) {
      if (d.pink_used[at(rp)][at(h)][at(c)] != 0) continue;
      const int b = d.slot_bird[at(rp)][at(h)][at(c)];
      if (b < 0) continue;
      const auto& sp = kBirdSpecs[at(b)];
      if (sp.power_color != kColorPink) continue;
      bool match = false;
      if (kind_filter == kPowerPinkPlayBirdGainFood) {
        if ((sp.power_kind == kPowerPinkPlayBirdGainFood || sp.power_kind == kPowerPinkPlayBirdTuck) &&
            sp.power_habitat == played_hab) {
          match = true;
        }
      } else if (sp.power_kind == kind_filter) {
        if (kind_filter == kPowerPinkGainFoodCache) {
          if (sp.power_food_a >= 0 && ((gained_food_mask >> sp.power_food_a) & 1u) != 0u) match = true;
        } else {
          match = true;
        }
      }
      if (match && d.pink_q_len < kMaxPinkQueue) {
        const int idx = d.pink_q_len++;
        d.pink_q_player[at(idx)] = static_cast<std::int8_t>(rp);
        d.pink_q_slot[at(idx)] = static_cast<std::int8_t>(h * kMaxHabitatSlots + c);
        d.pink_q_kind[at(idx)] = static_cast<std::int8_t>(sp.power_kind);
      }
    }
  }
}

void begin_end_of_turn(WingspanState& st, std::mt19937_64& rng);
void resume_continuation(WingspanState& st, std::mt19937_64& rng);
void step_brown_walk(WingspanState& st, std::mt19937_64& rng);
void start_bird_power(WingspanState& st, int p, int slot, int bird_id, std::mt19937_64& rng);

void advance_pink_queue(WingspanState& st, std::mt19937_64& rng) {
  auto& d = st.data;
  while (d.pink_q_len > 0) {
    const int rp = d.pink_q_player[0];
    const int rslot = d.pink_q_slot[0];
    const auto rkind = static_cast<PowerKind>(d.pink_q_kind[0]);
    const int rh = rslot / kMaxHabitatSlots;
    const int rc = rslot % kMaxHabitatSlots;
    const int rb = (rh >= 0 && rh < kNumHabitats && rc < d.hab_count[at(rp)][at(rh)])
                       ? d.slot_bird[at(rp)][at(rh)][at(rc)]
                       : -1;
    if (rb < 0 || d.pink_used[at(rp)][at(rh)][at(rc)] != 0) {
      pop_pink_front(d);
      continue;
    }
    const auto& sp = kBirdSpecs[at(rb)];
    if (rkind == kPowerPinkLayEggOnNest) {
      const int excl = sp.power_exclude_self ? rslot : -1;
      if (!has_filtered_egg_room(d, rp, sp.power_nest, excl)) {
        pop_pink_front(d);
        continue;
      }
      d.pending_nest_filter = sp.power_nest;
      d.pending_exclude_slot = static_cast<std::int8_t>(excl);
    } else if (rkind == kPowerPinkPlayBirdTuck) {
      if (d.hand_count[at(rp)] <= 0) {
        pop_pink_front(d);
        continue;
      }
    } else if (rkind == kPowerPinkPredatorFeeder) {
      if (d.feeder_count <= 0) st.roll_all_feeder_dice(rng);
      d.pending_can_reroll = kMaxVoluntaryRerolls;
    }
    d.phase = kPhasePinkResolve;
    d.current_player = static_cast<std::int8_t>(rp);
    d.acts_mask = {0, 0};
    d.acts_mask[at(rp)] = 1;
    d.active_slot = static_cast<std::int8_t>(rslot);
    d.active_spec_bird = static_cast<std::int16_t>(rb);
    st.update_public_vp();
    return;
  }
  d.current_player = d.turn_owner;
  d.acts_mask = {0, 0};
  d.acts_mask[at(d.turn_owner)] = 1;
  resume_continuation(st, rng);
}

void resume_after_active_power(WingspanState& st, std::mt19937_64& rng) {
  auto& d = st.data;
  d.current_player = d.turn_owner;
  d.acts_mask = {0, 0};
  d.acts_mask[at(d.turn_owner)] = 1;
  d.pending_second_actor = -1;
  d.pending_exclude_slot = -1;
  d.pending_laid_slot_mask = 0;
  d.pending_nest_filter = kNestNone;
  d.pending_sub_half = 0;
  if (d.pending_hab_filter != kHabNone) {
    const auto played_h = static_cast<Habitat>(d.pending_hab_filter);
    d.pending_hab_filter = kHabNone;
    enqueue_pink_reactors(st, 1 - d.turn_owner, kPowerPinkPlayBirdGainFood, played_h, 0);
  }
  if (d.pink_q_len > 0) {
    d.resume_point = (d.active_habitat != kHabNone) ? kResumeNextBrownCol : kResumeTurnEnd;
    advance_pink_queue(st, rng);
    return;
  }
  if (d.active_habitat != kHabNone) {
    d.brown_col--;
    step_brown_walk(st, rng);
    return;
  }
  begin_end_of_turn(st, rng);
}

void start_brown_walk(WingspanState& st, std::mt19937_64& rng) {
  auto& d = st.data;
  const int p = d.turn_owner;
  const int h = d.active_habitat;
  d.brown_col = static_cast<std::int8_t>(d.hab_count[at(p)][at(h)] - 1);
  step_brown_walk(st, rng);
}

void step_brown_walk(WingspanState& st, std::mt19937_64& rng) {
  auto& d = st.data;
  const int p = d.turn_owner;
  const int h = d.active_habitat;
  while (h >= 0 && h < kNumHabitats && d.brown_col >= 0) {
    const int c = d.brown_col;
    if (c >= d.hab_count[at(p)][at(h)]) {
      d.brown_col--;
      continue;
    }
    const int b = d.slot_bird[at(p)][at(h)][at(c)];
    if (b >= 0 && kBirdSpecs[at(b)].power_color == kColorBrown &&
        kBirdSpecs[at(b)].power_kind != kPowerNone) {
      start_bird_power(st, p, h * kMaxHabitatSlots + c, b, rng);
      return;
    }
    d.brown_col--;
  }
  const auto finished_hab = static_cast<Habitat>(h);
  d.active_habitat = kHabNone;
  d.brown_col = -1;
  d.active_slot = -1;
  d.active_spec_bird = -1;
  const int opp = 1 - p;
  if (finished_hab == kHabForest) {
    enqueue_pink_reactors(st, opp, kPowerPinkGainFoodCache, kHabNone, d.turn_gained_food_mask);
  } else if (finished_hab == kHabGrassland) {
    enqueue_pink_reactors(st, opp, kPowerPinkLayEggOnNest, kHabNone, 0);
  }
  if (d.pink_q_len > 0) {
    d.resume_point = kResumeTurnEnd;
    advance_pink_queue(st, rng);
    return;
  }
  begin_end_of_turn(st, rng);
}

void place_pending_bird(WingspanState& st, std::mt19937_64& rng) {
  auto& d = st.data;
  const int p = d.turn_owner;
  const int b = d.pending_bird;
  const int h = d.pending_hab;
  const int c = d.hab_count[at(p)][at(h)]++;
  d.slot_bird[at(p)][at(h)][at(c)] = static_cast<std::int16_t>(b);
  d.slot_eggs[at(p)][at(h)][at(c)] = 0;
  d.slot_cached[at(p)][at(h)][at(c)] = 0;
  d.slot_tucked[at(p)][at(h)][at(c)] = 0;
  d.pink_used[at(p)][at(h)][at(c)] = 0;
  d.pending_is_additional = 0;
  d.pending_forced_hab = kHabNone;

  const auto& sp = kBirdSpecs[at(b)];
  const bool has_white = (sp.power_color == kColorWhite && sp.power_kind != kPowerNone);
  const bool is_extra_play =
      has_white && (sp.power_kind == kPowerPlayAdditionalBird || sp.power_kind == kPowerPlayAdditionalBirdHere);
  if (has_white && !is_extra_play) {
    d.pending_hab_filter = static_cast<std::int8_t>(h);
    d.pending_bird = -1;
    d.pending_hab = kHabNone;
    start_bird_power(st, p, h * kMaxHabitatSlots + c, b, rng);
    return;
  }

  enqueue_pink_reactors(st, 1 - p, kPowerPinkPlayBirdGainFood, static_cast<Habitat>(h), 0);
  if (is_extra_play) {
    d.resume_point = kResumeAfterPlayOnPlay;
  } else {
    d.pending_bird = -1;
    d.pending_hab = kHabNone;
    d.resume_point = kResumeTurnEnd;
  }
  if (d.pink_q_len > 0) {
    advance_pink_queue(st, rng);
    return;
  }
  resume_continuation(st, rng);
}

void begin_play_egg_cost_or_place(WingspanState& st, std::mt19937_64& rng) {
  auto& d = st.data;
  const int p = d.turn_owner;
  const int col = d.hab_count[at(p)][at(d.pending_hab)];
  const int egg_cost = kPlayBirdEggCost[at(col)];
  if (egg_cost <= 0) {
    place_pending_bird(st, rng);
    return;
  }
  d.pending_count = static_cast<std::int8_t>(egg_cost);
  d.phase = kPhasePlayPayEggs;
  st.update_public_vp();
}

void begin_play_bird_chosen_hab(WingspanState& st, std::mt19937_64& rng) {
  auto& d = st.data;
  const int p = d.turn_owner;
  const auto& spec = kBirdSpecs[at(d.pending_bird)];
  std::array<std::int8_t, kNumFoods> unique_paid{};
  const int n_pay = count_bird_food_payments_cap2(d.food[at(p)], spec, &unique_paid);
  if (n_pay <= 0) throw std::logic_error("wingspan: unaffordable chosen bird play");
  if (n_pay == 1) {
    for (int f = 0; f < kNumFoods; ++f) {
      d.food[at(p)][at(f)] = static_cast<std::int8_t>(d.food[at(p)][at(f)] - unique_paid[at(f)]);
    }
    begin_play_egg_cost_or_place(st, rng);
    return;
  }
  d.pending_food_rem = spec.food_cost;
  d.pending_wild_rem = spec.wild_food_cost;
  d.pending_is_or_cost = spec.is_or_cost ? 1 : 0;
  d.pending_sub_half = 0;
  d.phase = kPhasePlayPayFood;
  st.update_public_vp();
}

void begin_play_bird_pick(WingspanState& st, int bird_id, Habitat forced_hab,
                          bool is_additional, std::mt19937_64& rng) {
  auto& d = st.data;
  const int p = d.turn_owner;
  remove_public_bird_from_hand(d, p, bird_id);
  d.pending_bird = static_cast<std::int16_t>(bird_id);
  d.pending_forced_hab = forced_hab;
  d.pending_is_additional = is_additional ? 1 : 0;

  std::array<Habitat, kNumHabitats> legal_habs{};
  int nh = 0;
  for (int h = 0; h < kNumHabitats; ++h) {
    const auto hab = static_cast<Habitat>(h);
    if (forced_hab != kHabNone && hab != forced_hab) continue;
    if (can_play_bird_in_hab(st, p, bird_id, hab)) {
      legal_habs[at(nh++)] = hab;
    }
  }
  if (nh <= 0) throw std::logic_error("wingspan: no legal habitat for chosen bird");
  if (nh == 1) {
    d.pending_hab = legal_habs[0];
    begin_play_bird_chosen_hab(st, rng);
    return;
  }
  d.pending_hab = kHabNone;
  d.phase = kPhasePlayChooseHabitat;
  st.update_public_vp();
}

void reset_player_pink_used(WingspanData& d, int p) noexcept {
  for (int h = 0; h < kNumHabitats; ++h) {
    d.pink_used[at(p)][at(h)].fill(0);
  }
}

void resume_continuation(WingspanState& st, std::mt19937_64& rng) {
  auto& d = st.data;
  switch (static_cast<ResumePoint>(d.resume_point)) {
    case kResumeTurnEnd:
      begin_end_of_turn(st, rng);
      return;
    case kResumeAfterPlayOnPlay: {
      const int p = d.turn_owner;
      const int b = d.pending_bird;
      const int h = d.pending_hab;
      d.pending_bird = -1;
      d.pending_hab = kHabNone;
      if (b >= 0 && h >= 0 && h < kNumHabitats &&
          kBirdSpecs[at(b)].power_color == kColorWhite &&
          kBirdSpecs[at(b)].power_kind != kPowerNone) {
        const int c = d.hab_count[at(p)][at(h)] - 1;
        start_bird_power(st, p, h * kMaxHabitatSlots + c, b, rng);
        return;
      }
      begin_end_of_turn(st, rng);
      return;
    }
    case kResumeHabitatChainStart:
      start_brown_walk(st, rng);
      return;
    case kResumeNextBrownCol:
      d.brown_col--;
      step_brown_walk(st, rng);
      return;
    case kResumeAfterPowerFollowup:
      resume_after_active_power(st, rng);
      return;
  }
  begin_end_of_turn(st, rng);
}

void begin_end_of_turn(WingspanState& st, std::mt19937_64& rng) {
  auto& d = st.data;
  if (d.pending_eot_discards > 0 && d.hand_count[at(d.turn_owner)] > 0) {
    d.phase = kPhaseDiscardHand;
    d.current_player = d.turn_owner;
    d.acts_mask = {0, 0};
    d.acts_mask[at(d.turn_owner)] = 1;
    st.update_public_vp();
    return;
  }
  d.pending_eot_discards = 0;
  d.active_habitat = kHabNone;
  d.brown_col = -1;
  d.active_slot = -1;
  d.active_spec_bird = -1;
  d.pending_bird = -1;
  d.pending_hab = kHabNone;
  d.pending_forced_hab = kHabNone;
  d.pending_is_additional = 0;
  d.pending_trade = 0;
  d.pending_count = 0;
  d.pending_cache_dest = 0;
  d.pending_food_mask = 0;
  d.pending_can_reroll = 0;
  d.pending_nest_filter = kNestNone;
  d.pending_hab_filter = kHabNone;
  d.pending_exclude_slot = -1;
  d.pending_laid_slot_mask = 0;
  d.pending_second_actor = -1;
  d.pending_food_rem.fill(0);
  d.pending_wild_rem = 0;
  d.pending_is_or_cost = 0;
  d.pending_sub_half = 0;
  d.turn_gained_food_mask = 0;
  d.resume_point = kResumeTurnEnd;

  st.refill_tray(rng);
  const int prev_p = d.turn_owner;
  if (d.cubes_left[at(prev_p)] > 0) d.cubes_left[at(prev_p)]--;
  const int next_p = 1 - prev_p;
  const int start_p = (d.cubes_left[at(next_p)] > 0)
                          ? next_p
                          : ((d.cubes_left[at(prev_p)] > 0) ? prev_p : -1);
  if (start_p >= 0) {
    reset_player_pink_used(d, start_p);
    d.turn_owner = static_cast<std::int8_t>(start_p);
    d.current_player = static_cast<std::int8_t>(start_p);
    d.acts_mask = {0, 0};
    d.acts_mask[at(start_p)] = 1;
    d.phase = kPhaseMainTurn;
    st.update_public_vp();
    return;
  }

  const int r = d.round;
  const int gid = d.round_goals[at(r)];
  const auto [pts0, pts1] = ScoreGoal2P(
      d.goal_board_type, r, gid, st.eval_goal_progress(0, gid), st.eval_goal_progress(1, gid));
  d.round_goal_pts[0][at(r)] = static_cast<std::int8_t>(pts0);
  d.round_goal_pts[1][at(r)] = static_cast<std::int8_t>(pts1);
  if (r + 1 >= kNumRounds) {
    d.round = kNumRounds;
    d.phase = kPhaseMainTurn;
    st.finalize_game_scores();
    return;
  }
  st.discard_and_refill_tray(rng);
  d.round = static_cast<std::int8_t>(r + 1);
  d.first_player = static_cast<std::int8_t>(1 - d.first_player);
  const auto cubes = static_cast<std::int8_t>(kTurnsPerRound[at(d.round)]);
  d.cubes_left = {cubes, cubes};
  reset_player_pink_used(d, d.first_player);
  d.turn_owner = d.first_player;
  d.current_player = d.first_player;
  d.acts_mask = {0, 0};
  d.acts_mask[at(d.first_player)] = 1;
  d.phase = kPhaseMainTurn;
  st.update_public_vp();
}

bool is_repeatable_slot(const WingspanData& d, int p, int hab, int col, int self_col,
                        bool predator_only) noexcept {
  if (col == self_col || col < 0 || col >= d.hab_count[at(p)][at(hab)]) return false;
  const int b = d.slot_bird[at(p)][at(hab)][at(col)];
  if (b < 0) return false;
  const auto& sp = kBirdSpecs[at(b)];
  if (predator_only) {
    return sp.is_predator &&
           (sp.power_kind == kPowerPredatorHunt || sp.power_kind == kPowerRollNotInFeederCache);
  }
  return sp.power_color == kColorBrown && sp.power_kind != kPowerNone &&
         sp.power_kind != kPowerRepeatBrownPower && sp.power_kind != kPowerRepeatPredatorPower;
}

void start_bird_power(WingspanState& st, int p, int slot, int bird_id, std::mt19937_64& rng) {
  auto& d = st.data;
  d.active_slot = static_cast<std::int8_t>(slot);
  d.active_spec_bird = static_cast<std::int16_t>(bird_id);
  d.current_player = static_cast<std::int8_t>(p);
  d.acts_mask = {0, 0};
  d.acts_mask[at(p)] = 1;
  const int h = slot / kMaxHabitatSlots;
  const int c = slot % kMaxHabitatSlots;
  const auto& sp = kBirdSpecs[at(bird_id)];

  switch (sp.power_kind) {
    case kPowerNone:
    case kPowerPinkLayEggOnNest:
    case kPowerPinkPredatorFeeder:
    case kPowerPinkPlayBirdGainFood:
    case kPowerPinkPlayBirdTuck:
    case kPowerPinkGainFoodCache:
    case kNumPowerKinds:
      resume_after_active_power(st, rng);
      return;

    case kPowerGainFoodSupply:
    case kPowerCacheFoodSupply:
    case kPowerAllPlayersGainFood:
    case kPowerEachPlayerGainsDieChooseOrder:
      d.phase = kPhasePowerConfirm;
      st.update_public_vp();
      return;

    case kPowerGainFoodFeeder:
    case kPowerGainFoodFeederChoice:
    case kPowerGainFoodFeederMayCache:
    case kPowerGainDieAny: {
      if (d.feeder_count <= 0) st.roll_all_feeder_dice(rng);
      std::uint8_t mask = 0x1Fu;
      if (sp.power_kind == kPowerGainFoodFeederChoice) {
        mask = static_cast<std::uint8_t>((1u << sp.power_food_a) | (1u << sp.power_food_b));
      } else if (sp.power_kind != kPowerGainDieAny) {
        mask = static_cast<std::uint8_t>(1u << sp.power_food_a);
      }
      if (!has_any_masked_food_in_feeder(st, mask) && !st.can_reroll_feeder()) {
        resume_after_active_power(st, rng);
        return;
      }
      d.pending_food_mask = mask;
      d.pending_count = std::max<std::int8_t>(1, sp.power_amount);
      d.pending_cache_dest = (sp.power_kind == kPowerGainFoodFeederMayCache) ? 2 : 0;
      d.pending_can_reroll = kMaxVoluntaryRerolls;
      d.pending_second_actor = -1;
      d.phase = kPhasePowerGainFeederDie;
      st.update_public_vp();
      return;
    }

    case kPowerRollNotInFeederCache:
      if (kNumFeederDice - d.feeder_count <= 0) {
        resume_after_active_power(st, rng);
        return;
      }
      d.phase = kPhasePowerConfirm;
      st.update_public_vp();
      return;

    case kPowerPredatorHunt:
    case kPowerAllPlayersDraw:
    case kPowerDrawNPlusOneDraft:
      if ((d.bird_deck_size + d.bird_discard_size) <= 0) {
        resume_after_active_power(st, rng);
        return;
      }
      d.phase = kPhasePowerConfirm;
      st.update_public_vp();
      return;

    case kPowerLayEggOnThis: {
      const int sb = d.slot_bird[at(p)][at(h)][at(c)];
      if (sb < 0 || d.slot_eggs[at(p)][at(h)][at(c)] >= kBirdSpecs[at(sb)].egg_limit) {
        resume_after_active_power(st, rng);
        return;
      }
      d.phase = kPhasePowerConfirm;
      st.update_public_vp();
      return;
    }

    case kPowerLayEggAny:
      if (!has_filtered_egg_room(d, p, kNestNone, -1)) {
        resume_after_active_power(st, rng);
        return;
      }
      d.pending_count = std::max<std::int8_t>(1, sp.power_amount);
      d.pending_nest_filter = kNestNone;
      d.pending_exclude_slot = -1;
      d.pending_laid_slot_mask = 0;
      d.pending_second_actor = -1;
      d.phase = kPhasePowerLayEggs;
      st.update_public_vp();
      return;

    case kPowerAllPlayersLayEggOnNest:
      if (!has_filtered_egg_room(d, p, sp.power_nest, -1) &&
          !has_filtered_egg_room(d, 1 - p, sp.power_nest, -1)) {
        resume_after_active_power(st, rng);
        return;
      }
      d.phase = kPhasePowerConfirm;
      st.update_public_vp();
      return;

    case kPowerDrawCards:
      if (!any_card_to_draw(d)) {
        resume_after_active_power(st, rng);
        return;
      }
      d.pending_count = std::max<std::int8_t>(1, sp.power_amount);
      d.pending_second_actor = -1;
      d.resume_point = kResumeAfterPowerFollowup;
      d.phase = kPhaseDrawCards;
      st.update_public_vp();
      return;

    case kPowerDrawCardsThenDiscardEot:
      if (!any_card_to_draw(d)) {
        resume_after_active_power(st, rng);
        return;
      }
      d.phase = kPhasePowerConfirm;
      st.update_public_vp();
      return;

    case kPowerFewestForestGainsDie: {
      const int c_me = d.hab_count[at(p)][kHabForest];
      const int c_opp = d.hab_count[at(1 - p)][kHabForest];
      if (c_me > c_opp) {
        resume_after_active_power(st, rng);
        return;
      }
      if (c_me == c_opp) {
        d.phase = kPhasePowerConfirm;
        st.update_public_vp();
        return;
      }
      if (d.feeder_count <= 0) st.roll_all_feeder_dice(rng);
      d.pending_food_mask = 0x1Fu;
      d.pending_count = 1;
      d.pending_cache_dest = 0;
      d.pending_can_reroll = kMaxVoluntaryRerolls;
      d.pending_second_actor = -1;
      d.phase = kPhasePowerGainFeederDie;
      st.update_public_vp();
      return;
    }

    case kPowerFewestWetlandDrawsCard: {
      const int c_me = d.hab_count[at(p)][kHabWetland];
      const int c_opp = d.hab_count[at(1 - p)][kHabWetland];
      if (c_me > c_opp || !any_card_to_draw(d)) {
        resume_after_active_power(st, rng);
        return;
      }
      if (c_me == c_opp) {
        d.phase = kPhasePowerConfirm;
        st.update_public_vp();
        return;
      }
      d.pending_count = 1;
      d.pending_second_actor = -1;
      d.resume_point = kResumeAfterPowerFollowup;
      d.phase = kPhaseDrawCards;
      st.update_public_vp();
      return;
    }

    case kPowerDiscardEggForWild:
      if (!has_egg_to_pay(d, p, slot)) {
        resume_after_active_power(st, rng);
        return;
      }
      d.pending_exclude_slot = static_cast<std::int8_t>(slot);
      d.phase = kPhasePowerPayEgg;
      st.update_public_vp();
      return;

    case kPowerDiscardEggForCards:
      if (!has_egg_to_pay(d, p, -1) || !any_card_to_draw(d)) {
        resume_after_active_power(st, rng);
        return;
      }
      d.pending_exclude_slot = -1;
      d.phase = kPhasePowerPayEgg;
      st.update_public_vp();
      return;

    case kPowerTradeWildFood:
      if (st.total_food_supply(p) <= 0) {
        resume_after_active_power(st, rng);
        return;
      }
      d.pending_food_mask = 0x1Fu;
      d.phase = kPhasePowerPayFood;
      st.update_public_vp();
      return;

    case kPowerTuckFromDeckPaid:
      if (sp.power_food_a < 0 || d.food[at(p)][at(sp.power_food_a)] <= 0 ||
          (d.bird_deck_size + d.bird_discard_size) <= 0) {
        resume_after_active_power(st, rng);
        return;
      }
      d.pending_food_mask = static_cast<std::uint8_t>(1u << sp.power_food_a);
      d.phase = kPhasePowerPayFood;
      st.update_public_vp();
      return;

    case kPowerTuckFromHandThenDraw:
    case kPowerTuckFromHandThenLayOnThis:
    case kPowerTuckFromHandThenLayAny:
    case kPowerTuckFromHandThenGainFoodSupply:
    case kPowerTuckFromHandThenGainFoodChoice:
      if (d.hand_count[at(p)] <= 0) {
        resume_after_active_power(st, rng);
        return;
      }
      d.phase = kPhasePowerTuckFromHand;
      st.update_public_vp();
      return;

    case kPowerMoveBirdIfRightmost: {
      if (c != d.hab_count[at(p)][at(h)] - 1) {
        resume_after_active_power(st, rng);
        return;
      }
      bool any_dst = false;
      for (int h2 = 0; h2 < kNumHabitats; ++h2) {
        if (h2 != h && sp.CanLiveIn(static_cast<Habitat>(h2)) &&
            d.hab_count[at(p)][at(h2)] < kMaxHabitatSlots) {
          any_dst = true;
          break;
        }
      }
      if (!any_dst) {
        resume_after_active_power(st, rng);
        return;
      }
      d.phase = kPhasePowerMoveHabitat;
      st.update_public_vp();
      return;
    }

    case kPowerRepeatBrownPower:
    case kPowerRepeatPredatorPower: {
      const bool pred_only = (sp.power_kind == kPowerRepeatPredatorPower);
      bool any_rep = false;
      for (int c2 = 0; c2 < d.hab_count[at(p)][at(h)]; ++c2) {
        if (is_repeatable_slot(d, p, h, c2, c, pred_only)) {
          any_rep = true;
          break;
        }
      }
      if (!any_rep) {
        resume_after_active_power(st, rng);
        return;
      }
      d.phase = kPhasePowerChooseRepeatTarget;
      st.update_public_vp();
      return;
    }

    case kPowerDrawBonusKeep:
      if ((d.bonus_deck_size + d.bonus_discard_size) <= 0) {
        resume_after_active_power(st, rng);
        return;
      }
      d.phase = kPhasePowerConfirm;
      st.update_public_vp();
      return;

    case kPowerDrawFromTrayAll: {
      bool any_tray = false;
      for (int i = 0; i < kTraySize; ++i) {
        if (d.tray_birds[at(i)] >= 0) any_tray = true;
      }
      if (!any_tray) {
        resume_after_active_power(st, rng);
        return;
      }
      d.phase = kPhasePowerConfirm;
      st.update_public_vp();
      return;
    }

    case kPowerGainAllFoodFeeder:
      if (d.feeder_count <= 0) st.roll_all_feeder_dice(rng);
      if (!has_food_in_feeder(st, sp.power_food_a) && !st.can_reroll_feeder()) {
        resume_after_active_power(st, rng);
        return;
      }
      d.pending_can_reroll = kMaxVoluntaryRerolls;
      d.phase = kPhasePowerConfirm;
      st.update_public_vp();
      return;

    case kPowerLayEggAllNest:
      if (!has_filtered_egg_room(d, p, sp.power_nest, -1)) {
        resume_after_active_power(st, rng);
        return;
      }
      d.phase = kPhasePowerConfirm;
      st.update_public_vp();
      return;

    case kPowerPlayAdditionalBird:
    case kPowerPlayAdditionalBirdHere: {
      const Habitat forced = (sp.power_kind == kPowerPlayAdditionalBirdHere)
                                 ? static_cast<Habitat>(h)
                                 : sp.power_habitat;
      bool any_play = false;
      for (int b2 = 0; b2 < kNumBirds; ++b2) {
        if (d.hand_has_bird[at(p)][at(b2)] == 1 && can_play_bird_anywhere(st, p, b2, forced)) {
          any_play = true;
          break;
        }
      }
      if (!any_play) {
        resume_after_active_power(st, rng);
        return;
      }
      d.pending_forced_hab = forced;
      d.pending_is_additional = 1;
      d.phase = kPhasePowerPlayAdditionalBird;
      st.update_public_vp();
      return;
    }
  }
  resume_after_active_power(st, rng);
}

}  // namespace

bool can_afford_bird_food(const WingspanData& d, int player, int bird_id) noexcept {
  if (bird_id < 0 || bird_id >= kNumBirds) return false;
  const auto& sp = kBirdSpecs[at(bird_id)];
  if (sp.is_or_cost) {
    int non_listed = 0;
    for (int f = 0; f < kNumFoods; ++f) {
      if (sp.food_cost[at(f)] > 0) {
        if (d.food[at(player)][at(f)] >= 1) return true;
      } else {
        non_listed += d.food[at(player)][at(f)];
      }
    }
    return non_listed >= 2;
  }
  return can_satisfy_and_state(d.food[at(player)], sp.food_cost, sp.wild_food_cost, 0);
}

bool can_play_bird_in_hab(const WingspanState& st, int player, int bird_id, Habitat hab) noexcept {
  if (bird_id < 0 || bird_id >= kNumBirds || hab < kHabForest || hab > kHabWetland) return false;
  if (!kBirdSpecs[at(bird_id)].CanLiveIn(hab)) return false;
  const int col = st.data.hab_count[at(player)][at(hab)];
  if (col >= kMaxHabitatSlots) return false;
  if (st.total_eggs_on_board(player) < kPlayBirdEggCost[at(col)]) return false;
  return can_afford_bird_food(st.data, player, bird_id);
}

bool can_play_bird_anywhere(const WingspanState& st, int player, int bird_id,
                            Habitat forced_hab) noexcept {
  if (!can_afford_bird_food(st.data, player, bird_id)) return false;
  const int eggs = st.total_eggs_on_board(player);
  for (int h = 0; h < kNumHabitats; ++h) {
    const auto hab = static_cast<Habitat>(h);
    if (forced_hab != kHabNone && hab != forced_hab) continue;
    if (!kBirdSpecs[at(bird_id)].CanLiveIn(hab)) continue;
    const int col = st.data.hab_count[at(player)][at(h)];
    if (col < kMaxHabitatSlots && eggs >= kPlayBirdEggCost[at(col)]) return true;
  }
  return false;
}

std::vector<ActionId> WingspanRules::legal_actions(const IGameState& state) const {
  const auto& st = checked_cast<WingspanState>(state);
  const auto& d = st.data;
  std::vector<ActionId> out;
  if (d.terminal) return out;
  const int p = st.current_player();

  switch (static_cast<Phase>(d.phase)) {
    case kPhaseSetup: {
      if (d.pending_commits[at(p)][0] == 0) {
        int max_mask = 0;
        for (int i = 0; i < kStartDealBirds; ++i) {
          const int b = d.setup_dealt_birds[at(p)][at(i)];
          if (b >= 0 || b == WingspanState::kPlaceholderInt16) max_mask |= (1 << i);
        }
        for (int m = 0; m < kNumSetupMasks; ++m) {
          if ((m & ~max_mask) == 0) out.push_back(kActSetupMaskBase + m);
        }
      } else if (d.pending_commits[at(p)][1] == 0) {
        const int bmask = d.pending_commits[at(p)][0] - 1;
        const int req_food = kStartKeepResourcesTotal - popcount5(bmask);
        for (int fm = 0; fm < kNumSetupMasks; ++fm) {
          if (popcount5(fm) == req_food) out.push_back(kActSetupMaskBase + fm);
        }
      } else {
        if (d.setup_dealt_bonuses[at(p)][0] == WingspanState::kPlaceholderInt8) {
          for (int bn = 0; bn < kNumBonuses; ++bn) {
            if (d.is_bonus_enabled(bn)) out.push_back(kActBonusBase + bn);
          }
        } else {
          for (int i = 0; i < kStartDealBonuses; ++i) {
            const int bn = d.setup_dealt_bonuses[at(p)][at(i)];
            if (bn >= 0 && std::find(out.begin(), out.end(), kActBonusBase + bn) == out.end()) {
              out.push_back(kActBonusBase + bn);
            }
          }
        }
      }
      return out;
    }

    case kPhaseMainTurn: {
      for (int b = 0; b < kNumBirds; ++b) {
        if (d.hand_has_bird[at(p)][at(b)] == 1 && can_play_bird_anywhere(st, p, b, kHabNone)) {
          out.push_back(kActBirdBase + b);
        }
      }
      for (int h = 0; h < kNumHabitats; ++h) out.push_back(kActHabBase + h);
      if (kForestCardToFoodTrade[at(d.hab_count[at(p)][0])] && d.hand_count[at(p)] >= 1) {
        out.push_back(kActHabTradeBase + 0);
      }
      if (kGrasslandFoodToEggTrade[at(d.hab_count[at(p)][1])] && st.total_food_supply(p) >= 1) {
        out.push_back(kActHabTradeBase + 1);
      }
      if (kWetlandEggToCardTrade[at(d.hab_count[at(p)][2])] && st.total_eggs_on_board(p) >= 1) {
        out.push_back(kActHabTradeBase + 2);
      }
      return out;
    }

    case kPhasePlayChooseHabitat:
      for (int h = 0; h < kNumHabitats; ++h) {
        const auto hab = static_cast<Habitat>(h);
        if ((d.pending_forced_hab == kHabNone || hab == d.pending_forced_hab) &&
            can_play_bird_in_hab(st, p, d.pending_bird, hab)) {
          out.push_back(kActHabBase + h);
        }
      }
      return out;

    case kPhasePlayPayFood:
      for (int f = 0; f < kNumFoods; ++f) {
        if (is_legal_next_pay_food(d, p, f)) out.push_back(kActPayFoodBase + f);
      }
      return out;

    case kPhasePlayPayEggs:
    case kPhaseTradePayEgg:
      for (int h = 0; h < kNumHabitats; ++h) {
        for (int c = 0; c < d.hab_count[at(p)][at(h)]; ++c) {
          if (d.slot_eggs[at(p)][at(h)][at(c)] > 0) {
            out.push_back(kActSlotBase + h * kMaxHabitatSlots + c);
          }
        }
      }
      return out;

    case kPhaseTradeDiscardCard:
    case kPhaseDiscardHand:
      for (int b = 0; b < kNumBirds; ++b) {
        if (d.hand_has_bird[at(p)][at(b)] == 1) out.push_back(kActBirdBase + b);
      }
      return out;

    case kPhaseGainFeederDie:
      append_feeder_die_actions(st, 0x1Fu, out);
      if (st.can_reroll_feeder() && d.pending_can_reroll > 0) out.push_back(kActRerollFeeder);
      return out;

    case kPhaseTradePayFood:
      for (int f = 0; f < kNumFoods; ++f) {
        if (d.food[at(p)][at(f)] > 0) out.push_back(kActPayFoodBase + f);
      }
      return out;

    case kPhaseLayEggs:
      for (int h = 0; h < kNumHabitats; ++h) {
        for (int c = 0; c < d.hab_count[at(p)][at(h)]; ++c) {
          const int b = d.slot_bird[at(p)][at(h)][at(c)];
          if (b >= 0 && d.slot_eggs[at(p)][at(h)][at(c)] < kBirdSpecs[at(b)].egg_limit) {
            out.push_back(kActSlotBase + h * kMaxHabitatSlots + c);
          }
        }
      }
      return out;

    case kPhaseDrawCards:
      for (int i = 0; i < kTraySize; ++i) {
        if (d.tray_birds[at(i)] >= 0) out.push_back(kActTrayBase + i);
      }
      if ((d.bird_deck_size + d.bird_discard_size) > 0) out.push_back(kActDrawDeck);
      if (d.resume_point == kResumeAfterPowerFollowup && d.pending_second_actor < 0) {
        out.push_back(kActSkipOptional);
      }
      return out;

    case kPhasePowerConfirm: {
      if (d.active_spec_bird >= 0 &&
          kBirdSpecs[at(d.active_spec_bird)].power_kind == kPowerEachPlayerGainsDieChooseOrder &&
          d.pending_sub_half != 0) {
        out.push_back(kActSetupMaskBase + 0);
        out.push_back(kActSetupMaskBase + 1);
        return out;
      }
      if (d.active_spec_bird >= 0 &&
          kBirdSpecs[at(d.active_spec_bird)].power_kind == kPowerGainAllFoodFeeder) {
        if (has_food_in_feeder(st, kBirdSpecs[at(d.active_spec_bird)].power_food_a)) {
          out.push_back(kActConfirm);
        }
        if (st.can_reroll_feeder() && d.pending_can_reroll > 0) out.push_back(kActRerollFeeder);
        out.push_back(kActSkipOptional);
      } else {
        out.push_back(kActConfirm);
        out.push_back(kActSkipOptional);
      }
      return out;
    }

    case kPhasePowerChooseSupplyFood:
      for (int f = 0; f < kNumFoods; ++f) {
        if (((d.pending_food_mask >> f) & 1u) != 0u) out.push_back(kActGainFoodBase + f);
      }
      return out;

    case kPhasePowerGainFeederDie:
      append_feeder_die_actions(st, d.pending_food_mask, out);
      if (st.can_reroll_feeder() && d.pending_can_reroll > 0) out.push_back(kActRerollFeeder);
      if (d.pending_second_actor < 0) out.push_back(kActSkipOptional);
      return out;

    case kPhasePowerMayCache:
      out.push_back(kActConfirm);
      out.push_back(kActSkipOptional);
      return out;

    case kPhasePowerLayEggs: {
      const auto nf = static_cast<NestType>(d.pending_nest_filter);
      for (int h = 0; h < kNumHabitats; ++h) {
        for (int c = 0; c < d.hab_count[at(p)][at(h)]; ++c) {
          const int slot = h * kMaxHabitatSlots + c;
          if (slot == d.pending_exclude_slot) continue;
          if (((d.pending_laid_slot_mask >> slot) & 1u) != 0u) continue;
          const int b = d.slot_bird[at(p)][at(h)][at(c)];
          if (b >= 0 && d.slot_eggs[at(p)][at(h)][at(c)] < kBirdSpecs[at(b)].egg_limit &&
              (nf == kNestNone || NestMatches(kBirdSpecs[at(b)].nest, nf))) {
            out.push_back(kActSlotBase + slot);
          }
        }
      }
      out.push_back(kActSkipOptional);
      return out;
    }

    case kPhasePowerPayEgg:
      for (int h = 0; h < kNumHabitats; ++h) {
        for (int c = 0; c < d.hab_count[at(p)][at(h)]; ++c) {
          const int slot = h * kMaxHabitatSlots + c;
          if (slot != d.pending_exclude_slot && d.slot_eggs[at(p)][at(h)][at(c)] > 0) {
            out.push_back(kActSlotBase + slot);
          }
        }
      }
      out.push_back(kActSkipOptional);
      return out;

    case kPhasePowerPayFood:
      for (int f = 0; f < kNumFoods; ++f) {
        if (((d.pending_food_mask >> f) & 1u) != 0u && d.food[at(p)][at(f)] > 0) {
          out.push_back(kActPayFoodBase + f);
        }
      }
      out.push_back(kActSkipOptional);
      return out;

    case kPhasePowerTuckFromHand:
      for (int b = 0; b < kNumBirds; ++b) {
        if (d.hand_has_bird[at(p)][at(b)] == 1) out.push_back(kActBirdBase + b);
      }
      out.push_back(kActSkipOptional);
      return out;

    case kPhasePowerMoveHabitat: {
      const int h = (d.active_slot >= 0) ? (d.active_slot / kMaxHabitatSlots) : 0;
      if (d.active_spec_bird >= 0 && d.active_spec_bird < kNumBirds) {
        const auto& sp = kBirdSpecs[at(d.active_spec_bird)];
        for (int h2 = 0; h2 < kNumHabitats; ++h2) {
          if (h2 != h && sp.CanLiveIn(static_cast<Habitat>(h2)) &&
              d.hab_count[at(p)][at(h2)] < kMaxHabitatSlots) {
            out.push_back(kActHabBase + h2);
          }
        }
      }
      out.push_back(kActSkipOptional);
      return out;
    }

    case kPhasePowerChooseRepeatTarget: {
      const int h = (d.active_slot >= 0) ? (d.active_slot / kMaxHabitatSlots) : 0;
      const int c = (d.active_slot >= 0) ? (d.active_slot % kMaxHabitatSlots) : 0;
      const bool pred_only = (d.active_spec_bird >= 0 && d.active_spec_bird < kNumBirds &&
                              kBirdSpecs[at(d.active_spec_bird)].power_kind == kPowerRepeatPredatorPower);
      for (int c2 = 0; c2 < d.hab_count[at(p)][at(h)]; ++c2) {
        if (is_repeatable_slot(d, p, h, c2, c, pred_only)) {
          out.push_back(kActSlotBase + h * kMaxHabitatSlots + c2);
        }
      }
      out.push_back(kActSkipOptional);
      return out;
    }

    case kPhasePowerChooseBonus:
      if (d.pending_bonus_choices[at(p)][0] == WingspanState::kPlaceholderInt8) {
        for (int bn = 0; bn < kNumBonuses; ++bn) {
          if (d.is_bonus_enabled(bn)) out.push_back(kActBonusBase + bn);
        }
      } else {
        for (int i = 0; i < kMaxBonusDrawChoices; ++i) {
          const int bn = d.pending_bonus_choices[at(p)][at(i)];
          if (bn >= 0 && std::find(out.begin(), out.end(), kActBonusBase + bn) == out.end()) {
            out.push_back(kActBonusBase + bn);
          }
        }
      }
      return out;

    case kPhaseDraftDisplay:
      for (int i = 0; i < kMaxDisplayBirds; ++i) {
        const int b = d.display_birds[at(i)];
        if (b >= 0 && std::find(out.begin(), out.end(), kActBirdBase + b) == out.end()) {
          out.push_back(kActBirdBase + b);
        }
      }
      return out;

    case kPhasePowerPlayAdditionalBird: {
      const auto forced = static_cast<Habitat>(d.pending_forced_hab);
      for (int b = 0; b < kNumBirds; ++b) {
        if (d.hand_has_bird[at(p)][at(b)] == 1 && can_play_bird_anywhere(st, p, b, forced)) {
          out.push_back(kActBirdBase + b);
        }
      }
      out.push_back(kActSkipOptional);
      return out;
    }

    case kPhasePinkResolve: {
      const auto rkind = static_cast<PowerKind>(d.pink_q_kind[0]);
      if (rkind == kPowerPinkLayEggOnNest) {
        const auto nf = static_cast<NestType>(d.pending_nest_filter);
        for (int h = 0; h < kNumHabitats; ++h) {
          for (int c = 0; c < d.hab_count[at(p)][at(h)]; ++c) {
            const int slot = h * kMaxHabitatSlots + c;
            const int b = d.slot_bird[at(p)][at(h)][at(c)];
            if (slot != d.pending_exclude_slot && b >= 0 &&
                d.slot_eggs[at(p)][at(h)][at(c)] < kBirdSpecs[at(b)].egg_limit &&
                NestMatches(kBirdSpecs[at(b)].nest, nf)) {
              out.push_back(kActSlotBase + slot);
            }
          }
        }
        out.push_back(kActSkipOptional);
      } else if (rkind == kPowerPinkPredatorFeeder) {
        append_feeder_die_actions(st, 0x1Fu, out);
        if (st.can_reroll_feeder() && d.pending_can_reroll > 0) out.push_back(kActRerollFeeder);
        out.push_back(kActSkipOptional);
      } else if (rkind == kPowerPinkPlayBirdTuck) {
        for (int b = 0; b < kNumBirds; ++b) {
          if (d.hand_has_bird[at(p)][at(b)] == 1) out.push_back(kActBirdBase + b);
        }
        out.push_back(kActSkipOptional);
      } else {
        out.push_back(kActConfirm);
        out.push_back(kActSkipOptional);
      }
      return out;
    }
  }
  return out;
}

bool WingspanRules::validate_action(const IGameState& state, ActionId action) const {
  const auto legal = legal_actions(state);
  return std::find(legal.begin(), legal.end(), action) != legal.end();
}

ActionId WingspanRules::public_action(const IGameState& state_before, ActionId action) const {
  const auto& d = checked_cast<WingspanState>(state_before).data;
  const auto ph = static_cast<Phase>(d.phase);
  if (ph == kPhaseSetup) {
    return kPublicHiddenSetupCommit;
  }
  if ((ph == kPhasePowerTuckFromHand || ph == kPhasePinkResolve) &&
      action >= kActBirdBase && action < kActBirdBase + kNumBirds) {
    return kPublicHiddenHandCard;
  }
  if (ph == kPhasePowerChooseBonus &&
      action >= kActBonusBase && action < kActBonusBase + kNumBonuses) {
    return kPublicHiddenBonusPick;
  }
  return action;
}

void WingspanRules::do_action_fast_impl(IGameState& state, ActionId action,
                                        std::mt19937_64& rng) const {
  auto& st = checked_cast<WingspanState>(state);
  auto& d = st.data;
  if (d.terminal) throw std::invalid_argument("wingspan: action on terminal state");
  if (!validate_action(state, action)) {
    throw std::invalid_argument("wingspan: illegal action");
  }
  d.ply++;
  const int p = st.current_player();

  switch (static_cast<Phase>(d.phase)) {
    case kPhaseSetup: {
      if (d.pending_commits[at(p)][0] == 0) {
        d.pending_commits[at(p)][0] = static_cast<std::int8_t>((action - kActSetupMaskBase) + 1);
        viz::reset_to_base(state, "pending_commits", WingspanState::schema(), {p, 0});
        d.current_player = static_cast<std::int8_t>(p);
        return;
      }
      if (d.pending_commits[at(p)][1] == 0) {
        d.pending_commits[at(p)][1] = static_cast<std::int8_t>((action - kActSetupMaskBase) + 1);
        viz::reset_to_base(state, "pending_commits", WingspanState::schema(), {p, 1});
        d.current_player = static_cast<std::int8_t>(p);
        return;
      }
      d.pending_commits[at(p)][2] = static_cast<std::int8_t>((action - kActBonusBase) + 1);
      viz::reset_to_base(state, "pending_commits", WingspanState::schema(), {p, 2});
      const int opp = 1 - p;
      if (d.pending_commits[at(opp)][0] == 0 || d.pending_commits[at(opp)][1] == 0 ||
          d.pending_commits[at(opp)][2] == 0) {
        d.current_player = static_cast<std::int8_t>(opp);
        return;
      }
      for (int sp_p = 0; sp_p < kNumPlayers; ++sp_p) {
        const int bmask = d.pending_commits[at(sp_p)][0] - 1;
        const int fmask = d.pending_commits[at(sp_p)][1] - 1;
        const int kept_bn = d.pending_commits[at(sp_p)][2] - 1;
        for (int i = 0; i < kStartDealBirds; ++i) {
          const int b = d.setup_dealt_birds[at(sp_p)][at(i)];
          const bool keep = ((bmask >> i) & 1) != 0;
          if (b >= 0) {
            if (keep) add_bird_to_hand(d, sp_p, b);
            else st.discard_bird_card(b, /*publicly_seen=*/true);
          } else if (keep) {
            d.hand_count[at(sp_p)]++;
          } else {
            d.bird_discard_size++;
          }
          d.setup_dealt_birds[at(sp_p)][at(i)] = -1;
        }
        for (int f = 0; f < kNumFoods; ++f) {
          d.food[at(sp_p)][at(f)] = ((fmask >> f) & 1) ? 1 : 0;
        }
        if (kept_bn >= 0 && kept_bn < kNumBonuses) {
          d.bonus_has_card[at(sp_p)][at(kept_bn)] = 1;
          d.bonus_count[at(sp_p)] = 1;
        }
        bool disc_bn = false;
        for (int i = 0; i < kStartDealBonuses; ++i) {
          const int dbn = d.setup_dealt_bonuses[at(sp_p)][at(i)];
          if (dbn >= 0 && dbn != kept_bn) {
            st.discard_bonus_card(dbn, sp_p);
            disc_bn = true;
          }
          d.setup_dealt_bonuses[at(sp_p)][at(i)] = -1;
        }
        if (!disc_bn) d.bonus_discard_size++;
        d.pending_commits[at(sp_p)] = {0, 0, 0};
      }
      d.round = 0;
      reset_player_pink_used(d, d.first_player);
      d.turn_owner = d.first_player;
      d.current_player = d.first_player;
      d.acts_mask = {0, 0};
      d.acts_mask[at(d.first_player)] = 1;
      d.cubes_left = {static_cast<std::int8_t>(kTurnsPerRound[0]),
                      static_cast<std::int8_t>(kTurnsPerRound[0])};
      d.phase = kPhaseMainTurn;
      st.update_public_vp();
      return;
    }

    case kPhaseMainTurn: {
      if (action >= kActBirdBase && action < kActBirdBase + kNumBirds) {
        d.active_habitat = kHabNone;
        d.turn_gained_food_mask = 0;
        begin_play_bird_pick(st, action - kActBirdBase, kHabNone, /*is_additional=*/false, rng);
        return;
      }
      const bool trade = (action >= kActHabTradeBase);
      const int h = trade ? (action - kActHabTradeBase) : (action - kActHabBase);
      const int n = d.hab_count[at(p)][at(h)];
      d.active_habitat = static_cast<std::int8_t>(h);
      d.turn_gained_food_mask = 0;
      d.resume_point = kResumeHabitatChainStart;
      d.pending_second_actor = -1;
      if (h == kHabForest) {
        d.pending_count = static_cast<std::int8_t>(kForestFoodGain[at(n)] + (trade ? 1 : 0));
        if (trade) {
          d.phase = kPhaseTradeDiscardCard;
          st.update_public_vp();
          return;
        }
        if (d.feeder_count <= 0) st.roll_all_feeder_dice(rng);
        d.pending_can_reroll = kMaxVoluntaryRerolls;
        d.phase = kPhaseGainFeederDie;
        st.update_public_vp();
        return;
      }
      if (h == kHabGrassland) {
        d.pending_count = static_cast<std::int8_t>(kGrasslandEggLay[at(n)] + (trade ? 1 : 0));
        if (trade) {
          d.phase = kPhaseTradePayFood;
          st.update_public_vp();
          return;
        }
        if (!has_filtered_egg_room(d, p, kNestNone, -1)) {
          start_brown_walk(st, rng);
          return;
        }
        d.phase = kPhaseLayEggs;
        st.update_public_vp();
        return;
      }
      d.pending_count = static_cast<std::int8_t>(kWetlandCardDraw[at(n)] + (trade ? 1 : 0));
      if (trade) {
        d.phase = kPhaseTradePayEgg;
        st.update_public_vp();
        return;
      }
      if (!any_card_to_draw(d)) {
        start_brown_walk(st, rng);
        return;
      }
      d.phase = kPhaseDrawCards;
      st.update_public_vp();
      return;
    }

    case kPhasePlayChooseHabitat:
      d.pending_hab = static_cast<std::int8_t>(action - kActHabBase);
      begin_play_bird_chosen_hab(st, rng);
      return;

    case kPhasePlayPayFood:
      if (apply_next_pay_food(d, p, action - kActPayFoodBase)) {
        begin_play_egg_cost_or_place(st, rng);
        return;
      }
      st.update_public_vp();
      return;

    case kPhasePlayPayEggs: {
      const int slot = action - kActSlotBase;
      d.slot_eggs[at(p)][at(slot / kMaxHabitatSlots)][at(slot % kMaxHabitatSlots)]--;
      if (--d.pending_count <= 0) {
        place_pending_bird(st, rng);
        return;
      }
      st.update_public_vp();
      return;
    }

    case kPhaseTradeDiscardCard: {
      const int b = action - kActBirdBase;
      remove_public_bird_from_hand(d, p, b);
      st.discard_bird_card(b, /*publicly_seen=*/true);
      if (d.feeder_count <= 0) st.roll_all_feeder_dice(rng);
      d.pending_can_reroll = kMaxVoluntaryRerolls;
      d.phase = kPhaseGainFeederDie;
      st.update_public_vp();
      return;
    }

    case kPhaseGainFeederDie: {
      if (action == kActRerollFeeder) {
        st.roll_all_feeder_dice(rng);
        d.pending_can_reroll--;
        st.update_public_vp();
        return;
      }
      const FoodType gf = take_feeder_action_die(st, action, rng);
      credit_supply_food(d, p, gf, 1);
      if (--d.pending_count <= 0) {
        start_brown_walk(st, rng);
        return;
      }
      d.pending_can_reroll = kMaxVoluntaryRerolls;
      st.update_public_vp();
      return;
    }

    case kPhaseTradePayFood:
      d.food[at(p)][at(action - kActPayFoodBase)]--;
      if (!has_filtered_egg_room(d, p, kNestNone, -1)) {
        start_brown_walk(st, rng);
        return;
      }
      d.phase = kPhaseLayEggs;
      st.update_public_vp();
      return;

    case kPhaseLayEggs: {
      const int slot = action - kActSlotBase;
      d.slot_eggs[at(p)][at(slot / kMaxHabitatSlots)][at(slot % kMaxHabitatSlots)]++;
      if (--d.pending_count <= 0 || !has_filtered_egg_room(d, p, kNestNone, -1)) {
        start_brown_walk(st, rng);
        return;
      }
      st.update_public_vp();
      return;
    }

    case kPhaseTradePayEgg: {
      const int slot = action - kActSlotBase;
      d.slot_eggs[at(p)][at(slot / kMaxHabitatSlots)][at(slot % kMaxHabitatSlots)]--;
      if (!any_card_to_draw(d)) {
        start_brown_walk(st, rng);
        return;
      }
      d.phase = kPhaseDrawCards;
      st.update_public_vp();
      return;
    }

    case kPhaseDrawCards: {
      if (action == kActSkipOptional) {
        d.pending_sub_half = 0;
        d.pending_second_actor = -1;
        resume_continuation(st, rng);
        return;
      }
      int cb = -1;
      bool from_tray = false;
      if (action == kActDrawDeck) {
        cb = st.draw_bird_card(rng);
      } else {
        const int ti = action - kActTrayBase;
        cb = d.tray_birds[at(ti)];
        d.tray_birds[at(ti)] = -1;
        from_tray = true;
      }
      if (cb >= 0) {
        if (from_tray) add_public_bird_to_hand(d, p, cb);
        else add_bird_to_hand(d, p, cb);
        if (d.pending_sub_half != 0) {
          d.pending_eot_discards++;
          d.pending_sub_half = 0;
        }
      }
      if (--d.pending_count > 0 && any_card_to_draw(d)) {
        st.update_public_vp();
        return;
      }
      d.pending_sub_half = 0;
      if (d.pending_second_actor >= 0 && any_card_to_draw(d)) {
        const int next_actor = d.pending_second_actor;
        d.pending_second_actor = -1;
        d.pending_count = 1;
        d.current_player = static_cast<std::int8_t>(next_actor);
        d.acts_mask = {0, 0};
        d.acts_mask[at(next_actor)] = 1;
        st.update_public_vp();
        return;
      }
      d.pending_second_actor = -1;
      resume_continuation(st, rng);
      return;
    }

    case kPhasePowerConfirm: {
      if (action == kActSkipOptional) {
        resume_after_active_power(st, rng);
        return;
      }
      const int h = d.active_slot / kMaxHabitatSlots;
      const int c = d.active_slot % kMaxHabitatSlots;
      const auto& sp = kBirdSpecs[at(d.active_spec_bird)];
      if (action == kActRerollFeeder) {
        st.roll_all_feeder_dice(rng);
        d.pending_can_reroll--;
        if (!has_food_in_feeder(st, sp.power_food_a) &&
            (!st.can_reroll_feeder() || d.pending_can_reroll <= 0)) {
          resume_after_active_power(st, rng);
          return;
        }
        st.update_public_vp();
        return;
      }
      switch (sp.power_kind) {
        case kPowerGainFoodSupply:
          credit_supply_food(d, p, sp.power_food_a, std::max<int>(1, sp.power_amount));
          resume_after_active_power(st, rng);
          return;
        case kPowerCacheFoodSupply:
          d.slot_cached[at(p)][at(h)][at(c)] += std::max<std::int8_t>(1, sp.power_amount);
          resume_after_active_power(st, rng);
          return;
        case kPowerRollNotInFeederCache: {
          const int dice_out = kNumFeederDice - d.feeder_count;
          bool hit = false;
          for (int i = 0; i < dice_out; ++i) {
            if (static_cast<int>(rng() % kNumDieFaces) == static_cast<int>(sp.power_food_a)) hit = true;
          }
          if (hit) {
            d.slot_cached[at(p)][at(h)][at(c)] += std::max<std::int8_t>(1, sp.power_amount);
            enqueue_pink_reactors(st, 1 - p, kPowerPinkPredatorFeeder, kHabNone, 0);
          }
          resume_after_active_power(st, rng);
          return;
        }
        case kPowerPredatorHunt: {
          const int prey = st.draw_bird_card(rng);
          if (prey >= 0) {
            if (kBirdSpecs[at(prey)].wingspan_cm > 0 &&
                kBirdSpecs[at(prey)].wingspan_cm < sp.power_wingspan_cm) {
              d.slot_tucked[at(p)][at(h)][at(c)]++;
              d.bird_known_tucked[at(prey)] = 1;
              enqueue_pink_reactors(st, 1 - p, kPowerPinkPredatorFeeder, kHabNone, 0);
            } else {
              st.discard_bird_card(prey, /*publicly_seen=*/true);
            }
          }
          resume_after_active_power(st, rng);
          return;
        }
        case kPowerLayEggOnThis:
        case kPowerTuckFromHandThenLayOnThis: {
          const int sb = d.slot_bird[at(p)][at(h)][at(c)];
          const int cap = (sb >= 0) ? (kBirdSpecs[at(sb)].egg_limit - d.slot_eggs[at(p)][at(h)][at(c)]) : 0;
          const int req = (sp.power_kind == kPowerTuckFromHandThenLayOnThis)
                              ? 1
                              : std::max<int>(1, sp.power_amount);
          if (cap > 0) {
            d.slot_eggs[at(p)][at(h)][at(c)] += static_cast<std::int8_t>(std::min(cap, req));
          }
          resume_after_active_power(st, rng);
          return;
        }
        case kPowerAllPlayersLayEggOnNest: {
          const int opp = 1 - p;
          d.pending_nest_filter = sp.power_nest;
          d.pending_exclude_slot = -1;
          d.pending_laid_slot_mask = 0;
          if (has_filtered_egg_room(d, opp, sp.power_nest, -1)) {
            d.current_player = static_cast<std::int8_t>(opp);
            d.acts_mask = {0, 0};
            d.acts_mask[at(opp)] = 1;
            d.pending_second_actor = static_cast<std::int8_t>(p);
            d.pending_count = 1;
            d.phase = kPhasePowerLayEggs;
            st.update_public_vp();
            return;
          }
          if (has_filtered_egg_room(d, p, sp.power_nest, -1)) {
            d.pending_second_actor = -1;
            d.pending_count = static_cast<std::int8_t>(1 + std::max<int>(0, sp.power_amount));
            d.phase = kPhasePowerLayEggs;
            st.update_public_vp();
            return;
          }
          resume_after_active_power(st, rng);
          return;
        }
        case kPowerDrawCardsThenDiscardEot:
          d.pending_sub_half = 1;
          d.pending_count = std::max<std::int8_t>(1, sp.power_amount);
          d.pending_second_actor = -1;
          d.resume_point = kResumeAfterPowerFollowup;
          d.phase = kPhaseDrawCards;
          st.update_public_vp();
          return;
        case kPowerAllPlayersDraw: {
          const int amt = std::max<int>(1, sp.power_amount);
          for (int k = 0; k < kNumPlayers; ++k) {
            const int tp = (p + k) % kNumPlayers;
            for (int i = 0; i < amt; ++i) {
              const int cb = st.draw_bird_card(rng);
              if (cb >= 0) add_bird_to_hand(d, tp, cb);
            }
          }
          resume_after_active_power(st, rng);
          return;
        }
        case kPowerAllPlayersGainFood: {
          const int amt = std::max<int>(1, sp.power_amount);
          for (int tp = 0; tp < kNumPlayers; ++tp) credit_supply_food(d, tp, sp.power_food_a, amt);
          resume_after_active_power(st, rng);
          return;
        }

        case kPowerEachPlayerGainsDieChooseOrder:
          if (d.pending_sub_half == 0) {
            d.pending_sub_half = 1;
            st.update_public_vp();
            return;
          }
          {
            const int starter = action - kActSetupMaskBase;
            d.pending_sub_half = 0;
            if (d.feeder_count <= 0) st.roll_all_feeder_dice(rng);
            d.pending_food_mask = 0x1Fu;
            d.pending_count = 1;
            d.pending_cache_dest = 0;
            d.pending_can_reroll = kMaxVoluntaryRerolls;
            d.current_player = static_cast<std::int8_t>(starter);
            d.acts_mask = {0, 0};
            d.acts_mask[at(starter)] = 1;
            d.pending_second_actor = static_cast<std::int8_t>(1 - starter);
            d.phase = kPhasePowerGainFeederDie;
            st.update_public_vp();
            return;
          }
        case kPowerFewestForestGainsDie:
          if (d.feeder_count <= 0) st.roll_all_feeder_dice(rng);
          d.pending_food_mask = 0x1Fu;
          d.pending_count = 1;
          d.pending_cache_dest = 0;
          d.pending_can_reroll = kMaxVoluntaryRerolls;
          d.pending_second_actor = static_cast<std::int8_t>(1 - p);
          d.phase = kPhasePowerGainFeederDie;
          st.update_public_vp();
          return;
        case kPowerFewestWetlandDrawsCard:
          d.pending_count = 1;
          d.pending_second_actor = static_cast<std::int8_t>(1 - p);
          d.resume_point = kResumeAfterPowerFollowup;
          d.phase = kPhaseDrawCards;
          st.update_public_vp();
          return;
        case kPowerDrawBonusKeep: {
          d.pending_bonus_choices[at(p)].fill(-1);
          int drawn = 0;
          const int n_draw = std::min<int>(kMaxBonusDrawChoices, std::max<int>(1, sp.power_amount));
          for (int i = 0; i < n_draw; ++i) {
            const int bn = st.draw_bonus_card(rng);
            if (bn >= 0) d.pending_bonus_choices[at(p)][at(drawn++)] = static_cast<std::int8_t>(bn);
          }
          if (drawn <= 0) {
            resume_after_active_power(st, rng);
            return;
          }
          if (drawn == 1) {
            const int bn = d.pending_bonus_choices[at(p)][0];
            d.pending_bonus_choices[at(p)][0] = -1;
            d.bonus_has_card[at(p)][at(bn)] = 1;
            d.bonus_count[at(p)]++;
            resume_after_active_power(st, rng);
            return;
          }
          d.phase = kPhasePowerChooseBonus;
          st.update_public_vp();
          return;
        }
        case kPowerDrawFromTrayAll:
          for (int i = 0; i < kTraySize; ++i) {
            if (d.tray_birds[at(i)] >= 0) {
              add_public_bird_to_hand(d, p, d.tray_birds[at(i)]);
              d.tray_birds[at(i)] = -1;
            }
          }
          resume_after_active_power(st, rng);
          return;
        case kPowerDrawNPlusOneDraft: {
          d.display_birds.fill(-1);
          int cnt = 0;
          for (int i = 0; i < kMaxDisplayBirds; ++i) {
            const int cb = st.draw_bird_card(rng);
            if (cb >= 0) d.display_birds[at(cnt++)] = static_cast<std::int16_t>(cb);
          }
          if (cnt <= 0) {
            resume_after_active_power(st, rng);
            return;
          }
          if (cnt == 1) {
            add_bird_to_hand(d, p, d.display_birds[0]);
            d.display_birds[0] = -1;
            resume_after_active_power(st, rng);
            return;
          }
          d.display_picks_left = static_cast<std::int8_t>(cnt);
          d.phase = kPhaseDraftDisplay;
          st.update_public_vp();
          return;
        }
        case kPowerGainAllFoodFeeder: {
          int gained = 0;
          const auto plain_face = static_cast<DieFace>(sp.power_food_a);
          while (st.has_feeder_die(plain_face)) {
            st.remove_feeder_die(plain_face);
            ++gained;
          }
          if (sp.power_food_a == kFoodInvertebrate || sp.power_food_a == kFoodSeed) {
            while (st.has_feeder_die(kDieInvOrSeed)) {
              st.remove_feeder_die(kDieInvOrSeed);
              ++gained;
            }
          }
          if (d.feeder_count <= 0) st.roll_all_feeder_dice(rng);
          if (gained > 0) credit_supply_food(d, p, sp.power_food_a, gained);
          resume_after_active_power(st, rng);
          return;
        }
        case kPowerLayEggAllNest: {
          const int amt = std::max<int>(1, sp.power_amount);
          for (int hh = 0; hh < kNumHabitats; ++hh) {
            for (int cc = 0; cc < d.hab_count[at(p)][at(hh)]; ++cc) {
              const int sb = d.slot_bird[at(p)][at(hh)][at(cc)];
              if (sb >= 0 && NestMatches(kBirdSpecs[at(sb)].nest, sp.power_nest)) {
                const int cap = kBirdSpecs[at(sb)].egg_limit - d.slot_eggs[at(p)][at(hh)][at(cc)];
                if (cap > 0) {
                  d.slot_eggs[at(p)][at(hh)][at(cc)] += static_cast<std::int8_t>(std::min(cap, amt));
                }
              }
            }
          }
          resume_after_active_power(st, rng);
          return;
        }
        default:
          resume_after_active_power(st, rng);
          return;
      }
    }

    case kPhasePowerChooseSupplyFood: {
      const auto gf = static_cast<FoodType>(action - kActGainFoodBase);
      credit_supply_food(d, p, gf, 1);
      if (--d.pending_count <= 0) {
        resume_after_active_power(st, rng);
        return;
      }
      st.update_public_vp();
      return;
    }

    case kPhasePowerGainFeederDie: {
      if (action == kActSkipOptional) {
        d.pending_second_actor = -1;
        resume_after_active_power(st, rng);
        return;
      }
      if (action == kActRerollFeeder) {
        st.roll_all_feeder_dice(rng);
        d.pending_can_reroll--;
        if (!has_any_masked_food_in_feeder(st, d.pending_food_mask) &&
            (!st.can_reroll_feeder() || d.pending_can_reroll <= 0)) {
          resume_after_active_power(st, rng);
          return;
        }
        st.update_public_vp();
        return;
      }
      const FoodType gf = take_feeder_action_die(st, action, rng);
      if (d.pending_cache_dest == 2) {
        d.pending_food_mask = static_cast<std::uint8_t>(gf);
        d.phase = kPhasePowerMayCache;
        st.update_public_vp();
        return;
      }
      credit_supply_food(d, p, gf, 1);
      d.pending_count--;
      d.pending_can_reroll = kMaxVoluntaryRerolls;
      if (d.pending_count > 0 &&
          (has_any_masked_food_in_feeder(st, d.pending_food_mask) || st.can_reroll_feeder())) {
        st.update_public_vp();
        return;
      }
      if (d.pending_second_actor >= 0) {
        const int next_actor = d.pending_second_actor;
        d.pending_second_actor = -1;
        d.pending_count = 1;
        d.pending_can_reroll = kMaxVoluntaryRerolls;
        d.current_player = static_cast<std::int8_t>(next_actor);
        d.acts_mask = {0, 0};
        d.acts_mask[at(next_actor)] = 1;
        st.update_public_vp();
        return;
      }
      resume_after_active_power(st, rng);
      return;
    }

    case kPhasePowerMayCache: {
      const auto gf = static_cast<FoodType>(d.pending_food_mask);
      if (action == kActConfirm) {
        d.slot_cached[at(p)][at(d.active_slot / kMaxHabitatSlots)][at(d.active_slot % kMaxHabitatSlots)]++;
      } else {
        credit_supply_food(d, p, gf, 1);
      }
      resume_after_active_power(st, rng);
      return;
    }

    case kPhasePowerLayEggs: {
      const bool valid_spec = (d.active_spec_bird >= 0 && d.active_spec_bird < kNumBirds);
      const PowerKind sp_kind = valid_spec ? kBirdSpecs[at(d.active_spec_bird)].power_kind : kPowerNone;
      const int sp_amt = valid_spec ? kBirdSpecs[at(d.active_spec_bird)].power_amount : 0;
      const auto nf = static_cast<NestType>(d.pending_nest_filter);
      if (action == kActSkipOptional) {
        d.pending_laid_slot_mask = 0;
        if (d.pending_second_actor >= 0) {
          const int next_actor = d.pending_second_actor;
          d.pending_second_actor = -1;
          d.pending_exclude_slot = -1;
          if (has_filtered_egg_room(d, next_actor, nf, -1, 0)) {
            d.current_player = static_cast<std::int8_t>(next_actor);
            d.acts_mask = {0, 0};
            d.acts_mask[at(next_actor)] = 1;
            d.pending_count = static_cast<std::int8_t>(1 + std::max<int>(0, sp_amt));
            st.update_public_vp();
            return;
          }
        }
        resume_after_active_power(st, rng);
        return;
      }
      const int slot = action - kActSlotBase;
      if (slot < 0 || slot >= kNumBoardSlots || ((d.pending_laid_slot_mask >> slot) & 1u) != 0u) {
        throw std::invalid_argument("wingspan: illegal power lay-egg slot");
      }
      d.slot_eggs[at(p)][at(slot / kMaxHabitatSlots)][at(slot % kMaxHabitatSlots)]++;
      d.pending_laid_slot_mask |= static_cast<std::uint16_t>(1u << slot);
      d.pending_count--;
      if (sp_kind == kPowerAllPlayersLayEggOnNest && d.pending_second_actor < 0 &&
          d.pending_count > 0) {
        d.pending_exclude_slot = static_cast<std::int8_t>(slot);
      }
      if (d.pending_count > 0 &&
          has_filtered_egg_room(d, p, nf, d.pending_exclude_slot, d.pending_laid_slot_mask)) {
        st.update_public_vp();
        return;
      }
      d.pending_laid_slot_mask = 0;
      if (d.pending_second_actor >= 0) {
        const int next_actor = d.pending_second_actor;
        d.pending_second_actor = -1;
        d.pending_exclude_slot = -1;
        if (has_filtered_egg_room(d, next_actor, nf, -1, 0)) {
          d.current_player = static_cast<std::int8_t>(next_actor);
          d.acts_mask = {0, 0};
          d.acts_mask[at(next_actor)] = 1;
          d.pending_count = static_cast<std::int8_t>(1 + std::max<int>(0, sp_amt));
          st.update_public_vp();
          return;
        }
      }
      resume_after_active_power(st, rng);
      return;
    }

    case kPhasePowerPayEgg: {
      if (action == kActSkipOptional) {
        resume_after_active_power(st, rng);
        return;
      }
      const int slot = action - kActSlotBase;
      d.slot_eggs[at(p)][at(slot / kMaxHabitatSlots)][at(slot % kMaxHabitatSlots)]--;
      const auto& sp = kBirdSpecs[at(d.active_spec_bird)];
      if (sp.power_kind == kPowerDiscardEggForWild) {
        d.pending_count = std::max<std::int8_t>(1, sp.power_amount);
        d.pending_food_mask = 0x1Fu;
        d.phase = kPhasePowerChooseSupplyFood;
        st.update_public_vp();
        return;
      }
      if (!any_card_to_draw(d)) {
        resume_after_active_power(st, rng);
        return;
      }
      d.pending_count = std::max<std::int8_t>(1, sp.power_amount);
      d.pending_second_actor = -1;
      d.resume_point = kResumeAfterPowerFollowup;
      d.phase = kPhaseDrawCards;
      st.update_public_vp();
      return;
    }

    case kPhasePowerPayFood: {
      if (action == kActSkipOptional) {
        resume_after_active_power(st, rng);
        return;
      }
      d.food[at(p)][at(action - kActPayFoodBase)]--;
      const auto& sp = kBirdSpecs[at(d.active_spec_bird)];
      if (sp.power_kind == kPowerTradeWildFood) {
        d.pending_count = 1;
        d.pending_food_mask = 0x1Fu;
        d.phase = kPhasePowerChooseSupplyFood;
        st.update_public_vp();
        return;
      }
      const int h = d.active_slot / kMaxHabitatSlots;
      const int c = d.active_slot % kMaxHabitatSlots;
      const int amt = std::max<int>(1, sp.power_amount);
      for (int i = 0; i < amt; ++i) {
        if (st.draw_bird_card(rng) >= 0) d.slot_tucked[at(p)][at(h)][at(c)]++;
      }
      resume_after_active_power(st, rng);
      return;
    }

    case kPhasePowerTuckFromHand: {
      if (action == kActSkipOptional) {
        resume_after_active_power(st, rng);
        return;
      }
      remove_hidden_tucked_bird_from_hand(d, p, action - kActBirdBase);
      const int h = d.active_slot / kMaxHabitatSlots;
      const int c = d.active_slot % kMaxHabitatSlots;
      d.slot_tucked[at(p)][at(h)][at(c)]++;
      const auto& sp = kBirdSpecs[at(d.active_spec_bird)];
      switch (sp.power_kind) {
        case kPowerTuckFromHandThenDraw:
          if (!any_card_to_draw(d)) {
            resume_after_active_power(st, rng);
            return;
          }
          d.pending_count = std::max<std::int8_t>(1, sp.power_amount);
          d.pending_second_actor = -1;
          d.resume_point = kResumeAfterPowerFollowup;
          d.phase = kPhaseDrawCards;
          st.update_public_vp();
          return;
        case kPowerTuckFromHandThenLayOnThis: {
          const int sb = d.slot_bird[at(p)][at(h)][at(c)];
          if (sb < 0 || d.slot_eggs[at(p)][at(h)][at(c)] >= kBirdSpecs[at(sb)].egg_limit) {
            resume_after_active_power(st, rng);
            return;
          }
          d.phase = kPhasePowerConfirm;
          st.update_public_vp();
          return;
        }
        case kPowerTuckFromHandThenLayAny:
          if (!has_filtered_egg_room(d, p, kNestNone, -1)) {
            resume_after_active_power(st, rng);
            return;
          }
          d.pending_count = std::max<std::int8_t>(1, sp.power_amount);
          d.pending_nest_filter = kNestNone;
          d.pending_exclude_slot = -1;
          d.pending_laid_slot_mask = 0;
          d.pending_second_actor = -1;
          d.phase = kPhasePowerLayEggs;
          st.update_public_vp();
          return;
        case kPowerTuckFromHandThenGainFoodSupply:
          credit_supply_food(d, p, sp.power_food_a, std::max<int>(1, sp.power_amount));
          resume_after_active_power(st, rng);
          return;
        case kPowerTuckFromHandThenGainFoodChoice:
          d.pending_count = 1;
          d.pending_food_mask = static_cast<std::uint8_t>(
              (1u << sp.power_food_a) | (1u << sp.power_food_b));
          d.phase = kPhasePowerChooseSupplyFood;
          st.update_public_vp();
          return;
        default:
          resume_after_active_power(st, rng);
          return;
      }
    }

    case kPhasePowerMoveHabitat: {
      if (action == kActSkipOptional) {
        resume_after_active_power(st, rng);
        return;
      }
      const int dst_h = action - kActHabBase;
      const int src_h = d.active_slot / kMaxHabitatSlots;
      const int src_c = d.active_slot % kMaxHabitatSlots;
      const int dst_c = d.hab_count[at(p)][at(dst_h)]++;
      d.slot_bird[at(p)][at(dst_h)][at(dst_c)] = d.slot_bird[at(p)][at(src_h)][at(src_c)];
      d.slot_eggs[at(p)][at(dst_h)][at(dst_c)] = d.slot_eggs[at(p)][at(src_h)][at(src_c)];
      d.slot_cached[at(p)][at(dst_h)][at(dst_c)] = d.slot_cached[at(p)][at(src_h)][at(src_c)];
      d.slot_tucked[at(p)][at(dst_h)][at(dst_c)] = d.slot_tucked[at(p)][at(src_h)][at(src_c)];
      d.pink_used[at(p)][at(dst_h)][at(dst_c)] = d.pink_used[at(p)][at(src_h)][at(src_c)];
      d.slot_bird[at(p)][at(src_h)][at(src_c)] = -1;
      d.slot_eggs[at(p)][at(src_h)][at(src_c)] = 0;
      d.slot_cached[at(p)][at(src_h)][at(src_c)] = 0;
      d.slot_tucked[at(p)][at(src_h)][at(src_c)] = 0;
      d.pink_used[at(p)][at(src_h)][at(src_c)] = 0;
      d.hab_count[at(p)][at(src_h)]--;
      resume_after_active_power(st, rng);
      return;
    }

    case kPhasePowerChooseRepeatTarget: {
      if (action == kActSkipOptional) {
        resume_after_active_power(st, rng);
        return;
      }
      const int target_slot = action - kActSlotBase;
      const int th = target_slot / kMaxHabitatSlots;
      const int tc = target_slot % kMaxHabitatSlots;
      start_bird_power(st, p, target_slot, d.slot_bird[at(p)][at(th)][at(tc)], rng);
      return;
    }

    case kPhasePowerChooseBonus: {
      const int chosen_bn = action - kActBonusBase;
      if (d.bonus_has_card[at(p)][at(chosen_bn)] != 1) {
        d.bonus_has_card[at(p)][at(chosen_bn)] = 1;
        d.bonus_count[at(p)]++;
      }
      for (int i = 0; i < kMaxBonusDrawChoices; ++i) {
        const int bn = d.pending_bonus_choices[at(p)][at(i)];
        if (bn >= 0 && bn != chosen_bn) st.discard_bonus_card(bn, p);
        d.pending_bonus_choices[at(p)][at(i)] = -1;
      }
      resume_after_active_power(st, rng);
      return;
    }

    case kPhaseDraftDisplay: {
      const int chosen_b = action - kActBirdBase;
      for (int i = 0; i < kMaxDisplayBirds; ++i) {
        if (d.display_birds[at(i)] == chosen_b) {
          d.display_birds[at(i)] = -1;
          break;
        }
      }
      add_public_bird_to_hand(d, p, chosen_b);
      d.display_picks_left--;
      if (d.display_picks_left == 2) {
        const int opp = 1 - d.turn_owner;
        d.current_player = static_cast<std::int8_t>(opp);
        d.acts_mask = {0, 0};
        d.acts_mask[at(opp)] = 1;
        st.update_public_vp();
        return;
      }
      if (d.display_picks_left == 1) {
        for (int i = 0; i < kMaxDisplayBirds; ++i) {
          if (d.display_birds[at(i)] >= 0) {
            add_public_bird_to_hand(d, 1 - p, d.display_birds[at(i)]);
            d.display_birds[at(i)] = -1;
            break;
          }
        }
      }
      d.display_birds.fill(-1);
      d.display_picks_left = 0;
      resume_after_active_power(st, rng);
      return;
    }

    case kPhasePowerPlayAdditionalBird: {
      if (action == kActSkipOptional) {
        d.pending_is_additional = 0;
        d.pending_forced_hab = kHabNone;
        resume_after_active_power(st, rng);
        return;
      }
      const auto forced = static_cast<Habitat>(d.pending_forced_hab);
      begin_play_bird_pick(st, action - kActBirdBase, forced, /*is_additional=*/true, rng);
      return;
    }

    case kPhasePinkResolve: {
      const int rp = d.pink_q_player[0];
      const int rslot = d.pink_q_slot[0];
      const int rh = rslot / kMaxHabitatSlots;
      const int rc = rslot % kMaxHabitatSlots;
      const auto rkind = static_cast<PowerKind>(d.pink_q_kind[0]);
      if (action == kActSkipOptional) {
        pop_pink_front(d);
        advance_pink_queue(st, rng);
        return;
      }
      if (rkind == kPowerPinkPredatorFeeder && action == kActRerollFeeder) {
        st.roll_all_feeder_dice(rng);
        d.pending_can_reroll--;
        st.update_public_vp();
        return;
      }
      if (rkind == kPowerPinkLayEggOnNest) {
        const int slot = action - kActSlotBase;
        d.slot_eggs[at(rp)][at(slot / kMaxHabitatSlots)][at(slot % kMaxHabitatSlots)]++;
      } else if (rkind == kPowerPinkPredatorFeeder) {
        const FoodType gf = take_feeder_action_die(st, action, rng);
        d.food[at(rp)][at(gf)]++;
      } else if (rkind == kPowerPinkPlayBirdTuck) {
        remove_hidden_tucked_bird_from_hand(d, rp, action - kActBirdBase);
        d.slot_tucked[at(rp)][at(rh)][at(rc)]++;
      } else if (rkind == kPowerPinkPlayBirdGainFood) {
        const auto& sp = kBirdSpecs[at(d.active_spec_bird)];
        d.food[at(rp)][at(sp.power_food_a)] += std::max<std::int8_t>(1, sp.power_amount);
      } else if (rkind == kPowerPinkGainFoodCache) {
        const auto& sp = kBirdSpecs[at(d.active_spec_bird)];
        d.slot_cached[at(rp)][at(rh)][at(rc)] += std::max<std::int8_t>(1, sp.power_amount);
      }
      d.pink_used[at(rp)][at(rh)][at(rc)] = 1;
      pop_pink_front(d);
      advance_pink_queue(st, rng);
      return;
    }

    case kPhaseDiscardHand: {
      const int b = action - kActBirdBase;
      remove_public_bird_from_hand(d, p, b);
      st.discard_bird_card(b, /*publicly_seen=*/true);
      if (d.pending_eot_discards > 0) d.pending_eot_discards--;
      begin_end_of_turn(st, rng);
      return;
    }
  }
}

UndoToken WingspanRules::do_action_deterministic_impl(IGameState& state, ActionId action) const {
  auto& st = checked_cast<WingspanState>(state);
  st.undo_stack_.push_back(st.data);
  std::mt19937_64 det_rng(0xD170B0A2DULL ^ static_cast<std::uint64_t>(st.data.ply));
  do_action_fast_impl(state, action, det_rng);
  return UndoToken{};
}

void WingspanRules::undo_action_impl(IGameState& state, const UndoToken& /*token*/) const {
  auto& st = checked_cast<WingspanState>(state);
  if (st.undo_stack_.empty()) throw std::logic_error("wingspan: empty undo stack");
  st.data = st.undo_stack_.back();
  st.undo_stack_.pop_back();
}

std::vector<PublicEvent> extract_events_wingspan(const IGameState& before, ActionId action,
                                                 const IGameState& after, int /*perspective*/) {
  const auto& st_b = checked_cast<WingspanState>(before);
  const auto& st_a = checked_cast<WingspanState>(after);
  const auto& db = st_b.data;
  const auto& da = st_a.data;
  const int actor = st_b.current_player();
  const auto ph = static_cast<Phase>(db.phase);
  std::vector<PublicEvent> out;

  if (ph == kPhaseSetup) {
    AnyMap cm;
    cm["actor"] = std::any(actor);
    out.emplace_back("setup_commit", std::move(cm));
    if (da.phase == kPhaseMainTurn) {
      std::vector<int> disc, disc_p0, disc_p1;
      for (int b = 0; b < kNumBirds; ++b) {
        if (db.bird_known_discarded[at(b)] == 0 && da.bird_known_discarded[at(b)] == 1) {
          disc.push_back(b);
          for (int i = 0; i < kStartDealBirds; ++i) {
            if (db.setup_dealt_birds[0][at(i)] == b) disc_p0.push_back(b);
            if (db.setup_dealt_birds[1][at(i)] == b) disc_p1.push_back(b);
          }
        }
      }
      int fmask_p0 = 0, fmask_p1 = 0;
      for (int f = 0; f < kNumFoods; ++f) {
        if (da.food[0][at(f)] > 0) fmask_p0 |= (1 << f);
        if (da.food[1][at(f)] > 0) fmask_p1 |= (1 << f);
      }
      int disc_bn_p0 = -1, disc_bn_p1 = -1;
      for (int i = 0; i < kStartDealBonuses; ++i) {
        const int b0 = db.setup_dealt_bonuses[0][at(i)];
        if (b0 >= 0 && b0 < kNumBonuses && da.bonus_has_card[0][at(b0)] != 1 &&
            da.bonus_known_discarded[at(b0)] == 1) {
          disc_bn_p0 = b0;
        }
        const int b1 = db.setup_dealt_bonuses[1][at(i)];
        if (b1 >= 0 && b1 < kNumBonuses && da.bonus_has_card[1][at(b1)] != 1 &&
            da.bonus_known_discarded[at(b1)] == 1) {
          disc_bn_p1 = b1;
        }
      }
      AnyMap m;
      m["kept_birds"] = std::any(std::vector<int>{da.hand_count[0], da.hand_count[1]});
      m["discarded_birds"] = std::any(std::move(disc));
      m["discarded_birds_p0"] = std::any(std::move(disc_p0));
      m["discarded_birds_p1"] = std::any(std::move(disc_p1));
      m["kept_food_mask_p0"] = std::any(fmask_p0);
      m["kept_food_mask_p1"] = std::any(fmask_p1);
      m["discarded_bonus_p0"] = std::any(disc_bn_p0);
      m["discarded_bonus_p1"] = std::any(disc_bn_p1);
      out.emplace_back("setup_sealed", std::move(m));
    }
    return out;
  }

  auto push_public_bird_gain = [&](int p, int bid, int src) {
    if (p < 0 || p >= kNumPlayers || bid < 0 || bid >= kNumBirds) return;
    AnyMap m;
    m["actor"] = std::any(p);
    m["bird_id"] = std::any(bid);
    m["source"] = std::any(src);
    out.emplace_back("gain_public_bird", std::move(m));
  };

  auto push_tray_pass_up = [&](int picked_slot, bool drew_deck) {
    std::vector<int> passed, aff_passed;
    for (int i = 0; i < kTraySize; ++i) {
      if (i == picked_slot) continue;
      const int tb = db.tray_birds[at(i)];
      if (tb >= 0 && tb < kNumBirds) {
        passed.push_back(tb);
        if (can_afford_bird_food(db, actor, tb)) aff_passed.push_back(tb);
      }
    }
    if (!passed.empty()) {
      AnyMap m;
      m["actor"] = std::any(actor);
      m["drew_deck"] = std::any(drew_deck ? 1 : 0);
      m["passed_birds"] = std::any(std::move(passed));
      m["affordable_passed"] = std::any(std::move(aff_passed));
      out.emplace_back("tray_pass_up", std::move(m));
    }
  };

  if (ph == kPhaseDrawCards && action == kActDrawDeck) {
    AnyMap dm;
    dm["actor"] = std::any(actor);
    out.emplace_back("deck_draw", std::move(dm));
    push_tray_pass_up(-1, true);
  } else if (ph == kPhaseDrawCards && action >= kActTrayBase && action < kActTrayBase + kTraySize) {
    const int ti = action - kActTrayBase;
    push_public_bird_gain(actor, db.tray_birds[at(ti)], 0);
    push_tray_pass_up(ti, false);
  } else if (ph == kPhasePowerConfirm && action == kActConfirm && db.active_spec_bird >= 0 &&
             kBirdSpecs[at(db.active_spec_bird)].power_kind == kPowerDrawFromTrayAll) {
    for (int i = 0; i < kTraySize; ++i) push_public_bird_gain(actor, db.tray_birds[at(i)], 0);
  } else if (ph == kPhasePowerConfirm && action == kActConfirm && db.active_spec_bird >= 0 &&
             kBirdSpecs[at(db.active_spec_bird)].power_kind == kPowerAllPlayersDraw) {
    for (int k = 0; k < kNumPlayers; ++k) {
      const int tp = (actor + k) % kNumPlayers;
      const int drawn = static_cast<int>(da.hand_count[at(tp)]) - static_cast<int>(db.hand_count[at(tp)]);
      for (int i = 0; i < drawn; ++i) {
        AnyMap dm;
        dm["actor"] = std::any(tp);
        out.emplace_back("deck_draw", std::move(dm));
      }
    }
  } else if (ph == kPhasePowerConfirm && action == kActConfirm && db.active_spec_bird >= 0 &&
             kBirdSpecs[at(db.active_spec_bird)].power_kind == kPowerPredatorHunt) {
    const int h = db.active_slot / kMaxHabitatSlots;
    const int c = db.active_slot % kMaxHabitatSlots;
    int hit = 0;
    int prey = -1;
    for (int b = 0; b < kNumBirds; ++b) {
      if (db.bird_known_tucked[at(b)] == 0 && da.bird_known_tucked[at(b)] == 1) {
        prey = b;
        hit = 1;
        break;
      }
    }
    if (prey < 0) {
      if (db.bird_deck_size > 0) {
        prey = db.bird_deck[at(db.bird_deck_size - 1)];
      } else if (da.bird_discard_size > 0) {
        prey = da.bird_discard[0];
      }
      if (prey >= 0 && h >= 0 && h < kNumHabitats && c >= 0 && c < kMaxHabitatSlots &&
          da.slot_tucked[at(actor)][at(h)][at(c)] > db.slot_tucked[at(actor)][at(h)][at(c)]) {
        hit = 1;
      }
    }
    if (prey >= 0) {
      AnyMap m;
      m["actor"] = std::any(actor);
      m["prey_id"] = std::any(prey);
      m["hit"] = std::any(hit);
      out.emplace_back("predator_hunt", std::move(m));
    }
  } else if (ph == kPhasePowerChooseBonus &&
             action >= kActBonusBase && action < kActBonusBase + kNumBonuses) {
    const int chosen_bn = action - kActBonusBase;
    for (int i = 0; i < kMaxBonusDrawChoices; ++i) {
      const int bn = db.pending_bonus_choices[at(actor)][at(i)];
      if (bn >= 0 && bn < kNumBonuses && bn != chosen_bn) {
        AnyMap m;
        m["actor"] = std::any(actor);
        m["bonus_id"] = std::any(bn);
        out.emplace_back("bonus_discarded", std::move(m));
      }
    }
  } else if (ph == kPhaseDraftDisplay && action >= kActBirdBase && action < kActBirdBase + kNumBirds) {
    const int chosen_b = action - kActBirdBase;
    push_public_bird_gain(actor, chosen_b, 1);
    if (db.display_picks_left == 2) {
      for (int i = 0; i < kMaxDisplayBirds; ++i) {
        const int rb = db.display_birds[at(i)];
        if (rb >= 0 && rb != chosen_b) {
          push_public_bird_gain(1 - actor, rb, 1);
          break;
        }
      }
    }
  } else if ((ph == kPhaseMainTurn || ph == kPhasePowerPlayAdditionalBird) &&
             action >= kActBirdBase && action < kActBirdBase + kNumBirds) {
    AnyMap m;
    m["actor"] = std::any(actor);
    m["bird_id"] = std::any(static_cast<int>(action - kActBirdBase));
    out.emplace_back("start_play_bird", std::move(m));
  } else if ((ph == kPhaseTradeDiscardCard || ph == kPhaseDiscardHand) &&
             action >= kActBirdBase && action < kActBirdBase + kNumBirds) {
    AnyMap m;
    m["actor"] = std::any(actor);
    m["bird_id"] = std::any(static_cast<int>(action - kActBirdBase));
    m["source"] = std::any(ph == kPhaseTradeDiscardCard ? 0 : 1);
    out.emplace_back("public_hand_discard", std::move(m));
  } else if ((ph == kPhasePowerTuckFromHand && action != kActSkipOptional) ||
             (ph == kPhasePinkResolve && db.pink_q_len > 0 &&
              static_cast<PowerKind>(db.pink_q_kind[0]) == kPowerPinkPlayBirdTuck &&
              action != kActSkipOptional)) {
    AnyMap m;
    m["actor"] = std::any(actor);
    m["is_tuck"] = std::any(1);
    m["hand_before"] = std::any(static_cast<int>(db.hand_count[at(actor)]));
    out.emplace_back("hidden_hand_remove", std::move(m));
  }

  if (ph != kPhasePowerMoveHabitat && ph != kPhaseSetup) {
    for (int p = 0; p < kNumPlayers; ++p) {
      for (int h = 0; h < kNumHabitats; ++h) {
        if (da.hab_count[at(p)][at(h)] > db.hab_count[at(p)][at(h)]) {
          const int c = da.hab_count[at(p)][at(h)] - 1;
          const int bid = da.slot_bird[at(p)][at(h)][at(c)];
          if (bid >= 0) {
            AnyMap m;
            m["actor"] = std::any(p);
            m["bird_id"] = std::any(bid);
            m["habitat"] = std::any(h);
            out.emplace_back("bird_placed", std::move(m));
          }
        }
      }
      if (da.bonus_count[at(p)] > db.bonus_count[at(p)]) {
        AnyMap m;
        m["actor"] = std::any(p);
        m["delta"] = std::any(static_cast<int>(da.bonus_count[at(p)] - db.bonus_count[at(p)]));
        out.emplace_back("bonus_gained", std::move(m));
      }
    }
  }
  return out;
}

}  // namespace board_ai::wingspan
