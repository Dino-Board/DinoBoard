#include "wingspan_encoder.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

#include "wingspan_belief.h"
#include "wingspan_rules.h"

namespace board_ai::wingspan {

namespace {

constexpr float kOppEmpiricalBonusEv = 5.2f;

inline std::size_t at(int i) noexcept { return static_cast<std::size_t>(i); }

inline int popcount_u8(std::uint8_t x) noexcept {
  int c = 0;
  while (x != 0) {
    c += (x & 1u);
    x = static_cast<std::uint8_t>(x >> 1u);
  }
  return c;
}

inline int popcount_u32(std::uint32_t x) noexcept {
  int c = 0;
  while (x != 0) {
    x &= (x - 1u);
    ++c;
  }
  return c;
}

struct PredatorContext {
  int dice_outside = 0;
  float roll_hit_prob = 0.0f;
  const UnseenBirdInfo* ubi = nullptr;

  float hunt_hit_prob(int cap_cm) const noexcept {
    if (cap_cm <= 0 || !ubi || ubi->unseen_birds.empty()) return 0.0f;
    int hits = 0;
    for (int bid : ubi->unseen_birds) {
      const int w = kBirdSpecs[at(bid)].wingspan_cm;
      if (w > 0 && w < cap_cm) ++hits;
    }
    return static_cast<float>(hits) / static_cast<float>(ubi->unseen_birds.size());
  }
};

struct ArmedPinkSummary {
  bool on_lay_eggs = false;
  bool on_gain_food = false;
  bool on_predator = false;
  std::array<bool, kNumHabitats> on_play_hab{};
};

ArmedPinkSummary summarize_armed_pink(const WingspanData& d, int p) noexcept {
  ArmedPinkSummary ap{};
  for (int h = 0; h < kNumHabitats; ++h) {
    for (int c = 0; c < d.hab_count[at(p)][at(h)]; ++c) {
      const int b = d.slot_bird[at(p)][at(h)][at(c)];
      if (b < 0 || d.pink_used[at(p)][at(h)][at(c)] != 0) continue;
      const auto& sp = kBirdSpecs[at(b)];
      switch (sp.power_kind) {
        case kPowerPinkLayEggOnNest:
          ap.on_lay_eggs = true;
          break;
        case kPowerPinkGainFoodCache:
          ap.on_gain_food = true;
          break;
        case kPowerPinkPredatorFeeder:
          ap.on_predator = true;
          break;
        case kPowerPinkPlayBirdGainFood:
        case kPowerPinkPlayBirdTuck:
          for (int th = 0; th < kNumHabitats; ++th) {
            if (sp.power_habitat == kHabNone || static_cast<int>(sp.power_habitat) == th) {
              ap.on_play_hab[at(th)] = true;
            }
          }
          break;
        default:
          break;
      }
    }
  }
  return ap;
}

// Disjoint RelationBias ID encoders (1..46 <= kRelMaxId = 64).
inline float rel_hab(bool is_me, int h) noexcept {
  if (h < 0 || h >= kNumHabitats) return 0.0f;
  return static_cast<float>((is_me ? 1 : 4) + h);
}
inline float rel_food(int f) noexcept {
  return (f >= 0 && f < kNumFoods) ? static_cast<float>(7 + f) : 0.0f;
}
inline float rel_nest(int n) noexcept {
  return (n >= 0 && n <= static_cast<int>(kNestWild)) ? static_cast<float>(12 + n) : 0.0f;
}
inline float rel_bonus(int bn) noexcept {
  return (bn >= 0 && bn < kNumBonuses) ? static_cast<float>(17 + bn) : 0.0f;
}
inline float rel_goal(int r) noexcept {
  return (r >= 0 && r < kNumRounds) ? static_cast<float>(43 + r) : 0.0f;
}

inline void add_unique_link(float* links, float val) noexcept {
  if (val <= 0.0f) return;
  for (int i = 0; i < WingspanEncoder::kRelLinkCount; ++i) {
    if (links[i] == val) return;
    if (links[i] == 0.0f) {
      links[i] = val;
      return;
    }
  }
}

float per_activation_power_ev(const BirdSpec& sp, const PredatorContext& pred_ctx) noexcept {
  const float amt = std::max(1.0f, static_cast<float>(sp.power_amount));
  switch (sp.power_kind) {
    case kPowerNone:
      return 0.0f;
    case kPowerGainFoodSupply:
    case kPowerGainDieAny:
      return 0.65f * amt;
    case kPowerGainFoodFeeder:
    case kPowerGainFoodFeederChoice:
      return 0.50f * amt;
    case kPowerGainFoodFeederMayCache:
      return 0.85f;
    case kPowerCacheFoodSupply:
      return 1.0f * amt;
    case kPowerRollNotInFeederCache:
      return pred_ctx.roll_hit_prob * amt;
    case kPowerPredatorHunt:
      return pred_ctx.hunt_hit_prob(sp.power_wingspan_cm);
    case kPowerLayEggOnThis:
    case kPowerLayEggAny:
      return 1.0f * amt;
    case kPowerAllPlayersLayEggOnNest:
      return 0.70f;
    case kPowerDrawCards:
      return 0.50f * amt;
    case kPowerDrawCardsThenDiscardEot:
      return 0.35f * amt;
    case kPowerAllPlayersDraw:
    case kPowerAllPlayersGainFood:
    case kPowerEachPlayerGainsDieChooseOrder:
      return 0.45f;
    case kPowerFewestForestGainsDie:
    case kPowerFewestWetlandDrawsCard:
      return 0.40f;
    case kPowerDiscardEggForWild:
    case kPowerDiscardEggForCards:
      return 0.55f * static_cast<float>(std::max<int>(1, sp.power_keep_or_extra));
    case kPowerTradeWildFood:
      return 0.35f;
    case kPowerTuckFromDeckPaid:
      return 0.90f;
    case kPowerTuckFromHandThenDraw:
    case kPowerTuckFromHandThenLayOnThis:
    case kPowerTuckFromHandThenLayAny:
    case kPowerTuckFromHandThenGainFoodSupply:
    case kPowerTuckFromHandThenGainFoodChoice:
      return 1.45f;
    case kPowerMoveBirdIfRightmost:
      return 0.35f;
    case kPowerRepeatBrownPower:
      return 0.95f;
    case kPowerRepeatPredatorPower:
      return 0.55f;
    case kPowerPinkLayEggOnNest:
    case kPowerPinkPlayBirdTuck:
    case kPowerPinkGainFoodCache:
      return 0.85f;
    case kPowerPinkPredatorFeeder:
    case kPowerPinkPlayBirdGainFood:
      return 0.65f;
    default:
      return 1.20f;
  }
}

bool bird_can_help_bonus(const BonusSpec& bs, const BirdSpec& sp) noexcept {
  switch (bs.kind) {
    case kBonusBirdMask:
      return bs.MatchesBird(sp.id);
    case kBonusBirdsWith4PlusEggs:
      return sp.egg_limit >= 4;
    case kBonusMinHabitatBirds:
      return true;
    case kBonusBirdsWith1PlusEggs:
      return sp.egg_limit >= 1;
    case kBonusHandSizeAtEnd:
      return false;
  }
  return false;
}

int count_qualifying_for_bonus(const WingspanData& d, int player, int bonus_id) noexcept {
  const auto& bs = kBonusSpecs[at(bonus_id)];
  switch (bs.kind) {
    case kBonusBirdMask: {
      int cnt = 0;
      for (int h = 0; h < kNumHabitats; ++h) {
        for (int c = 0; c < d.hab_count[at(player)][at(h)]; ++c) {
          const int b = d.slot_bird[at(player)][at(h)][at(c)];
          if (b >= 0 && bs.MatchesBird(b)) cnt++;
        }
      }
      return cnt;
    }
    case kBonusBirdsWith4PlusEggs: {
      int cnt = 0;
      for (int h = 0; h < kNumHabitats; ++h) {
        for (int c = 0; c < d.hab_count[at(player)][at(h)]; ++c) {
          if (d.slot_eggs[at(player)][at(h)][at(c)] >= 4) cnt++;
        }
      }
      return cnt;
    }
    case kBonusMinHabitatBirds:
      return std::min({static_cast<int>(d.hab_count[at(player)][0]),
                       static_cast<int>(d.hab_count[at(player)][1]),
                       static_cast<int>(d.hab_count[at(player)][2])});
    case kBonusBirdsWith1PlusEggs: {
      int cnt = 0;
      for (int h = 0; h < kNumHabitats; ++h) {
        for (int c = 0; c < d.hab_count[at(player)][at(h)]; ++c) {
          if (d.slot_eggs[at(player)][at(h)][at(c)] >= 1) cnt++;
        }
      }
      return cnt;
    }
    case kBonusHandSizeAtEnd:
      return static_cast<int>(d.hand_count[at(player)]);
  }
  return 0;
}

bool bird_can_help_goal(const GoalSpec& gs, const BirdSpec& sp, int placed_hab = -1) noexcept {
  switch (gs.kind) {
    case kGoalEggsInNest:
    case kGoalNestBirdsWithEggs:
      return sp.egg_limit > 0 && NestMatches(sp.nest, gs.target_nest);
    case kGoalBirdsInHabitat:
      return placed_hab >= 0 ? (placed_hab == static_cast<int>(gs.target_habitat))
                             : sp.CanLiveIn(gs.target_habitat);
    case kGoalTotalBirds:
      return true;
    case kGoalEggsInHabitat:
      return sp.egg_limit > 0 &&
             (placed_hab >= 0 ? (placed_hab == static_cast<int>(gs.target_habitat))
                              : sp.CanLiveIn(gs.target_habitat));
    case kGoalSetsOfEggs3Habitats:
      return sp.egg_limit > 0;
  }
  return false;
}

// Compute minimum extra food needed (0 if affordable) and 2-for-1 overpay tokens if affordable.
void eval_food_cost_fit(const std::array<std::int8_t, kNumFoods>& have, const BirdSpec& sp,
                        int* out_deficit, int* out_overpay) noexcept {
  int total_have = 0;
  for (int f = 0; f < kNumFoods; ++f) total_have += std::max<int>(0, have[at(f)]);
  if (sp.total_food_cost <= 0) {
    *out_deficit = 0;
    *out_overpay = 0;
    return;
  }
  if (sp.is_or_cost) {
    bool has_exact = false;
    for (int f = 0; f < kNumFoods; ++f) {
      if (sp.food_cost[at(f)] > 0 && have[at(f)] > 0) has_exact = true;
    }
    if (has_exact) {
      *out_deficit = 0;
      *out_overpay = 0;
    } else if (total_have >= 2) {
      *out_deficit = 0;
      *out_overpay = 1;
    } else {
      *out_deficit = 1;
      *out_overpay = 0;
    }
    return;
  }
  int rem_tokens = 0;
  int unmet_specific = 0;
  for (int f = 0; f < kNumFoods; ++f) {
    const int req = sp.food_cost[at(f)];
    const int hv = std::max<int>(0, have[at(f)]);
    const int use = std::min(req, hv);
    unmet_specific += (req - use);
    rem_tokens += (hv - use);
  }
  const int tokens_needed = 2 * unmet_specific + static_cast<int>(sp.wild_food_cost);
  if (rem_tokens >= tokens_needed) {
    *out_deficit = 0;
    *out_overpay = unmet_specific;
  } else {
    *out_deficit = std::max(1, (tokens_needed - rem_tokens + 1) / 2);
    *out_overpay = unmet_specific;
  }
}

struct PlayerEvalSummary {
  int total_food = 0;
  int total_birds = 0;
  int total_eggs = 0;
  int total_egg_cap = 0;
  int rem_egg_cap = 0;
  std::array<int, 5> nest_counts{};
  std::array<int, 3> color_counts{};  // Brown, Pink, White
  std::array<int, kNumHabitats> row_brown_count{};
  std::array<int, kNumHabitats> row_pink_count{};
  std::array<int, kNumHabitats> row_eggs{};
  std::array<int, kNumHabitats> row_egg_room{};
  std::array<int, kNumHabitats> row_birds_vp{};
  std::array<float, kNumHabitats> row_brown_ev{};
  std::array<float, kNumHabitats> row_total_ev{};
  float grassland_egg_yield = 2.0f;

  // 1) Live public on-board VP breakdown
  int birds_vp = 0;
  int eggs_vp = 0;
  int cached_vp = 0;
  int tucked_vp = 0;
  int scored_goals_vp = 0;
  int public_vp_total = 0;

  // 2) Unrealized current & future round-end goal VP
  float cur_round_goal_vp = 0.0f;
  int cur_round_goal_prog = 0;
  float future_rounds_goal_vp = 0.0f;
  float unrealized_goals_vp = 0.0f;

  // 3) Unrealized bonus card VP (exact + near-threshold for me; public empirical EV for opp)
  float unrealized_bonus_vp = 0.0f;
  float bonus_unlock_plus1_vp = 0.0f;
  float bonus_unlock_plus2_vp = 0.0f;
  int hand_matching_bonus_birds = 0;
  int tray_matching_bonus_birds = 0;

  // 4) Remaining action cubes latent engine yield
  int eff_cubes_in_round = 0;
  int total_rem_turns_game = 0;
  int row_rem_fut_turns = 0;
  float best_row_yield = 0.0f;
  float remaining_engine_vp = 0.0f;
  float full_game_engine_vp = 0.0f;

  // 5) Total projected VP & advanced engine rates
  float total_projected_vp = 0.0f;
  float true_full_game_projected_vp = 0.0f;
  float food_gen_rate = 0.0f;
  float card_draw_rate = 0.0f;
  float tuck_cache_uncapped_rate = 0.0f;
  float egg_cap_overflow_risk = 0.0f;
  float expected_pink_triggers_left = 0.0f;
  bool has_forest_food_brown = false;
  int predator_count = 0;
  int playable_hand_birds = 0;
  int planned_hand_birds = 0;
};

inline int rem_future_main_turns(const WingspanData& d, const PlayerEvalSummary& s_p, int p) noexcept;

PlayerEvalSummary summarize_player_board(const WingspanState& st, int p,
                                         const std::array<std::int8_t, kNumFoods>& eff_food,
                                         const PredatorContext& pred_ctx) noexcept {
  const auto& d = st.data;
  PlayerEvalSummary s{};
  for (int f = 0; f < kNumFoods; ++f) s.total_food += std::max<int>(0, eff_food[at(f)]);

  float grass_brown_eggs = 0.0f;
  float forest_brown_food = 0.0f;
  float wetland_brown_draw = 0.0f;
  std::array<float, kNumHabitats> row_uncapped_vp{};
  for (int h = 0; h < kNumHabitats; ++h) {
    const int n = d.hab_count[at(p)][at(h)];
    s.total_birds += n;
    float best_repeatable = 0.0f;
    int repeat_brown_cnt = 0;
    for (int c = 0; c < n; ++c) {
      const int b = d.slot_bird[at(p)][at(h)][at(c)];
      if (b < 0) continue;
      const auto& sp = kBirdSpecs[at(b)];
      if (sp.is_predator) s.predator_count++;
      const int eg = d.slot_eggs[at(p)][at(h)][at(c)];
      const int ca = d.slot_cached[at(p)][at(h)][at(c)];
      const int tu = d.slot_tucked[at(p)][at(h)][at(c)];
      const int room = std::max(0, static_cast<int>(sp.egg_limit) - eg);
      s.birds_vp += sp.vp;
      s.eggs_vp += eg;
      s.cached_vp += ca;
      s.tucked_vp += tu;
      s.total_eggs += eg;
      s.total_egg_cap += sp.egg_limit;
      s.rem_egg_cap += room;
      s.row_eggs[at(h)] += eg;
      s.row_egg_room[at(h)] += room;
      s.row_birds_vp[at(h)] += (sp.vp + eg + ca + tu);
      if (sp.nest >= kNestBowl && sp.nest <= kNestWild) s.nest_counts[at(sp.nest)]++;
      if (sp.power_color == kColorBrown && sp.power_kind != kPowerNone) {
        s.color_counts[0]++;
        s.row_brown_count[at(h)]++;
        const auto pk = sp.power_kind;
        const float amt = std::max(1.0f, static_cast<float>(sp.power_amount));
        if (h == kHabForest &&
            (pk == kPowerGainFoodSupply || pk == kPowerGainDieAny || pk == kPowerAllPlayersGainFood ||
             pk == kPowerEachPlayerGainsDieChooseOrder || pk == kPowerTradeWildFood ||
             pk == kPowerDiscardEggForWild || pk == kPowerTuckFromHandThenGainFoodSupply ||
             pk == kPowerTuckFromHandThenGainFoodChoice || pk == kPowerGainFoodFeeder ||
             pk == kPowerGainFoodFeederChoice)) {
          s.has_forest_food_brown = true;
          forest_brown_food += 0.75f * amt;
        }
        if (h == kHabWetland &&
            (pk == kPowerDrawCards || pk == kPowerDrawCardsThenDiscardEot || pk == kPowerAllPlayersDraw ||
             pk == kPowerFewestWetlandDrawsCard || pk == kPowerDiscardEggForCards ||
             pk == kPowerTuckFromHandThenDraw)) {
          wetland_brown_draw += amt;
        }
        if (pk == kPowerCacheFoodSupply || pk == kPowerRollNotInFeederCache || pk == kPowerPredatorHunt ||
            pk == kPowerGainFoodFeederMayCache ||
            (pk >= kPowerTuckFromDeckPaid && pk <= kPowerTuckFromHandThenGainFoodChoice)) {
          row_uncapped_vp[at(h)] += per_activation_power_ev(sp, pred_ctx);
        }
        if (h == kHabGrassland &&
            (sp.power_kind >= kPowerLayEggOnThis && sp.power_kind <= kPowerAllPlayersLayEggOnNest)) {
          grass_brown_eggs += std::max(1.0f, static_cast<float>(sp.power_amount));
        }
        if (sp.power_kind == kPowerRepeatBrownPower) {
          repeat_brown_cnt++;
        } else {
          const float ev = per_activation_power_ev(sp, pred_ctx);
          s.row_brown_ev[at(h)] += ev;
          best_repeatable = std::max(best_repeatable, ev);
        }
      } else if (sp.power_color == kColorPink && sp.power_kind != kPowerNone) {
        s.color_counts[1]++;
        s.row_pink_count[at(h)]++;
      } else if (sp.power_color == kColorWhite && sp.power_kind != kPowerNone) {
        s.color_counts[2]++;
      }
    }
    if (repeat_brown_cnt > 0) {
      s.row_brown_ev[at(h)] += static_cast<float>(repeat_brown_cnt) * std::max(0.4f, best_repeatable);
    }
  }
  const int n_forest = std::clamp<int>(d.hab_count[at(p)][kHabForest], 0, kMaxHabitatSlots);
  const int n_wetland = std::clamp<int>(d.hab_count[at(p)][kHabWetland], 0, kMaxHabitatSlots);
  const float forest_trade = (kHabitatCanTrade[kHabForest][at(n_forest)] != 0 && d.hand_count[at(p)] >= 1) ? 0.6f : 0.0f;
  const float wetland_trade = (kHabitatCanTrade[kHabWetland][at(n_wetland)] != 0 && s.total_eggs >= 1) ? 0.6f : 0.0f;
  s.food_gen_rate = static_cast<float>(kHabitatBaseYield[kHabForest][at(n_forest)]) + forest_trade + forest_brown_food;
  s.card_draw_rate = static_cast<float>(kHabitatBaseYield[kHabWetland][at(n_wetland)]) + wetland_trade + wetland_brown_draw;
  s.tuck_cache_uncapped_rate = std::max({row_uncapped_vp[0], row_uncapped_vp[1], row_uncapped_vp[2]});

  const int n_grass = std::clamp<int>(d.hab_count[at(p)][kHabGrassland], 0, kMaxHabitatSlots);
  const float grass_trade = (kHabitatCanTrade[kHabGrassland][at(n_grass)] != 0 && s.total_food >= 1) ? 1.0f : 0.0f;
  s.grassland_egg_yield = static_cast<float>(kHabitatBaseYield[kHabGrassland][at(n_grass)]) + grass_trade + grass_brown_eggs;
  const float grass_cap_sat =
      std::clamp(static_cast<float>(s.rem_egg_cap) / std::max(1.0f, 2.0f * s.grassland_egg_yield), 0.0f, 1.0f);

  for (int h = 0; h < kNumHabitats; ++h) {
    const int n = std::clamp<int>(d.hab_count[at(p)][at(h)], 0, kMaxHabitatSlots);
    const float base_w = (h == kHabForest) ? 0.55f : ((h == kHabGrassland) ? 0.90f : 0.45f);
    float base_ev = static_cast<float>(kHabitatBaseYield[at(h)][at(n)]) * base_w;
    float brown_ev = s.row_brown_ev[at(h)];
    if (h == kHabGrassland) {
      const float sat_scale = 0.20f + 0.80f * grass_cap_sat;
      base_ev *= sat_scale;
      brown_ev = (brown_ev - grass_brown_eggs) + grass_brown_eggs * sat_scale;
    }
    s.row_total_ev[at(h)] = base_ev + brown_ev;
    s.best_row_yield = std::max(s.best_row_yield, s.row_total_ev[at(h)]);
  }

  const int settled = d.terminal ? kNumRounds : std::clamp<int>(d.round, 0, kNumRounds);
  for (int r = 0; r < settled; ++r) s.scored_goals_vp += d.round_goal_pts[at(p)][at(r)];
  s.public_vp_total = s.birds_vp + s.eggs_vp + s.cached_vp + s.tucked_vp + s.scored_goals_vp;
  return s;
}

// Informed public-only opponent bonus concentration estimator (0 hidden-state reads!).
float estimate_opp_public_bonus_vp(const WingspanData& d, int me, int opp_total_birds,
                                   int opp_rem_turns, const WingspanBeliefMemory* mem,
                                   std::array<float, kNumBonuses>* out_weights) noexcept {
  out_weights->fill(0.0f);
  const int opp = 1 - me;
  const int opp_bn_cnt = std::max<int>(0, d.bonus_count[at(opp)]);
  if (d.phase == kPhaseSetup) return kOppEmpiricalBonusEv;
  if (opp_bn_cnt <= 0) return 0.0f;

  int enabled_birds = 0;
  for (int b = 0; b < kNumBirds; ++b) if (d.is_bird_enabled(b)) ++enabled_birds;
  const float inv_en = (enabled_birds > 0) ? (1.0f / static_cast<float>(enabled_birds)) : (1.0f / 175.0f);

  float w_sum = 0.0f;
  std::array<float, kNumBonuses> est_card_vp{};
  for (int bn = 0; bn < kNumBonuses; ++bn) {
    if (!d.is_bonus_enabled(bn)) continue;
    if (d.bonus_has_card[at(me)][at(bn)] == 1 || d.seen_discarded_bonuses[at(me)][at(bn)] == 1) continue;
    bool me_offer = false;
    for (int i = 0; i < kStartDealBonuses; ++i) if (d.setup_dealt_bonuses[at(me)][at(i)] == bn) me_offer = true;
    for (int i = 0; i < kMaxBonusDrawChoices; ++i) if (d.pending_bonus_choices[at(me)][at(i)] == bn) me_offer = true;
    if (me_offer) continue;

    const auto& bs = kBonusSpecs[at(bn)];
    const int q = count_qualifying_for_bonus(d, opp, bn);
    const float cur_vp = static_cast<float>(bs.ScoreCount(q));
    float p0 = static_cast<float>(bs.eligible_deck_count) * inv_en;
    if (bs.kind == kBonusBirdsWith4PlusEggs) p0 = 0.30f;
    else if (bs.kind == kBonusBirdsWith1PlusEggs) p0 = 0.65f;
    else if (bs.kind == kBonusMinHabitatBirds) p0 = 0.33f;
    else if (bs.kind == kBonusHandSizeAtEnd) p0 = 0.25f;

    const float n_bd = static_cast<float>(opp_total_birds);
    const float z = (n_bd > 0.0f && p0 > 0.0f)
                        ? ((static_cast<float>(q) - n_bd * p0) /
                           std::sqrt(n_bd * p0 * std::max(0.05f, 1.0f - p0) + 0.5f))
                        : 0.0f;
    float beh = 0.0f;
    if (mem && bs.kind == kBonusBirdMask) {
      beh += 0.35f * static_cast<float>(mem->tray_bonus_matches[at(opp)][at(bn)]);
      beh -= 0.25f * static_cast<float>(mem->tray_passed_affordable_bonus[at(opp)][at(bn)]);
    }
    const float score_logit = std::clamp(0.45f * std::max(0.0f, z) + beh + 0.12f * (cur_vp - kBonusGmExpectedVp[at(bn)]),
                                         -2.0f, 3.0f);
    const float w = std::exp(score_logit);
    (*out_weights)[at(bn)] = w;
    w_sum += w;
    const float rem_frac = std::clamp(static_cast<float>(opp_rem_turns) / 26.0f, 0.0f, 1.0f);
    est_card_vp[at(bn)] = std::max(cur_vp, cur_vp * (1.0f - 0.55f * rem_frac) +
                                               (kBonusGmExpectedVp[at(bn)] + 0.55f * std::max(0.0f, z)) * rem_frac);
  }
  if (w_sum <= 1e-6f) return static_cast<float>(opp_bn_cnt) * kOppEmpiricalBonusEv;
  float ev_one = 0.0f;
  for (int bn = 0; bn < kNumBonuses; ++bn) {
    (*out_weights)[at(bn)] /= w_sum;
    ev_one += (*out_weights)[at(bn)] * est_card_vp[at(bn)];
  }
  return static_cast<float>(opp_bn_cnt) * std::clamp(ev_one, 2.5f, 9.5f);
}

void finalize_eval_pair(const WingspanState& st, int me, const WingspanBeliefMemory* mem,
                        const PredatorContext& pred_ctx, PlayerEvalSummary& me_s,
                        PlayerEvalSummary& opp_s,
                        std::array<float, kNumBonuses>* opp_bonus_weights) noexcept {
  const auto& d = st.data;
  const int opp = 1 - me;

  // 2) Unrealized current & future round-end goal VP (100% public tableau evaluation)
  if (!d.terminal) {
    const int r0 = std::clamp<int>(d.round, 0, kNumRounds - 1);
    for (int r = r0; r < kNumRounds; ++r) {
      const int gid = d.round_goals[at(r)];
      if (gid < 0 || gid >= kNumGoals) continue;
      const int p_me = st.eval_goal_progress(me, gid);
      const int p_opp = st.eval_goal_progress(opp, gid);
      const auto [v_me, v_opp] = ScoreGoal2P(d.goal_board_type, r, gid, p_me, p_opp);
      if (r == r0) {
        me_s.cur_round_goal_vp = static_cast<float>(v_me);
        opp_s.cur_round_goal_vp = static_cast<float>(v_opp);
        me_s.cur_round_goal_prog = p_me;
        opp_s.cur_round_goal_prog = p_opp;
      } else {
        me_s.future_rounds_goal_vp += static_cast<float>(v_me);
        opp_s.future_rounds_goal_vp += static_cast<float>(v_opp);
      }
    }
    me_s.unrealized_goals_vp = me_s.cur_round_goal_vp + me_s.future_rounds_goal_vp;
    opp_s.unrealized_goals_vp = opp_s.cur_round_goal_vp + opp_s.future_rounds_goal_vp;
  }

  int future_cubes = 0;
  if (!d.terminal && d.phase != kPhaseSetup) {
    for (int r = std::max<int>(0, d.round) + 1; r < kNumRounds; ++r) future_cubes += kTurnsPerRound[at(r)];
  }
  const int opp_rem_turns = d.terminal ? 0 : (d.phase == kPhaseSetup ? kTotalTurnsPerPlayer
                                                                     : (std::max<int>(0, d.cubes_left[at(opp)]) + future_cubes));

  // 3) Unrealized bonus card VP: exact + setup-commit-aware for me, public concentration EV for opp
  if (d.phase == kPhaseSetup) {
    const int c0 = d.pending_commits[at(me)][0];
    const int c2 = d.pending_commits[at(me)][2];
    float best_bn_ev = 0.0f;
    for (int i = 0; i < kStartDealBonuses; ++i) {
      const int bn = d.setup_dealt_bonuses[at(me)][at(i)];
      if (bn < 0 || bn >= kNumBonuses) continue;
      if (c2 > 0 && (c2 - 1) != bn) continue;
      int kept_m = 0;
      for (int s = 0; s < kStartDealBirds; ++s) {
        if (c0 > 0 && (((c0 - 1) >> s) & 1) == 0) continue;
        const int sb = d.setup_dealt_birds[at(me)][at(s)];
        if (sb >= 0 && bird_can_help_bonus(kBonusSpecs[at(bn)], kBirdSpecs[at(sb)])) ++kept_m;
      }
      const float ev = std::max(kBonusGmExpectedVp[at(bn)], static_cast<float>(kBonusSpecs[at(bn)].ScoreCount(kept_m)));
      best_bn_ev = std::max(best_bn_ev, ev);
    }
    me_s.unrealized_bonus_vp = (best_bn_ev > 0.0f) ? best_bn_ev : kOppEmpiricalBonusEv;
    opp_s.unrealized_bonus_vp = estimate_opp_public_bonus_vp(d, me, opp_s.total_birds, opp_rem_turns, mem, opp_bonus_weights);
  } else {
    for (int bn = 0; bn < kNumBonuses; ++bn) {
      if (d.bonus_has_card[at(me)][at(bn)] != 1) continue;
      const auto& bs = kBonusSpecs[at(bn)];
      const int qual = count_qualifying_for_bonus(d, me, bn);
      const int cur_vp = bs.ScoreCount(qual);
      me_s.unrealized_bonus_vp += static_cast<float>(cur_vp);
      int hand_m = 0;
      for (int b = 0; b < kNumBirds; ++b) {
        if ((d.hand_has_bird[at(me)][at(b)] == 1 || (d.turn_owner == me && d.pending_bird == b)) &&
            bird_can_help_bonus(bs, kBirdSpecs[at(b)])) {
          hand_m++;
        }
      }
      int tray_m = 0;
      for (int i = 0; i < kTraySize; ++i) {
        const int tb = d.tray_birds[at(i)];
        if (tb >= 0 && bird_can_help_bonus(bs, kBirdSpecs[at(tb)])) tray_m++;
      }
      me_s.hand_matching_bonus_birds += hand_m;
      me_s.tray_matching_bonus_birds += tray_m;
      const int avail = hand_m + tray_m;
      if (avail >= 1) me_s.bonus_unlock_plus1_vp += static_cast<float>(bs.ScoreCount(qual + 1) - cur_vp);
      if (avail >= 2) me_s.bonus_unlock_plus2_vp += static_cast<float>(bs.ScoreCount(qual + 2) - cur_vp);
    }
    opp_s.unrealized_bonus_vp = estimate_opp_public_bonus_vp(d, me, opp_s.total_birds, opp_rem_turns, mem, opp_bonus_weights);
  }
  auto fill_engine = [&](int p, PlayerEvalSummary& s) {
    if (d.terminal) {
      s.eff_cubes_in_round = 0;
      s.total_rem_turns_game = 0;
    } else if (d.phase == kPhaseSetup) {
      s.eff_cubes_in_round = kTurnsPerRound[0];
      s.total_rem_turns_game = kTotalTurnsPerPlayer;
    } else {
      s.eff_cubes_in_round = std::max<int>(0, d.cubes_left[at(p)]);
      s.total_rem_turns_game = s.eff_cubes_in_round + future_cubes;
    }
    s.remaining_engine_vp = static_cast<float>(s.eff_cubes_in_round) * s.best_row_yield;
    s.full_game_engine_vp = static_cast<float>(s.total_rem_turns_game) * s.best_row_yield;
    s.row_rem_fut_turns = rem_future_main_turns(d, s, p);
    s.total_projected_vp = static_cast<float>(s.public_vp_total) + s.unrealized_goals_vp +
                           s.unrealized_bonus_vp + s.remaining_engine_vp;
    s.true_full_game_projected_vp = static_cast<float>(s.public_vp_total) + s.unrealized_goals_vp +
                                    s.unrealized_bonus_vp + s.full_game_engine_vp;
    const float sum_rev = std::max(0.5f, s.row_total_ev[0] + s.row_total_ev[1] + s.row_total_ev[2]);
    const float exp_grass_acts = std::max(0.28f * static_cast<float>(s.total_rem_turns_game),
                                          static_cast<float>(s.total_rem_turns_game) * (s.row_total_ev[kHabGrassland] / sum_rev));
    s.egg_cap_overflow_risk = std::clamp((s.grassland_egg_yield * exp_grass_acts - static_cast<float>(s.rem_egg_cap)) / 10.0f,
                                         0.0f, 2.5f);
  };
  fill_engine(me, me_s);
  fill_engine(opp, opp_s);

  auto fill_pink_ev = [&](int p, PlayerEvalSummary& s, const PlayerEvalSummary& oth_s) {
    const int q = 1 - p;
    const float q_rem = static_cast<float>(oth_s.total_rem_turns_game);
    if (q_rem <= 0.0f) return;
    float pink_ev = 0.0f;
    for (int h = 0; h < kNumHabitats; ++h) {
      for (int c = 0; c < d.hab_count[at(p)][at(h)]; ++c) {
        const int b = d.slot_bird[at(p)][at(h)][at(c)];
        if (b < 0) continue;
        const auto& sp = kBirdSpecs[at(b)];
        if (sp.power_color != kColorPink || sp.power_kind == kPowerNone) continue;
        const bool pk_used = (d.pink_used[at(p)][at(h)][at(c)] != 0);
        float p_trig = 0.20f;
        if (sp.power_kind == kPowerPinkLayEggOnNest) {
          p_trig = std::clamp(0.22f + 0.07f * static_cast<float>(d.hab_count[at(q)][kHabGrassland]), 0.20f, 0.55f);
        } else if (sp.power_kind == kPowerPinkGainFoodCache) {
          p_trig = 0.26f;
        } else if (sp.power_kind == kPowerPinkPredatorFeeder) {
          p_trig = (oth_s.predator_count > 0) ? 0.34f : 0.06f;
        } else if (sp.power_kind == kPowerPinkPlayBirdGainFood || sp.power_kind == kPowerPinkPlayBirdTuck) {
          int open_slots = 0;
          for (int th = 0; th < kNumHabitats; ++th) {
            if (sp.power_habitat == kHabNone || static_cast<int>(sp.power_habitat) == th) {
              open_slots += std::max(0, kMaxHabitatSlots - static_cast<int>(d.hab_count[at(q)][at(th)]));
            }
          }
          p_trig = (open_slots > 0) ? std::min(0.32f, 0.08f * static_cast<float>(open_slots)) : 0.0f;
        }
        const float cap_trigs = static_cast<float>(s.total_rem_turns_game + (pk_used ? 0 : 1));
        pink_ev += std::min(cap_trigs, p_trig * q_rem) * per_activation_power_ev(sp, pred_ctx);
      }
    }
    s.expected_pink_triggers_left = pink_ev;
  };
  fill_pink_ev(me, me_s, opp_s);
  fill_pink_ev(opp, opp_s, me_s);

  if (d.phase != kPhaseSetup && !d.terminal) {
    const auto forced_h = (d.turn_owner == me && d.phase == kPhasePowerPlayAdditionalBird)
                              ? static_cast<Habitat>(d.pending_forced_hab)
                              : kHabNone;
    for (int b = 0; b < kNumBirds; ++b) {
      if (d.hand_has_bird[at(me)][at(b)] == 1 && can_play_bird_anywhere(st, me, b, forced_h)) {
        me_s.playable_hand_birds++;
      }
    }
    if (d.turn_owner == me &&
        (d.phase == kPhasePlayChooseHabitat || d.phase == kPhasePlayPayFood || d.phase == kPhasePlayPayEggs) &&
        d.pending_bird >= 0 && d.pending_bird < kNumBirds &&
        d.hand_has_bird[at(me)][at(d.pending_bird)] == 0) {
      me_s.playable_hand_birds++;
    }
  }
}

void write_bird_static_features(float* f, const BirdSpec& sp, int round_clamped,
                                const PredatorContext& pred_ctx,
                                float holder_white_bonus_ev = 0.0f) noexcept {
  f[0] = static_cast<float>(sp.vp) / 10.0f;
  f[1] = static_cast<float>(sp.egg_limit) / 6.0f;
  f[2] = (sp.wingspan_cm <= 0) ? 0.0f : std::min(2.5f, static_cast<float>(sp.wingspan_cm) / 100.0f);
  f[3] = (sp.wingspan_cm == 0) ? 1.0f : 0.0f;
  for (int h = 0; h < kNumHabitats; ++h) {
    if (sp.CanLiveIn(static_cast<Habitat>(h))) f[4 + h] = 1.0f;
  }
  f[7] = (popcount_u8(sp.habitat_mask) > 1) ? 1.0f : 0.0f;
  if (sp.nest >= kNestBowl && sp.nest <= kNestNone) f[8 + static_cast<int>(sp.nest)] = 1.0f;
  for (int fd = 0; fd < kNumFoods; ++fd) f[14 + fd] = static_cast<float>(sp.food_cost[at(fd)]) / 3.0f;
  f[19] = static_cast<float>(sp.wild_food_cost) / 3.0f;
  f[20] = static_cast<float>(sp.total_food_cost) / 3.0f;
  f[21] = sp.is_or_cost ? 1.0f : 0.0f;
  f[22] = sp.is_flocking ? 1.0f : 0.0f;
  f[23] = sp.is_predator ? 1.0f : 0.0f;
  f[24] = sp.is_swift_start ? 1.0f : 0.0f;
  if (sp.power_color >= kColorNone && sp.power_color <= kColorWhite) {
    f[25 + static_cast<int>(sp.power_color)] = 1.0f;
  }

  const auto pk = sp.power_kind;
  const bool is_food_p =
      (pk >= kPowerGainFoodSupply && pk <= kPowerGainDieAny) || pk == kPowerAllPlayersGainFood ||
      pk == kPowerEachPlayerGainsDieChooseOrder || pk == kPowerFewestForestGainsDie ||
      pk == kPowerDiscardEggForWild || pk == kPowerTradeWildFood ||
      pk == kPowerPinkPlayBirdGainFood || pk == kPowerGainAllFoodFeeder;
  const bool is_cache_p =
      pk == kPowerCacheFoodSupply || pk == kPowerRollNotInFeederCache || pk == kPowerPredatorHunt ||
      pk == kPowerGainFoodFeederMayCache || pk == kPowerPinkPredatorFeeder || pk == kPowerPinkGainFoodCache;
  const bool is_egg_p =
      (pk >= kPowerLayEggOnThis && pk <= kPowerAllPlayersLayEggOnNest) ||
      pk == kPowerPinkLayEggOnNest || pk == kPowerLayEggAllNest;
  const bool is_draw_p =
      (pk >= kPowerDrawCards && pk <= kPowerAllPlayersDraw) || pk == kPowerFewestWetlandDrawsCard ||
      pk == kPowerDiscardEggForCards || (pk >= kPowerDrawBonusKeep && pk <= kPowerDrawNPlusOneDraft);
  const bool is_tuck_p =
      (pk >= kPowerTuckFromDeckPaid && pk <= kPowerTuckFromHandThenGainFoodChoice) ||
      pk == kPowerPinkPlayBirdTuck;
  const bool is_tempo_p =
      (pk >= kPowerMoveBirdIfRightmost && pk <= kPowerRepeatPredatorPower) ||
      pk == kPowerPlayAdditionalBird || pk == kPowerPlayAdditionalBirdHere;
  const bool is_shared_p =
      pk == kPowerAllPlayersLayEggOnNest || pk == kPowerAllPlayersDraw ||
      pk == kPowerAllPlayersGainFood || pk == kPowerEachPlayerGainsDieChooseOrder ||
      pk == kPowerDrawNPlusOneDraft;

  f[29] = is_food_p ? 1.0f : 0.0f;
  f[30] = is_cache_p ? 1.0f : 0.0f;
  f[31] = is_egg_p ? 1.0f : 0.0f;
  f[32] = is_draw_p ? 1.0f : 0.0f;
  f[33] = is_tuck_p ? 1.0f : 0.0f;
  f[34] = is_tempo_p ? 1.0f : 0.0f;
  f[35] = is_shared_p ? 1.0f : 0.0f;
  f[36] = static_cast<float>(sp.power_amount) / 5.0f;
  f[37] = per_activation_power_ev(sp, pred_ctx) / 3.0f;
  f[38] = kBirdGmPriorVp[at(sp.id)][at(round_clamped)] / 10.0f;
  f[39] = kBirdGmMargin[at(sp.id)][at(round_clamped)] / 10.0f;

  // Intrinsic bonus-card eligibility tags [74..85] shared across all bird token types.
  const int bid = sp.id;
  f[74] = kBonusSpecs[0].MatchesBird(bid) ? 1.0f : 0.0f;   // Anatomist
  f[75] = kBonusSpecs[5].MatchesBird(bid) ? 1.0f : 0.0f;   // Cartographer
  f[76] = kBonusSpecs[12].MatchesBird(bid) ? 1.0f : 0.0f;  // Historian
  f[77] = kBonusSpecs[18].MatchesBird(bid) ? 1.0f : 0.0f;  // Photographer
  f[78] = kBonusSpecs[1].MatchesBird(bid) ? 1.0f : 0.0f;   // Backyard Birder
  f[79] = kBonusSpecs[3].MatchesBird(bid) ? 1.0f : 0.0f;   // Bird Feeder (seed-cost)
  f[80] = kBonusSpecs[10].MatchesBird(bid) ? 1.0f : 0.0f;  // Food Web Expert (inv-only)
  f[81] = kBonusSpecs[15].MatchesBird(bid) ? 1.0f : 0.0f;  // Omnivore Specialist (wild-cost)
  f[82] = kBonusSpecs[17].MatchesBird(bid) ? 1.0f : 0.0f;  // Passerine Specialist (<=30cm)
  f[83] = kBonusSpecs[23].MatchesBird(bid) ? 1.0f : 0.0f;  // Viticulturalist (fruit-cost)
  f[84] = (popcount_u8(sp.habitat_mask) == 1) ? 1.0f : 0.0f;  // Single-habitat (Forester/Prairie/Wetland)
  const int qual_bn_cnt = popcount_u32(sp.bonus_mask) + (sp.egg_limit >= 4 ? 1 : 0) + (sp.egg_limit >= 1 ? 1 : 0);
  f[85] = static_cast<float>(qual_bn_cnt) / 10.0f;
  f[86] = (sp.power_kind == kPowerDrawBonusKeep) ? (holder_white_bonus_ev / 8.0f) : 0.0f;
}

bool can_reach_food_with_feeder_supply(const WingspanData& d, int p,
                                       const std::array<std::int8_t, kNumFoods>& have,
                                       const BirdSpec& sp,
                                       const std::array<int, kNumDieFaces>& feeder_face_cnt) noexcept {
  int def0 = 0, ovp0 = 0;
  eval_food_cost_fit(have, sp, &def0, &ovp0);
  if (def0 == 0) return true;
  if (d.feeder_count <= 0) return false;
  const int col_f = std::clamp<int>(d.hab_count[at(p)][kHabForest], 0, kMaxHabitatSlots);
  const int max_take = std::min<int>(
      std::max<int>(0, d.feeder_count),
      kHabitatBaseYield[kHabForest][at(col_f)] +
          ((kHabitatCanTrade[kHabForest][at(col_f)] != 0 && d.hand_count[at(p)] >= 1) ? 1 : 0));
  if (max_take <= 0) return false;
  const int dual = feeder_face_cnt[at(kDieInvOrSeed)];
  for (int k = 0; k <= dual; ++k) {
    std::array<int, kNumFoods> avail{};
    for (int fd = 0; fd < kNumFoods; ++fd) avail[at(fd)] = feeder_face_cnt[at(fd)];
    avail[kFoodInvertebrate] += k;
    avail[kFoodSeed] += (dual - k);
    auto aug = have;
    int rem = max_take;
    if (sp.is_or_cost) {
      for (int fd = 0; fd < kNumFoods && rem > 0; ++fd) {
        if (sp.food_cost[at(fd)] > 0 && avail[at(fd)] > 0) {
          aug[at(fd)]++;
          avail[at(fd)]--;
          rem--;
          break;
        }
      }
    } else {
      for (int fd = 0; fd < kNumFoods && rem > 0; ++fd) {
        const int need = std::max(0, static_cast<int>(sp.food_cost[at(fd)]) - std::max<int>(0, aug[at(fd)]));
        const int take = std::min({rem, need, avail[at(fd)]});
        aug[at(fd)] = static_cast<std::int8_t>(aug[at(fd)] + take);
        avail[at(fd)] -= take;
        rem -= take;
      }
    }
    for (int fd = 0; fd < kNumFoods && rem > 0; ++fd) {
      const int take = std::min(rem, avail[at(fd)]);
      aug[at(fd)] = static_cast<std::int8_t>(aug[at(fd)] + take);
      rem -= take;
    }
    int def1 = 0, ovp1 = 0;
    eval_food_cost_fit(aug, sp, &def1, &ovp1);
    if (def1 == 0) return true;
  }
  return false;
}

bool is_premier_engine_bird(const BirdSpec& sp, const PredatorContext& pred_ctx) noexcept {
  const int b = sp.id;
  if (b == kBannedChihuahuanRaven || b == kBannedCommonRaven || b == kBannedFranklinsGull ||
      b == kBannedKilldeer || b == kBannedWoodDuck) {
    return true;
  }
  if (sp.power_color == kColorPink && sp.power_kind != kPowerNone) return true;
  if (sp.power_kind == kPowerRepeatBrownPower || sp.power_kind == kPowerPlayAdditionalBird ||
      sp.power_kind == kPowerPlayAdditionalBirdHere || sp.power_kind == kPowerDrawBonusKeep) {
    return true;
  }
  return (sp.power_color == kColorBrown && per_activation_power_ev(sp, pred_ctx) >= 1.20f);
}

struct VirtualFoodPool {
  std::array<int, kNumFoods> specific{};
  int any_food = 0;

  void eval_fit(const BirdSpec& sp, int* out_def, int* out_ovp) const noexcept {
    int tot = any_food;
    for (int f = 0; f < kNumFoods; ++f) tot += std::max(0, specific[at(f)]);
    if (sp.total_food_cost <= 0) {
      *out_def = 0;
      *out_ovp = 0;
      return;
    }
    if (sp.is_or_cost) {
      bool has_exact = (any_food > 0);
      for (int f = 0; f < kNumFoods; ++f) {
        if (sp.food_cost[at(f)] > 0 && specific[at(f)] > 0) has_exact = true;
      }
      if (has_exact) {
        *out_def = 0;
        *out_ovp = 0;
      } else if (tot >= 2) {
        *out_def = 0;
        *out_ovp = 1;
      } else {
        *out_def = 1;
        *out_ovp = 0;
      }
      return;
    }
    int rem_spec = 0;
    int unmet = 0;
    for (int f = 0; f < kNumFoods; ++f) {
      const int req = sp.food_cost[at(f)];
      const int hv = std::max(0, specific[at(f)]);
      const int use = std::min(req, hv);
      unmet += (req - use);
      rem_spec += (hv - use);
    }
    const int use_any_spec = std::min(unmet, any_food);
    unmet -= use_any_spec;
    const int rem_any = any_food - use_any_spec;
    const int rem_tot = rem_spec + rem_any;
    const int tokens_needed = 2 * unmet + static_cast<int>(sp.wild_food_cost);
    if (rem_tot >= tokens_needed) {
      *out_def = 0;
      *out_ovp = unmet;
    } else {
      *out_def = std::max(1, (tokens_needed - rem_tot + 1) / 2);
      *out_ovp = unmet;
    }
  }

  void spend_for_bird(const BirdSpec& sp, int gained_food) noexcept {
    any_food += std::max(0, gained_food);
    if (sp.total_food_cost <= 0) return;
    auto spend_from_rem = [&](int n) noexcept {
      const int ua = std::min(n, any_food);
      any_food -= ua;
      n -= ua;
      while (n > 0) {
        int best_f = -1, best_v = 0;
        for (int f = 0; f < kNumFoods; ++f) {
          if (specific[at(f)] > best_v) {
            best_v = specific[at(f)];
            best_f = f;
          }
        }
        if (best_f < 0) break;
        specific[at(best_f)]--;
        n--;
      }
    };
    if (sp.is_or_cost) {
      int best_f = -1, best_v = 0;
      for (int f = 0; f < kNumFoods; ++f) {
        if (sp.food_cost[at(f)] > 0 && specific[at(f)] > best_v) {
          best_v = specific[at(f)];
          best_f = f;
        }
      }
      if (best_f >= 0) {
        specific[at(best_f)]--;
      } else if (any_food > 0) {
        any_food--;
      } else {
        spend_from_rem(2);
      }
      return;
    }
    int unmet = 0;
    for (int f = 0; f < kNumFoods; ++f) {
      const int req = sp.food_cost[at(f)];
      const int use = std::min(req, std::max(0, specific[at(f)]));
      specific[at(f)] -= use;
      unmet += (req - use);
    }
    const int ua_spec = std::min(unmet, any_food);
    any_food -= ua_spec;
    unmet -= ua_spec;
    spend_from_rem(2 * unmet + static_cast<int>(sp.wild_food_cost));
  }
};

struct BirdAllocResult {
  bool allocated_now = false;
  bool allocated_horizon = false;
  float dedup_b_delta = 0.0f;
  float dedup_cur_swing = 0.0f;
  float dedup_net_vp = 0.0f;
  bool dedup_cur_g = false;
  int dedup_fut_g = 0;
  bool dedup_unlocks_tier = false;
};

struct GreedyVirtualEnv {
  std::array<int, kNumHabitats> hab_count{};
  VirtualFoodPool food{};
  int eggs = 0;
  int rem_egg_cap = 0;
  int turns_rem = 0;
  float one_time_egg_jump_rem = 0.0f;
  int free_play_any = 0;
  std::array<int, kNumHabitats> free_play_hab{};
  std::array<int, kNumBonuses> bonus_qual{};
  std::array<int, kNumRounds> goal_prog{};
  std::array<int, kNumRounds> opp_goal_prog{};
};

inline int rem_future_main_turns(const WingspanData& d, const PlayerEvalSummary& s_p, int p) noexcept {
  if (d.terminal) return 0;
  if (d.phase == kPhaseSetup) return kTotalTurnsPerPlayer;
  if (d.phase == kPhaseMainTurn) return s_p.total_rem_turns_game;
  return std::max(0, s_p.total_rem_turns_game - (d.turn_owner == p ? 1 : 0));
}

inline bool player_has_play_opp(const WingspanData& d, const PlayerEvalSummary& s_p, int p) noexcept {
  if (d.terminal) return false;
  if (rem_future_main_turns(d, s_p, p) > 0) return true;
  if (d.turn_owner == p && d.phase == kPhasePowerPlayAdditionalBird) return true;
  if (d.turn_owner == p &&
      (d.phase == kPhasePlayChooseHabitat || d.phase == kPhasePlayPayFood || d.phase == kPhasePlayPayEggs) &&
      d.pending_bird >= 0) {
    return true;
  }
  return false;
}

inline bool tray_draw_and_play_budget(const WingspanData& d, const PlayerEvalSummary& s_p, int p,
                                      int* out_free_draws, int* out_fut_after) noexcept {
  *out_free_draws = 0;
  *out_fut_after = 0;
  if (d.terminal) return false;
  if (d.phase == kPhaseSetup) {
    *out_fut_after = kTotalTurnsPerPlayer;
    return true;
  }
  const int fut = rem_future_main_turns(d, s_p, p);
  const bool in_wetland_draw =
      (d.turn_owner == p && (d.phase == kPhaseDrawCards || d.phase == kPhaseTradePayEgg));
  if (in_wetland_draw) {
    *out_free_draws = std::max<int>(1, d.pending_count);
    *out_fut_after = fut;
    return fut >= 1;
  }
  *out_fut_after = fut;
  return fut >= 2;
}

inline void eval_bird_marginal_in_env(const WingspanData& d, int seat, int round_clamped,
                                      const BirdSpec& sp, int h,
                                      const std::array<bool, kNumBonuses>& active_bonus,
                                      const GreedyVirtualEnv& env,
                                      float* out_b_delta, float* out_cur_swing, float* out_fut_swing,
                                      bool* out_cur_g, int* out_fut_g, bool* out_unlocks_tier) noexcept {
  float bd = 0.0f;
  for (int bn = 0; bn < kNumBonuses; ++bn) {
    if (!active_bonus[at(bn)]) continue;
    const auto& bs = kBonusSpecs[at(bn)];
    const int q0 = env.bonus_qual[at(bn)];
    if (bs.kind == kBonusBirdMask) {
      if (bs.MatchesBird(sp.id)) {
        bd += static_cast<float>(bs.ScoreCount(q0 + 1) - bs.ScoreCount(q0));
      }
    } else if (bs.kind == kBonusMinHabitatBirds) {
      auto nh = env.hab_count;
      nh[at(h)]++;
      const int q1 = std::min({nh[0], nh[1], nh[2]});
      if (q1 > q0) bd += static_cast<float>(bs.ScoreCount(q1) - bs.ScoreCount(q0));
    }
  }
  bool cg = false;
  int fg = 0;
  float csw = 0.0f, fsw = 0.0f;
  if (!d.terminal) {
    for (int r = round_clamped; r < kNumRounds; ++r) {
      const int gid = d.round_goals[at(r)];
      if (gid < 0 || gid >= kNumGoals) continue;
      const auto& gs = kGoalSpecs[at(gid)];
      if (!bird_can_help_goal(gs, sp, h)) continue;
      const int p0 = (seat == 0) ? env.goal_prog[at(r)] : env.opp_goal_prog[at(r)];
      const int p1 = (seat == 0) ? env.opp_goal_prog[at(r)] : env.goal_prog[at(r)];
      const auto [v0, v1] = ScoreGoal2P(d.goal_board_type, r, gid, p0, p1);
      const auto [n0, n1] =
          ScoreGoal2P(d.goal_board_type, r, gid, p0 + (seat == 0 ? 1 : 0), p1 + (seat == 1 ? 1 : 0));
      const float imm_w = (gs.kind == kGoalBirdsInHabitat || gs.kind == kGoalTotalBirds) ? 1.0f : 0.55f;
      const int base_diff = (seat == 0) ? (v0 - v1) : (v1 - v0);
      const int next_diff = (seat == 0) ? (n0 - n1) : (n1 - n0);
      const float sw = imm_w * static_cast<float>(next_diff - base_diff);
      if (r == round_clamped) {
        cg = true;
        csw += sw;
      } else {
        fg++;
        fsw += sw;
      }
    }
  }
  const int col = env.hab_count[at(h)];
  *out_b_delta = bd;
  *out_cur_swing = csw;
  *out_fut_swing = fsw;
  *out_cur_g = cg;
  *out_fut_g = fg;
  *out_unlocks_tier = (col == 0 || col == 1 || col == 3);
}

inline void advance_env_for_bird(const WingspanData& d, int round_clamped, const BirdSpec& sp, int h,
                                 const std::array<bool, kNumBonuses>& active_bonus,
                                 GreedyVirtualEnv& env) noexcept {
  env.hab_count[at(h)]++;
  for (int bn = 0; bn < kNumBonuses; ++bn) {
    if (!active_bonus[at(bn)]) continue;
    const auto& bs = kBonusSpecs[at(bn)];
    if (bs.kind == kBonusBirdMask && bs.MatchesBird(sp.id)) {
      env.bonus_qual[at(bn)]++;
    } else if (bs.kind == kBonusMinHabitatBirds) {
      env.bonus_qual[at(bn)] = std::min({env.hab_count[0], env.hab_count[1], env.hab_count[2]});
    }
  }
  if (!d.terminal) {
    for (int r = round_clamped; r < kNumRounds; ++r) {
      const int gid = d.round_goals[at(r)];
      if (gid >= 0 && gid < kNumGoals && bird_can_help_goal(kGoalSpecs[at(gid)], sp, h)) {
        env.goal_prog[at(r)]++;
      }
    }
  }
  if (sp.power_kind == kPowerPlayAdditionalBird) {
    env.free_play_any++;
  } else if (sp.power_kind == kPowerPlayAdditionalBirdHere) {
    env.free_play_hab[at(h)]++;
  }
}

inline float egg_goal_step(const GoalSpec& gs, const std::array<int, kNumHabitats>& row_eggs,
                           const BirdSpec& sp, int h, int eg, int room, bool is_lay) noexcept {
  if (is_lay && room <= 0) return 0.0f;
  if (!is_lay && eg <= 0) return 0.0f;
  switch (gs.kind) {
    case kGoalBirdsInHabitat:
    case kGoalTotalBirds:
      return 0.0f;
    case kGoalEggsInNest:
      return NestMatches(sp.nest, gs.target_nest) ? 1.0f : 0.0f;
    case kGoalEggsInHabitat:
      return (h == static_cast<int>(gs.target_habitat)) ? 1.0f : 0.0f;
    case kGoalNestBirdsWithEggs:
      if (!NestMatches(sp.nest, gs.target_nest)) return 0.0f;
      return is_lay ? (eg == 0 ? 1.0f : 0.0f) : (eg == 1 ? 1.0f : 0.0f);
    case kGoalSetsOfEggs3Habitats: {
      const int min_re = std::min({row_eggs[0], row_eggs[1], row_eggs[2]});
      if (row_eggs[at(h)] != min_re) return 0.0f;
      if (!is_lay) return 1.0f;
      int n_min = 0;
      for (int hh = 0; hh < kNumHabitats; ++hh) {
        if (row_eggs[at(hh)] == min_re) ++n_min;
      }
      return (n_min == 1) ? 1.0f : 0.5f;
    }
  }
  return 0.0f;
}

inline BirdAllocResult reserve_inflight_bird_in_env(const WingspanData& d, int seat, int round_clamped,
                                                    int bird_id, const PredatorContext& pred_ctx,
                                                    const std::array<bool, kNumBonuses>& active_bonus,
                                                    GreedyVirtualEnv& env) noexcept {
  BirdAllocResult res{};
  if (bird_id < 0 || bird_id >= kNumBirds) return res;
  const auto& sp = kBirdSpecs[at(bird_id)];
  int h = d.pending_hab;
  if (h < 0 || h >= kNumHabitats || !sp.CanLiveIn(static_cast<Habitat>(h)) ||
      env.hab_count[at(h)] >= kMaxHabitatSlots) {
    h = -1;
    int best_egg = 99;
    for (int hh = 0; hh < kNumHabitats; ++hh) {
      if (sp.CanLiveIn(static_cast<Habitat>(hh)) && env.hab_count[at(hh)] < kMaxHabitatSlots) {
        const int ec = kPlayBirdEggCost[at(env.hab_count[at(hh)])];
        if (ec < best_egg) {
          best_egg = ec;
          h = hh;
        }
      }
    }
  }
  if (h < 0) return res;
  float fut_sw = 0.0f;
  eval_bird_marginal_in_env(d, seat, round_clamped, sp, h, active_bonus, env, &res.dedup_b_delta,
                            &res.dedup_cur_swing, &fut_sw, &res.dedup_cur_g, &res.dedup_fut_g,
                            &res.dedup_unlocks_tier);
  const float rem_rounds_est = static_cast<float>(std::max(1, kNumRounds - round_clamped));
  res.dedup_net_vp = static_cast<float>(sp.vp) + res.dedup_b_delta + res.dedup_cur_swing +
                     0.5f * fut_sw + (is_premier_engine_bird(sp, pred_ctx) ? 1.5f : 0.0f) +
                     0.4f * rem_rounds_est * per_activation_power_ev(sp, pred_ctx);
  if (d.phase == kPhasePlayChooseHabitat) {
    env.food.spend_for_bird(sp, 0);
    const int ec = kPlayBirdEggCost[at(env.hab_count[at(h)])];
    const int spent_e = std::min(env.eggs, ec);
    env.eggs -= spent_e;
    env.rem_egg_cap += spent_e;
  } else if (d.phase == kPhasePlayPayFood) {
    for (int fd = 0; fd < kNumFoods; ++fd) {
      const int rem_f = std::max<int>(0, d.pending_food_rem[at(fd)]);
      env.food.specific[at(fd)] = std::max(0, env.food.specific[at(fd)] - rem_f);
    }
    int rem_w = std::max<int>(0, d.pending_wild_rem);
    while (rem_w > 0) {
      int bf = -1, bv = 0;
      for (int fd = 0; fd < kNumFoods; ++fd) {
        if (env.food.specific[at(fd)] > bv) {
          bv = env.food.specific[at(fd)];
          bf = fd;
        }
      }
      if (bf < 0) break;
      env.food.specific[at(bf)]--;
      rem_w--;
    }
    const int ec = kPlayBirdEggCost[at(env.hab_count[at(h)])];
    const int spent_e = std::min(env.eggs, ec);
    env.eggs -= spent_e;
    env.rem_egg_cap += spent_e;
  } else if (d.phase == kPhasePlayPayEggs) {
    const int ec = std::max<int>(0, d.pending_count);
    const int spent_e = std::min(env.eggs, ec);
    env.eggs -= spent_e;
    env.rem_egg_cap += spent_e;
  }
  env.rem_egg_cap += sp.egg_limit;
  advance_env_for_bird(d, round_clamped, sp, h, active_bonus, env);
  res.allocated_now = true;
  res.allocated_horizon = true;
  return res;
}

inline void allocate_greedy_candidates(const WingspanData& d, const PlayerEvalSummary& s_p, int p,
                                       int round_clamped, const PredatorContext& pred_ctx,
                                       const std::array<bool, kNumBonuses>& active_bonus,
                                       GreedyVirtualEnv env, int free_draws, bool horizon_mode,
                                       bool is_tray_mode, const std::vector<int>& birds,
                                       const std::vector<float>& weights,
                                       std::vector<BirdAllocResult>* out_results,
                                       GreedyVirtualEnv* out_end_env = nullptr) {
  const std::size_t n = birds.size();
  out_results->assign(n, BirdAllocResult{});
  std::vector<bool> used(n, false);
  const float rem_rounds_est = static_cast<float>(std::max(1, kNumRounds - round_clamped));
  const int forced_h_now =
      (!horizon_mode && !is_tray_mode && d.phase == kPhasePowerPlayAdditionalBird && d.turn_owner == p)
          ? static_cast<int>(d.pending_forced_hab)
          : -1;

  int local_turns_rem = env.turns_rem;
  float local_egg_jump = env.one_time_egg_jump_rem;
  int allocated_count = 0;
  while (allocated_count < static_cast<int>(n)) {
    int best_ci = -1;
    int best_bird_id = -1;
    int best_vp = 0;
    int best_food_cost = 0;
    int best_h = -1;
    int best_t_need = 0;
    int best_t_food = 0;
    int best_forest_gain = 1;
    int best_t_egg = 0;
    int best_grass_gain = 2;
    int best_egg_cost = 0;
    bool best_used_free = false;
    float best_score = -1e9f;
    float best_rank = -1e9f;
    BirdAllocResult best_res{};

    auto is_better_candidate = [&](float rank_vp, const BirdSpec& sp, int b, int h) noexcept -> bool {
      if (best_ci < 0) return true;
      if (rank_vp > best_rank + 1e-6f) return true;
      if (rank_vp < best_rank - 1e-6f) return false;
      if (static_cast<int>(sp.vp) != best_vp) return static_cast<int>(sp.vp) > best_vp;
      if (static_cast<int>(sp.total_food_cost) != best_food_cost) {
        return static_cast<int>(sp.total_food_cost) < best_food_cost;
      }
      if (b != best_bird_id) return b < best_bird_id;
      return h < best_h;
    };

    const int f_col = std::clamp(env.hab_count[kHabForest], 0, kMaxHabitatSlots);
    const int forest_gain =
        std::max<int>(1, kHabitatBaseYield[kHabForest][at(f_col)] + (s_p.has_forest_food_brown ? 1 : 0));
    const int g_col = std::clamp(env.hab_count[kHabGrassland], 0, kMaxHabitatSlots);
    const int grass_gain =
        std::max<int>(kHabitatBaseYield[kHabGrassland][at(g_col)], static_cast<int>(std::floor(s_p.grassland_egg_yield)));
    const int draw_cost = (is_tray_mode && free_draws <= 0) ? 1 : 0;

    for (std::size_t ci = 0; ci < n; ++ci) {
      if (used[ci]) continue;
      const int b = birds[ci];
      if (b < 0 || b >= kNumBirds) continue;
      const auto& sp = kBirdSpecs[at(b)];
      int food_def = 0, overpay = 0;
      env.food.eval_fit(sp, &food_def, &overpay);
      if (!horizon_mode && food_def > 0) continue;
      const int t_food = (food_def == 0) ? 0 : (food_def + forest_gain - 1) / forest_gain;

      for (int h = 0; h < kNumHabitats; ++h) {
        if (!sp.CanLiveIn(static_cast<Habitat>(h))) continue;
        if (env.hab_count[at(h)] >= kMaxHabitatSlots) continue;
        if (allocated_count == 0 && forced_h_now >= 0 && forced_h_now < kNumHabitats && h != forced_h_now) continue;

        const int egg_cost = kPlayBirdEggCost[at(env.hab_count[at(h)])];
        const int egg_def = std::max(0, egg_cost - env.eggs);
        if (!horizon_mode && egg_def > 0) continue;
        if (egg_def > env.rem_egg_cap) continue;
        const int t_egg = (egg_def == 0) ? 0 : (egg_def + grass_gain - 1) / grass_gain;

        const bool has_free =
            (!is_tray_mode) && (env.free_play_hab[at(h)] > 0 || env.free_play_any > 0);
        const int play_cost = has_free ? 0 : 1;
        const int t_need = draw_cost + t_food + t_egg + play_cost;
        if (t_need > local_turns_rem) continue;

        float bd = 0.0f, csw = 0.0f, fsw = 0.0f;
        bool cg = false, ut = false;
        int fg = 0;
        eval_bird_marginal_in_env(d, p, round_clamped, sp, h, active_bonus, env, &bd, &csw, &fsw, &cg,
                                  &fg, &ut);
        const float w = (ci < weights.size()) ? weights[ci] : 1.0f;
        const float net_vp =
            w * (static_cast<float>(sp.vp) + bd + csw + 0.5f * fsw +
                 (is_premier_engine_bird(sp, pred_ctx) ? 1.5f : 0.0f) +
                 0.4f * rem_rounds_est * per_activation_power_ev(sp, pred_ctx) -
                 0.8f * static_cast<float>(t_food + t_egg + overpay + draw_cost));
        const float rank_vp =
            (t_need == 0) ? (1000.0f + net_vp) : (net_vp / static_cast<float>(t_need));

        if (is_better_candidate(rank_vp, sp, b, h)) {
          best_ci = static_cast<int>(ci);
          best_bird_id = b;
          best_vp = static_cast<int>(sp.vp);
          best_food_cost = static_cast<int>(sp.total_food_cost);
          best_h = h;
          best_t_need = t_need;
          best_t_food = t_food;
          best_forest_gain = forest_gain;
          best_t_egg = t_egg;
          best_grass_gain = grass_gain;
          best_egg_cost = egg_cost;
          best_used_free = has_free;
          best_score = net_vp;
          best_rank = rank_vp;
          best_res.allocated_now = !horizon_mode;
          best_res.allocated_horizon = horizon_mode;
          best_res.dedup_b_delta = bd;
          best_res.dedup_cur_swing = csw;
          best_res.dedup_net_vp = net_vp;
          best_res.dedup_cur_g = cg;
          best_res.dedup_fut_g = fg;
          best_res.dedup_unlocks_tier = ut;
        }
      }
    }
    if (best_ci < 0) break;
    if (best_t_need == 0 && best_score < 0.0f) break;
    if (best_t_need > 0 &&
        (best_score / static_cast<float>(best_t_need)) < (s_p.best_row_yield + local_egg_jump)) {
      if (local_turns_rem > 0) {
        local_turns_rem--;
        local_egg_jump = 0.0f;
        continue;
      }
      break;
    }

    used[static_cast<std::size_t>(best_ci)] = true;
    allocated_count++;
    (*out_results)[static_cast<std::size_t>(best_ci)] = best_res;

    const auto& win_sp = kBirdSpecs[at(birds[static_cast<std::size_t>(best_ci)])];
    env.turns_rem -= best_t_need;
    local_turns_rem -= best_t_need;
    if (is_tray_mode && free_draws > 0) free_draws--;
    if (best_used_free) {
      if (env.free_play_hab[at(best_h)] > 0) env.free_play_hab[at(best_h)]--;
      else if (env.free_play_any > 0) env.free_play_any--;
    }
    env.food.spend_for_bird(win_sp, best_t_food * best_forest_gain);
    const int laid = std::min(env.rem_egg_cap, best_t_egg * best_grass_gain);
    env.eggs += laid - best_egg_cost;
    env.rem_egg_cap += -laid + best_egg_cost + win_sp.egg_limit;
    advance_env_for_bird(d, round_clamped, win_sp, best_h, active_bonus, env);
  }
  if (out_end_env) *out_end_env = env;
}

inline void compute_dedup_board_egg_deltas(
    const WingspanState& st, const PlayerEvalSummary& s_p, int p, int round_clamped,
    bool is_me, const std::array<bool, kNumBonuses>& active_bonus,
    const std::array<int, kNumBonuses>& bonus_qual,
    const std::array<bool, kActionSpace>& is_legal_now,
    std::array<std::array<float, kMaxHabitatSlots>, kNumHabitats>* out_goal_delta,
    std::array<std::array<float, kMaxHabitatSlots>, kNumHabitats>* out_bonus_delta,
    int fut_turns_override = -1,
    float* out_total_jump_vp = nullptr) noexcept {
  out_goal_delta->fill({});
  out_bonus_delta->fill({});
  if (out_total_jump_vp) *out_total_jump_vp = 0.0f;
  const auto& d = st.data;
  if (d.terminal || d.phase == kPhaseSetup) return;

  int cur_lay = 0;
  if (fut_turns_override < 0) {
    if ((d.phase == kPhaseLayEggs || d.phase == kPhasePowerLayEggs) && d.turn_owner == p) {
      cur_lay = std::max<int>(0, d.pending_count);
    } else if (d.phase == kPhasePinkResolve && st.current_player() == p &&
               d.pink_q_len > 0 && d.pink_q_kind[0] == kPowerPinkLayEggOnNest) {
      cur_lay = 1;
    }
  }
  const int fut_turns = (fut_turns_override >= 0) ? fut_turns_override : s_p.row_rem_fut_turns;
  if (fut_turns <= 0 && cur_lay == 0) return;

  const int per_turn = std::max(1, static_cast<int>(std::ceil(s_p.grassland_egg_yield)));
  const int budget = std::min(s_p.rem_egg_cap, cur_lay + fut_turns * per_turn);
  if (budget <= 0) return;

  std::array<std::array<int, kMaxHabitatSlots>, kNumHabitats> v_eggs{};
  std::array<std::array<bool, kMaxHabitatSlots>, kNumHabitats> claimed{};
  for (int h = 0; h < kNumHabitats; ++h) {
    for (int c = 0; c < d.hab_count[at(p)][at(h)]; ++c) {
      v_eggs[at(h)][at(c)] = d.slot_eggs[at(p)][at(h)][at(c)];
    }
  }
  std::array<int, kNumHabitats> v_row_eggs = s_p.row_eggs;
  std::array<int, kNumRounds> v_gprog{};
  std::array<int, kNumRounds> opp_gprog{};
  for (int r = round_clamped; r < kNumRounds; ++r) {
    const int gid = d.round_goals[at(r)];
    if (gid >= 0 && gid < kNumGoals) {
      v_gprog[at(r)] = st.eval_goal_progress(p, gid);
      opp_gprog[at(r)] = st.eval_goal_progress(1 - p, gid);
    }
  }
  std::array<int, kNumBonuses> v_bqual = bonus_qual;
  const bool restrict_to_legal =
      (is_me && fut_turns == 0 &&
       (d.phase == kPhaseLayEggs || d.phase == kPhasePowerLayEggs || d.phase == kPhasePinkResolve));

  for (int step = 0; step < budget; ++step) {
    int best_h = -1, best_c = -1;
    float best_score = 0.0f, best_g = 0.0f, best_b = 0.0f;
    for (int h = 0; h < kNumHabitats; ++h) {
      for (int c = 0; c < d.hab_count[at(p)][at(h)]; ++c) {
        const int b = d.slot_bird[at(p)][at(h)][at(c)];
        if (b < 0 || b >= kNumBirds) continue;
        const auto& sp = kBirdSpecs[at(b)];
        const int eg = v_eggs[at(h)][at(c)];
        const int room = std::max(0, static_cast<int>(sp.egg_limit) - eg);
        if (room <= 0) continue;
        const int slot = h * kMaxHabitatSlots + c;
        if (restrict_to_legal && !is_legal_now[at(kActSlotBase + slot)]) continue;

        float gd = 0.0f;
        for (int r = round_clamped; r < kNumRounds; ++r) {
          const int gid = d.round_goals[at(r)];
          if (gid < 0 || gid >= kNumGoals) continue;
          const auto& gs = kGoalSpecs[at(gid)];
          const float l_step = egg_goal_step(gs, v_row_eggs, sp, h, eg, room, true);
          if (l_step <= 0.0f) continue;
          const int p0 = (p == 0) ? v_gprog[at(r)] : opp_gprog[at(r)];
          const int p1 = (p == 0) ? opp_gprog[at(r)] : v_gprog[at(r)];
          const auto [v0, v1] = ScoreGoal2P(d.goal_board_type, r, gid, p0, p1);
          const int inc = (l_step >= 0.99f) ? 1 : 0;
          const auto [n0, n1] =
              ScoreGoal2P(d.goal_board_type, r, gid, p0 + (p == 0 ? inc : 0), p1 + (p == 1 ? inc : 0));
          const int gain = (p == 0) ? ((n0 - n1) - (v0 - v1)) : ((n1 - n0) - (v1 - v0));
          const float r_w = (r == round_clamped) ? 1.0f : 0.55f;
          gd += r_w * std::max(l_step, static_cast<float>(gain));
        }

        float bd = 0.0f;
        if (is_me) {
          for (int bn = 0; bn < kNumBonuses; ++bn) {
            if (!active_bonus[at(bn)]) continue;
            const auto& bs = kBonusSpecs[at(bn)];
            const int q = v_bqual[at(bn)];
            if (bs.kind == kBonusBirdsWith1PlusEggs && eg == 0) {
              bd += std::max(0.6f, static_cast<float>(bs.ScoreCount(q + 1) - bs.ScoreCount(q)));
            } else if (bs.kind == kBonusBirdsWith4PlusEggs && sp.egg_limit >= 4 && eg < 4) {
              bd += (eg == 3) ? std::max(1.0f, static_cast<float>(bs.ScoreCount(q + 1) - bs.ScoreCount(q)))
                              : 0.30f;
            }
          }
        }
        const float tot = gd + bd;
        if (tot > best_score + 1e-6f ||
            (tot > 0.0f && std::abs(tot - best_score) <= 1e-6f && best_h >= 0 &&
             !claimed[at(h)][at(c)] && claimed[at(best_h)][at(best_c)])) {
          best_h = h;
          best_c = c;
          best_score = tot;
          best_g = gd;
          best_b = bd;
        }
      }
    }
    if (best_h < 0 || best_score <= 0.0f) break;
    if (out_total_jump_vp) *out_total_jump_vp += best_score;
    if (!claimed[at(best_h)][at(best_c)]) {
      (*out_goal_delta)[at(best_h)][at(best_c)] = best_g;
      (*out_bonus_delta)[at(best_h)][at(best_c)] = best_b;
      claimed[at(best_h)][at(best_c)] = true;
    }
    const int prev_eg = v_eggs[at(best_h)][at(best_c)];
    v_eggs[at(best_h)][at(best_c)]++;
    v_row_eggs[at(best_h)]++;
    const int b = d.slot_bird[at(p)][at(best_h)][at(best_c)];
    const auto& sp = kBirdSpecs[at(b)];
    for (int r = round_clamped; r < kNumRounds; ++r) {
      const int gid = d.round_goals[at(r)];
      if (gid < 0 || gid >= kNumGoals) continue;
      const auto& gs = kGoalSpecs[at(gid)];
      if (gs.kind == kGoalSetsOfEggs3Habitats) {
        v_gprog[at(r)] = std::min({v_row_eggs[0], v_row_eggs[1], v_row_eggs[2]});
      } else if (egg_goal_step(gs, v_row_eggs, sp, best_h, prev_eg, 1, true) >= 0.99f) {
        v_gprog[at(r)]++;
      }
    }
    if (is_me) {
      for (int bn = 0; bn < kNumBonuses; ++bn) {
        if (!active_bonus[at(bn)]) continue;
        const auto& bs = kBonusSpecs[at(bn)];
        if (bs.kind == kBonusBirdsWith1PlusEggs && prev_eg == 0) v_bqual[at(bn)]++;
        else if (bs.kind == kBonusBirdsWith4PlusEggs && prev_eg == 3) v_bqual[at(bn)]++;
      }
    }
  }
}

}  // namespace

WingspanEncoder::WingspanEncoder() {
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

  auto bind = [&](int anchor_idx, int head, ActionId action) {
    layout_.anchor_action[at(anchor_idx * kNumPointerHeads + head)] = action;
  };

  for (int b = 0; b < kNumBirds; ++b) bind(kAnchorBirdBase + b, 0, kActBirdBase + b);
  for (int i = 0; i < kTraySize; ++i) bind(kAnchorTrayBase + i, 0, kActTrayBase + i);
  for (int s = 0; s < kNumBoardSlots; ++s) bind(kAnchorSlotBase + s, 0, kActSlotBase + s);
  for (int h = 0; h < kNumHabitats; ++h) {
    bind(kAnchorHabBase + h, 0, kActHabBase + h);
    bind(kAnchorHabBase + h, 1, kActHabTradeBase + h);
  }
  for (int df = 0; df < kNumFoods; ++df) bind(kAnchorDieFaceBase + df, 0, kActFeederDieBase + df);
  bind(kAnchorDieFaceBase + kDieInvOrSeed, 0, kActFeederInvOrSeedAsInv);
  bind(kAnchorDieFaceBase + kDieInvOrSeed, 1, kActFeederInvOrSeedAsSeed);
  for (int fd = 0; fd < kNumFoods; ++fd) {
    bind(kAnchorFoodBase + fd, 0, kActGainFoodBase + fd);
    bind(kAnchorFoodBase + fd, 1, kActPayFoodBase + fd);
  }
  for (int bn = 0; bn < kNumBonuses; ++bn) bind(kAnchorBonusBase + bn, 0, kActBonusBase + bn);
}

void WingspanEncoder::encode_features(const IGameState& masked_state, int perspective_player,
                                      const IBeliefTracker* tracker,
                                      std::vector<float>* out) const {
  out->clear();
  const auto& st = checked_cast<WingspanState>(masked_state);
  const auto& d = st.data;
  const int me = (perspective_player >= 0 && perspective_player < kNumPlayers) ? perspective_player : 0;
  const int opp = 1 - me;
  const int round_clamped = std::clamp<int>(d.round, 0, kNumRounds - 1);

  const auto* w_tr = dynamic_cast<const WingspanBeliefTracker*>(tracker);
  const WingspanBeliefMemory* mem = w_tr ? &w_tr->memory() : nullptr;
  const UnseenBirdInfo ubi = collect_unseen_birds(d, me, mem);

  const int dice_out = std::clamp(kNumFeederDice - static_cast<int>(d.feeder_count), 0, kNumFeederDice);
  PredatorContext pred_ctx{};
  pred_ctx.dice_outside = dice_out;
  pred_ctx.roll_hit_prob = (dice_out <= 0) ? 0.0f : (1.0f - std::pow(5.0f / 6.0f, static_cast<float>(dice_out)));
  pred_ctx.ubi = &ubi;

  std::array<std::int8_t, kNumFoods> eff_me_food = d.food[at(me)];
  if (d.phase == kPhaseSetup && d.pending_commits[at(me)][1] > 0) {
    const int fmask = d.pending_commits[at(me)][1] - 1;
    for (int fd = 0; fd < kNumFoods; ++fd) {
      eff_me_food[at(fd)] = static_cast<std::int8_t>(((fmask >> fd) & 1) ? 1 : 0);
    }
  }

  PlayerEvalSummary me_eval = summarize_player_board(st, me, eff_me_food, pred_ctx);
  PlayerEvalSummary opp_eval = summarize_player_board(st, opp, d.food[at(opp)], pred_ctx);
  std::array<float, kNumBonuses> opp_bonus_weights{};
  finalize_eval_pair(st, me, mem, pred_ctx, me_eval, opp_eval, &opp_bonus_weights);

  const ArmedPinkSummary me_pink = summarize_armed_pink(d, me);
  const ArmedPinkSummary opp_pink = summarize_armed_pink(d, opp);

  WingspanRules rules;
  const auto legal_list = (st.current_player() == me && !d.terminal)
                              ? rules.legal_actions(masked_state)
                              : std::vector<ActionId>{};
  std::array<bool, kActionSpace> is_legal_now{};
  for (ActionId a : legal_list) {
    if (a >= 0 && a < kActionSpace) is_legal_now[at(a)] = true;
  }

  std::array<int, kNumDieFaces> feeder_face_cnt{};
  for (int i = 0; i < std::clamp<int>(d.feeder_count, 0, kNumFeederDice); ++i) {
    const int df = d.feeder_dice[at(i)];
    if (df >= 0 && df < kNumDieFaces) feeder_face_cnt[at(df)]++;
  }
  int distinct_feeder_faces = 0;
  for (int df = 0; df < kNumDieFaces; ++df) {
    if (feeder_face_cnt[at(df)] > 0) ++distinct_feeder_faces;
  }

  // Active bonus set known to me (held bonus cards, or setup/draw choices respecting c2).
  std::array<bool, kNumBonuses> me_active_bonus{};
  std::array<int, kNumBonuses> me_bonus_qual{};
  for (int bn = 0; bn < kNumBonuses; ++bn) {
    const bool held = (d.bonus_has_card[at(me)][at(bn)] == 1);
    const int c2 = d.pending_commits[at(me)][2];
    const bool setup_c =
        (d.phase == kPhaseSetup &&
         (c2 > 0 ? ((c2 - 1) == bn)
                 : (d.setup_dealt_bonuses[at(me)][0] == bn || d.setup_dealt_bonuses[at(me)][1] == bn)));
    if (held || setup_c) {
      me_active_bonus[at(bn)] = true;
      me_bonus_qual[at(bn)] = count_qualifying_for_bonus(d, me, bn);
    }
  }

  std::array<bool, kNumAnchors> anchor_used{};

  // Public-only unseen bonus set from `me`'s perspective + exact white draw-2-keep-1 EV[me/opp].
  std::vector<int> unseen_bonuses;
  unseen_bonuses.reserve(kNumBonuses);
  for (int bn = 0; bn < kNumBonuses; ++bn) {
    if (!d.is_bonus_enabled(bn)) continue;
    if (d.bonus_has_card[at(me)][at(bn)] == 1) continue;
    if (d.bonus_known_discarded[at(bn)] == 1 || d.seen_discarded_bonuses[at(me)][at(bn)] == 1) continue;
    bool me_offer = false;
    for (int i = 0; i < kStartDealBonuses; ++i) if (d.setup_dealt_bonuses[at(me)][at(i)] == bn) me_offer = true;
    for (int i = 0; i < kMaxBonusDrawChoices; ++i) if (d.pending_bonus_choices[at(me)][at(i)] == bn) me_offer = true;
    if (!me_offer) unseen_bonuses.push_back(bn);
  }

  // Public survival-aware opponent hand entries (known_opp_birds + top survival maybe_opp_birds).
  struct OppPublicHandEntry {
    int bird = -1;
    bool is_certain = false;
    float survival_prob = 1.0f;
    int tucks_since_take = 0;
  };
  std::vector<OppPublicHandEntry> opp_pub_hand;
  for (int ob : ubi.known_opp_birds) {
    opp_pub_hand.push_back({ob, true, 1.0f, 0});
  }
  {
    std::vector<OppPublicHandEntry> maybe_entries;
    maybe_entries.reserve(ubi.maybe_opp_birds.size());
    for (int mb : ubi.maybe_opp_birds) {
      const float sp_prob = mem ? std::clamp(static_cast<float>(mem->maybe_survival_permille[at(opp)][at(mb)]) / 1000.0f, 0.0f, 1.0f)
                                : 0.75f;
      const int tucks = mem ? std::max(0, mem->tucks_since_take[at(opp)][at(mb)]) : 0;
      if (sp_prob > 0.01f) maybe_entries.push_back({mb, false, sp_prob, tucks});
    }
    std::sort(maybe_entries.begin(), maybe_entries.end(), [](const OppPublicHandEntry& a, const OppPublicHandEntry& b) {
      if (a.survival_prob != b.survival_prob) return a.survival_prob > b.survival_prob;
      return a.bird < b.bird;
    });
    const int rem_slots = std::max(0, static_cast<int>(d.hand_count[at(opp)]) - static_cast<int>(ubi.known_opp_birds.size()));
    const int take_m = std::min<int>(rem_slots, static_cast<int>(maybe_entries.size()));
    for (int i = 0; i < take_m; ++i) opp_pub_hand.push_back(maybe_entries[at(i)]);
  }

  const bool me_inflight_active =
      (d.phase != kPhaseSetup && !d.terminal && d.turn_owner == me &&
       (d.phase == kPhasePlayChooseHabitat || d.phase == kPhasePlayPayFood || d.phase == kPhasePlayPayEggs) &&
       d.pending_bird >= 0 && d.pending_bird < kNumBirds);
  const bool me_has_inflight_bird =
      me_inflight_active && (d.hand_has_bird[at(me)][at(d.pending_bird)] == 0);
  const bool opp_inflight_active =
      (d.phase != kPhaseSetup && !d.terminal && d.turn_owner == opp &&
       (d.phase == kPhasePlayChooseHabitat || d.phase == kPhasePlayPayFood || d.phase == kPhasePlayPayEggs) &&
       d.pending_bird >= 0 && d.pending_bird < kNumBirds);

  std::vector<int> me_hand_birds;
  std::array<int, kNumBirds> me_hand_idx{};
  me_hand_idx.fill(-1);
  std::vector<BirdAllocResult> me_hand_res;
  BirdAllocResult inflight_res_me{};

  std::array<int, kNumBirds> opp_hand_idx{};
  opp_hand_idx.fill(-1);
  std::vector<BirdAllocResult> opp_hand_res;
  BirdAllocResult inflight_res_opp{};

  bool me_can_draw_play_tray = (d.phase == kPhaseSetup);
  bool opp_can_draw_play_tray = (d.phase == kPhaseSetup);
  bool me_can_play_display = (d.phase == kPhaseSetup);
  bool opp_can_play_display = (d.phase == kPhaseSetup);
  std::vector<BirdAllocResult> me_tray_res(kTraySize);
  std::vector<BirdAllocResult> opp_tray_res(kTraySize);
  std::vector<BirdAllocResult> me_disp_res(kMaxDisplayBirds);
  std::vector<BirdAllocResult> opp_disp_res(kMaxDisplayBirds);

  if (d.phase != kPhaseSetup) {
    for (int b = 0; b < kNumBirds; ++b) {
      if (d.hand_has_bird[at(me)][at(b)] == 1 && !(me_inflight_active && b == d.pending_bird)) {
        me_hand_idx[at(b)] = static_cast<int>(me_hand_birds.size());
        me_hand_birds.push_back(b);
      }
    }
    me_hand_res.assign(me_hand_birds.size(), BirdAllocResult{});
    opp_hand_res.assign(opp_pub_hand.size(), BirdAllocResult{});

    if (!d.terminal) {
      auto init_env_for_seat = [&](int p, const PlayerEvalSummary& s_p, bool is_me,
                                   const std::array<bool, kNumBonuses>& p_active_bonus,
                                   const std::array<std::int8_t, kNumFoods>& p_food,
                                   const std::array<int, kNumBonuses>& p_bonus_qual) -> GreedyVirtualEnv {
        GreedyVirtualEnv env{};
        for (int h = 0; h < kNumHabitats; ++h) env.hab_count[at(h)] = d.hab_count[at(p)][at(h)];
        for (int fd = 0; fd < kNumFoods; ++fd) env.food.specific[at(fd)] = std::max<int>(0, p_food[at(fd)]);
        env.eggs = s_p.total_eggs;
        env.rem_egg_cap = s_p.rem_egg_cap;
        env.turns_rem = rem_future_main_turns(d, s_p, p);
        if (env.turns_rem > 0) {
          std::array<std::array<float, kMaxHabitatSlots>, kNumHabitats> tmp_g{};
          std::array<std::array<float, kMaxHabitatSlots>, kNumHabitats> tmp_b{};
          float jump_vp = 0.0f;
          compute_dedup_board_egg_deltas(st, s_p, p, round_clamped, is_me, p_active_bonus, p_bonus_qual,
                                         is_legal_now, &tmp_g, &tmp_b, /*fut_turns_override=*/1, &jump_vp);
          env.one_time_egg_jump_rem = jump_vp;
        }
        if (d.turn_owner == p && d.phase == kPhasePowerPlayAdditionalBird) {
          if (d.pending_forced_hab >= 0 && d.pending_forced_hab < kNumHabitats) {
            env.free_play_hab[at(d.pending_forced_hab)] = 1;
          } else {
            env.free_play_any = 1;
          }
        }
        env.bonus_qual = p_bonus_qual;
        for (int r = round_clamped; r < kNumRounds; ++r) {
          const int gid = d.round_goals[at(r)];
          if (gid >= 0 && gid < kNumGoals) {
            env.goal_prog[at(r)] = st.eval_goal_progress(p, gid);
            env.opp_goal_prog[at(r)] = st.eval_goal_progress(1 - p, gid);
          }
        }
        return env;
      };

      // 1) Me greedy allocation (in-flight -> Level A now -> Level B horizon -> Tray/Display)
      GreedyVirtualEnv env_me = init_env_for_seat(me, me_eval, /*is_me=*/true, me_active_bonus, eff_me_food, me_bonus_qual);
      if (me_inflight_active) {
        inflight_res_me =
            reserve_inflight_bird_in_env(d, me, round_clamped, d.pending_bird, pred_ctx, me_active_bonus, env_me);
      }
      GreedyVirtualEnv me_after_now{};
      std::vector<float> me_weights(me_hand_birds.size(), 1.0f);
      std::vector<BirdAllocResult> me_now_res;
      allocate_greedy_candidates(d, me_eval, me, round_clamped, pred_ctx, me_active_bonus, env_me, 0,
                                 /*horizon_mode=*/false, /*is_tray_mode=*/false, me_hand_birds,
                                 me_weights, &me_now_res, &me_after_now);
      std::vector<int> rem_me_birds;
      std::vector<int> rem_me_orig;
      std::vector<float> rem_me_weights;
      for (std::size_t i = 0; i < me_hand_birds.size(); ++i) {
        if (me_now_res[i].allocated_now) {
          me_hand_res[i] = me_now_res[i];
          me_hand_res[i].allocated_horizon = true;
        } else {
          rem_me_birds.push_back(me_hand_birds[i]);
          rem_me_orig.push_back(static_cast<int>(i));
          rem_me_weights.push_back(1.0f);
        }
      }
      GreedyVirtualEnv me_end_env = me_after_now;
      if (!rem_me_birds.empty()) {
        std::vector<BirdAllocResult> me_hor_res;
        allocate_greedy_candidates(d, me_eval, me, round_clamped, pred_ctx, me_active_bonus, me_after_now,
                                   0, /*horizon_mode=*/true, /*is_tray_mode=*/false, rem_me_birds,
                                   rem_me_weights, &me_hor_res, &me_end_env);
        for (std::size_t si = 0; si < rem_me_orig.size(); ++si) {
          me_hand_res[static_cast<std::size_t>(rem_me_orig[si])] = me_hor_res[si];
        }
      }

      int me_tray_free_draws = 0, me_tray_fut_after = 0;
      me_can_draw_play_tray =
          tray_draw_and_play_budget(d, me_eval, me, &me_tray_free_draws, &me_tray_fut_after);
      if (me_can_draw_play_tray && me_end_env.turns_rem >= (me_tray_free_draws > 0 ? 1 : 2)) {
        std::vector<int> tray_vec(d.tray_birds.begin(), d.tray_birds.end());
        std::vector<float> tray_w(tray_vec.size(), 1.0f);
        allocate_greedy_candidates(d, me_eval, me, round_clamped, pred_ctx, me_active_bonus, me_end_env,
                                   me_tray_free_draws, /*horizon_mode=*/true, /*is_tray_mode=*/true,
                                   tray_vec, tray_w, &me_tray_res);
      } else {
        me_can_draw_play_tray = false;
      }
      me_can_play_display = (d.phase == kPhaseDraftDisplay && me_end_env.turns_rem >= 1);
      if (me_can_play_display) {
        std::vector<int> disp_vec(d.display_birds.begin(), d.display_birds.end());
        std::vector<float> disp_w(disp_vec.size(), 1.0f);
        allocate_greedy_candidates(d, me_eval, me, round_clamped, pred_ctx, me_active_bonus, me_end_env, 1,
                                   /*horizon_mode=*/true, /*is_tray_mode=*/true, disp_vec, disp_w,
                                   &me_disp_res);
      }

      // 2) Opp symmetric greedy allocation (known + maybe_public survival-weighted)
      std::array<bool, kNumBonuses> opp_no_bonus{};
      std::array<int, kNumBonuses> opp_zero_bqual{};
      GreedyVirtualEnv env_opp = init_env_for_seat(opp, opp_eval, /*is_me=*/false, opp_no_bonus, d.food[at(opp)], opp_zero_bqual);
      if (opp_inflight_active) {
        inflight_res_opp =
            reserve_inflight_bird_in_env(d, opp, round_clamped, d.pending_bird, pred_ctx, opp_no_bonus, env_opp);
      }
      std::vector<int> opp_birds_vec;
      std::vector<std::size_t> opp_orig_idx;
      std::vector<float> opp_weights;
      for (std::size_t i = 0; i < opp_pub_hand.size(); ++i) {
        const int ob = opp_pub_hand[i].bird;
        if (opp_inflight_active && ob == d.pending_bird) continue;
        opp_hand_idx[at(ob)] = static_cast<int>(i);
        opp_birds_vec.push_back(ob);
        opp_orig_idx.push_back(i);
        opp_weights.push_back(opp_pub_hand[i].survival_prob);
      }
      GreedyVirtualEnv opp_after_now{};
      std::vector<BirdAllocResult> opp_now_res;
      allocate_greedy_candidates(d, opp_eval, opp, round_clamped, pred_ctx, opp_no_bonus, env_opp, 0,
                                 /*horizon_mode=*/false, /*is_tray_mode=*/false, opp_birds_vec,
                                 opp_weights, &opp_now_res, &opp_after_now);
      std::vector<int> rem_opp_birds;
      std::vector<std::size_t> rem_opp_orig;
      std::vector<float> rem_opp_weights;
      for (std::size_t si = 0; si < opp_birds_vec.size(); ++si) {
        if (opp_now_res[si].allocated_now) {
          opp_hand_res[opp_orig_idx[si]] = opp_now_res[si];
          opp_hand_res[opp_orig_idx[si]].allocated_horizon = true;
        } else {
          rem_opp_birds.push_back(opp_birds_vec[si]);
          rem_opp_orig.push_back(opp_orig_idx[si]);
          rem_opp_weights.push_back(opp_weights[si]);
        }
      }
      GreedyVirtualEnv opp_end_env = opp_after_now;
      if (!rem_opp_birds.empty()) {
        std::vector<BirdAllocResult> opp_hor_res;
        allocate_greedy_candidates(d, opp_eval, opp, round_clamped, pred_ctx, opp_no_bonus, opp_after_now,
                                   0, /*horizon_mode=*/true, /*is_tray_mode=*/false, rem_opp_birds,
                                   rem_opp_weights, &opp_hor_res, &opp_end_env);
        for (std::size_t si = 0; si < rem_opp_orig.size(); ++si) {
          opp_hand_res[rem_opp_orig[si]] = opp_hor_res[si];
        }
      }

      int opp_tray_free_draws = 0, opp_tray_fut_after = 0;
      opp_can_draw_play_tray =
          tray_draw_and_play_budget(d, opp_eval, opp, &opp_tray_free_draws, &opp_tray_fut_after);
      if (opp_can_draw_play_tray && opp_end_env.turns_rem >= (opp_tray_free_draws > 0 ? 1 : 2)) {
        std::vector<int> tray_vec(d.tray_birds.begin(), d.tray_birds.end());
        std::vector<float> tray_w(tray_vec.size(), 1.0f);
        allocate_greedy_candidates(d, opp_eval, opp, round_clamped, pred_ctx, opp_no_bonus, opp_end_env,
                                   opp_tray_free_draws, /*horizon_mode=*/true, /*is_tray_mode=*/true,
                                   tray_vec, tray_w, &opp_tray_res);
      } else {
        opp_can_draw_play_tray = false;
      }
      opp_can_play_display = (d.phase == kPhaseDraftDisplay && opp_end_env.turns_rem >= 1);
      if (opp_can_play_display) {
        std::vector<int> disp_vec(d.display_birds.begin(), d.display_birds.end());
        std::vector<float> disp_w(disp_vec.size(), 1.0f);
        allocate_greedy_candidates(d, opp_eval, opp, round_clamped, pred_ctx, opp_no_bonus, opp_end_env,
                                   1, /*horizon_mode=*/true, /*is_tray_mode=*/true, disp_vec, disp_w,
                                   &opp_disp_res);
      }

      // Cross-category shared T_rem deduction: subtract cubes committed to hand birds
      auto apply_hand_row_cube_deduction = [&](PlayerEvalSummary& s_p, const GreedyVirtualEnv& start_env,
                                               const GreedyVirtualEnv& end_env) {
        const int hand_used = std::max(0, start_env.turns_rem - end_env.turns_rem);
        const int rem_fut = std::max(0, end_env.turns_rem);
        const int rem_round = std::min(rem_fut, std::max(0, s_p.eff_cubes_in_round - hand_used));
        const int rem_game = std::max(0, s_p.total_rem_turns_game - hand_used);
        s_p.row_rem_fut_turns = rem_fut;
        s_p.remaining_engine_vp = static_cast<float>(rem_round) * s_p.best_row_yield;
        s_p.full_game_engine_vp = static_cast<float>(rem_game) * s_p.best_row_yield;
        s_p.total_projected_vp = static_cast<float>(s_p.public_vp_total) + s_p.unrealized_goals_vp +
                                 s_p.unrealized_bonus_vp + s_p.remaining_engine_vp;
        s_p.true_full_game_projected_vp = static_cast<float>(s_p.public_vp_total) + s_p.unrealized_goals_vp +
                                          s_p.unrealized_bonus_vp + s_p.full_game_engine_vp;
      };
      apply_hand_row_cube_deduction(me_eval, env_me, me_end_env);
      apply_hand_row_cube_deduction(opp_eval, env_opp, opp_end_env);
    }

    // 3) Recompute Layer-2 planned_hand_birds and Layer-3 realizable bonus summaries
    // (preserving me_eval.playable_hand_birds as Layer-1 objective count!)
    me_eval.planned_hand_birds = (me_inflight_active && inflight_res_me.allocated_horizon) ? 1 : 0;
    for (const auto& hr : me_hand_res) {
      if (hr.allocated_horizon) me_eval.planned_hand_birds++;
    }
    me_eval.hand_matching_bonus_birds = 0;
    me_eval.tray_matching_bonus_birds = 0;
    me_eval.bonus_unlock_plus1_vp = 0.0f;
    me_eval.bonus_unlock_plus2_vp = 0.0f;
    for (int bn = 0; bn < kNumBonuses; ++bn) {
      if (d.bonus_has_card[at(me)][at(bn)] != 1) continue;
      const auto& bs = kBonusSpecs[at(bn)];
      const int qual = count_qualifying_for_bonus(d, me, bn);
      const int cur_vp = bs.ScoreCount(qual);
      int hand_m = 0;
      for (std::size_t i = 0; i < me_hand_birds.size(); ++i) {
        if (me_hand_res[i].allocated_horizon && bird_can_help_bonus(bs, kBirdSpecs[at(me_hand_birds[i])])) {
          hand_m++;
        }
      }
      if (me_inflight_active && inflight_res_me.allocated_horizon &&
          bird_can_help_bonus(bs, kBirdSpecs[at(d.pending_bird)])) {
        hand_m++;
      }
      int tray_m = 0;
      if (me_can_draw_play_tray) {
        for (int i = 0; i < kTraySize; ++i) {
          const int tb = d.tray_birds[at(i)];
          if (tb >= 0 && me_tray_res[at(i)].allocated_horizon &&
              bird_can_help_bonus(bs, kBirdSpecs[at(tb)])) {
            tray_m++;
          }
        }
      }
      me_eval.hand_matching_bonus_birds += hand_m;
      me_eval.tray_matching_bonus_birds += tray_m;
      const int avail = hand_m + tray_m;
      if (avail >= 1) me_eval.bonus_unlock_plus1_vp += static_cast<float>(bs.ScoreCount(qual + 1) - cur_vp);
      if (avail >= 2) me_eval.bonus_unlock_plus2_vp += static_cast<float>(bs.ScoreCount(qual + 2) - cur_vp);
    }
  }

  // Compute Layer-3 white_draw2_keep1_bonus_ev using ONLY board + in_budget_plan (allocated_horizon) hand birds
  // (or setup kept birds during kPhaseSetup) so unallocated dead hoard birds never nudge f[86]/f[65]/f[71]/f[78].
  std::array<float, kNumPlayers> white_draw2_keep1_bonus_ev{};
  if (!unseen_bonuses.empty()) {
    const float rem_frac_me = std::clamp(static_cast<float>(me_eval.total_rem_turns_game) / 26.0f, 0.0f, 1.0f);
    const float rem_frac_opp = std::clamp(static_cast<float>(opp_eval.total_rem_turns_game) / 26.0f, 0.0f, 1.0f);
    std::vector<float> vals_me(unseen_bonuses.size(), 0.0f);
    std::vector<float> vals_opp(unseen_bonuses.size(), 0.0f);
    for (std::size_t ui = 0; ui < unseen_bonuses.size(); ++ui) {
      const int bn = unseen_bonuses[ui];
      const auto& bs = kBonusSpecs[at(bn)];
      const int q_me = count_qualifying_for_bonus(d, me, bn);
      const int cur_me = bs.ScoreCount(q_me);
      int hm_me = 0;
      if (d.phase == kPhaseSetup) {
        const int c0 = d.pending_commits[at(me)][0];
        for (int i = 0; i < kStartDealBirds; ++i) {
          if (c0 > 0 && (((c0 - 1) >> i) & 1) == 0) continue;
          const int sb = d.setup_dealt_birds[at(me)][at(i)];
          if (sb >= 0 && bird_can_help_bonus(bs, kBirdSpecs[at(sb)])) ++hm_me;
        }
      } else {
        for (std::size_t i = 0; i < me_hand_birds.size(); ++i) {
          if (me_hand_res[i].allocated_horizon &&
              bird_can_help_bonus(bs, kBirdSpecs[at(me_hand_birds[i])])) {
            ++hm_me;
          }
        }
        if (me_inflight_active && inflight_res_me.allocated_horizon &&
            bird_can_help_bonus(bs, kBirdSpecs[at(d.pending_bird)])) {
          ++hm_me;
        }
      }
      const int pot_me = bs.ScoreCount(q_me + std::min(2, hm_me));
      vals_me[ui] = std::max(
          static_cast<float>(cur_me),
          static_cast<float>(cur_me) * (1.0f - 0.35f * rem_frac_me) +
              std::max(static_cast<float>(pot_me), kBonusGmExpectedVp[at(bn)]) * (0.35f * rem_frac_me));

      const int q_opp = count_qualifying_for_bonus(d, opp, bn);
      const int cur_opp = bs.ScoreCount(q_opp);
      float hm_opp = 0.0f;
      if (d.phase != kPhaseSetup) {
        for (std::size_t i = 0; i < opp_pub_hand.size(); ++i) {
          if (opp_hand_res[i].allocated_horizon &&
              bird_can_help_bonus(bs, kBirdSpecs[at(opp_pub_hand[i].bird)])) {
            hm_opp += opp_pub_hand[i].survival_prob;
          }
        }
        if (opp_inflight_active && inflight_res_opp.allocated_horizon &&
            bird_can_help_bonus(bs, kBirdSpecs[at(d.pending_bird)])) {
          hm_opp += 1.0f;
        }
      }
      const int pot_opp = bs.ScoreCount(q_opp + std::min(2, static_cast<int>(std::lround(hm_opp))));
      vals_opp[ui] = std::max(
          static_cast<float>(cur_opp),
          static_cast<float>(cur_opp) * (1.0f - 0.35f * rem_frac_opp) +
              std::max(static_cast<float>(pot_opp), kBonusGmExpectedVp[at(bn)]) * (0.35f * rem_frac_opp));
    }
    auto avg_max_pair = [](const std::vector<float>& v) noexcept -> float {
      const std::size_t m = v.size();
      if (m == 0) return 0.0f;
      if (m == 1) return v[0];
      double sum = 0.0;
      for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = i + 1; j < m; ++j) {
          sum += static_cast<double>(std::max(v[i], v[j]));
        }
      }
      return static_cast<float>(sum / static_cast<double>(m * (m - 1) / 2));
    };
    white_draw2_keep1_bonus_ev[at(me)] = avg_max_pair(vals_me);
    white_draw2_keep1_bonus_ev[at(opp)] = avg_max_pair(vals_opp);
  }

  out->reserve(64 * static_cast<std::size_t>(kTokenDim));
  auto push_tok = [&](TokenType tok_type, int entity_id, int anchor_idx_or_neg1) -> float* {
    const std::size_t start = out->size();
    out->resize(start + static_cast<std::size_t>(kTokenDim), 0.0f);
    float* t = out->data() + start;
    t[0] = 1.0f;
    t[1] = static_cast<float>(entity_id);
    int a1 = 0;
    if (anchor_idx_or_neg1 >= 0 && anchor_idx_or_neg1 < kNumAnchors &&
        !anchor_used[at(anchor_idx_or_neg1)]) {
      anchor_used[at(anchor_idx_or_neg1)] = true;
      a1 = 1 + anchor_idx_or_neg1;
    }
    t[2] = static_cast<float>(a1);
    t[3] = static_cast<float>(static_cast<int>(tok_type));
    return t;
  };

  // --- 1. kTokGlobal ---
  {
    const int g_ent = (d.pending_bird >= 0 && d.pending_bird < kNumBirds)
                          ? (kEntBirdBase + d.pending_bird)
                          : ((d.active_spec_bird >= 0 && d.active_spec_bird < kNumBirds)
                                 ? (kEntBirdBase + d.active_spec_bird)
                                 : kEntNone);
    float* t = push_tok(kTokGlobal, g_ent, -1);
    float* f = t + kHeaderDim;
    if (!d.terminal && d.round >= 0 && d.round < kNumRounds) f[d.round] = 1.0f;
    f[4] = static_cast<float>(std::clamp<int>(d.round, 0, kNumRounds)) / 4.0f;
    f[5] = d.terminal ? 1.0f : 0.0f;
    f[6] = (st.current_player() == me) ? 1.0f : -1.0f;
    f[7] = (d.turn_owner == me) ? 1.0f : -1.0f;
    f[8] = (d.first_player == me) ? 1.0f : -1.0f;
    f[9] = static_cast<float>(me_eval.eff_cubes_in_round + opp_eval.eff_cubes_in_round) / 16.0f;
    f[10] = static_cast<float>(me_eval.total_rem_turns_game + opp_eval.total_rem_turns_game) / 52.0f;
    if (d.phase >= 0 && d.phase <= kPhaseDiscardHand) f[11 + d.phase] = 1.0f;
    f[37] = static_cast<float>(std::clamp<int>(d.resume_point, 0, kResumeAfterPowerFollowup)) / 4.0f;
    f[38] = (d.goal_board_type == kGoalBoardBlue) ? 1.0f : 0.0f;
    f[39] = (d.include_lang_bonuses != 0) ? 1.0f : 0.0f;
    f[40] = static_cast<float>(std::clamp<int>(d.powerful_birds_mode, 0, 2)) / 2.0f;
    f[41] = (d.include_swift_start != 0) ? 1.0f : 0.0f;
    if (d.active_habitat >= 0 && d.active_habitat < kNumHabitats) f[42 + d.active_habitat] = 1.0f;
    f[45] = (d.brown_col >= 0) ? (static_cast<float>(d.brown_col + 1) / 5.0f) : 0.0f;
    f[46] = static_cast<float>(std::max<int>(0, d.pending_count)) / 5.0f;
    f[47] = static_cast<float>(std::max<int>(0, d.pending_wild_rem)) / 3.0f;
    f[48] = (d.pending_is_or_cost != 0) ? 1.0f : 0.0f;
    f[49] = (d.pending_sub_half != 0) ? 1.0f : 0.0f;
    f[50] = (d.pending_cache_dest != 0) ? 1.0f : 0.0f;
    f[51] = (st.can_reroll_feeder() && d.pending_can_reroll > 0) ? 1.0f : 0.0f;
    f[52] = static_cast<float>(std::max<int>(0, d.feeder_count)) / 5.0f;
    for (int df = 0; df < kNumDieFaces; ++df) f[53 + df] = static_cast<float>(feeder_face_cnt[at(df)]) / 5.0f;
    f[59] = static_cast<float>(std::max<int>(0, d.bird_deck_size)) / 180.0f;
    f[60] = static_cast<float>(std::max<int>(0, d.bird_discard_size)) / 180.0f;
    f[61] = static_cast<float>(std::max<int>(0, d.bonus_deck_size)) / 26.0f;
    f[62] = static_cast<float>(std::max<int>(0, d.bonus_discard_size)) / 26.0f;
    f[63] = static_cast<float>(std::max<int>(0, d.display_picks_left)) / 3.0f;
    f[64] = static_cast<float>(std::max<int>(0, d.pending_eot_discards)) / 2.0f;
    f[65] = static_cast<float>(std::max<int>(0, d.pink_q_len)) / 4.0f;
    if (d.phase == kPhaseSetup && d.pending_commits[at(me)][0] >= 0) {
      const int c0 = d.pending_commits[at(me)][0];
      const int c1 = d.pending_commits[at(me)][1];
      if (c0 == 0) {
        f[66] = 1.0f;
      } else if (c1 == 0) {
        f[67] = 1.0f;
        const int kept_b = popcount_u8(static_cast<std::uint8_t>(c0 - 1));
        f[69] = static_cast<float>(std::max(0, kStartKeepResourcesTotal - kept_b)) / 5.0f;
      } else {
        f[68] = 1.0f;
      }
      f[85] = mem ? (static_cast<float>(mem->setup_commits[at(opp)]) / 3.0f) : 0.0f;
    } else {
      f[66] = st.can_reroll_feeder() ? 1.0f : 0.0f;
      f[67] = (d.pending_can_reroll > 0) ? 1.0f : 0.0f;
      f[68] = (d.pending_forced_hab >= 0 && d.pending_forced_hab < kNumHabitats)
                  ? 1.0f
                  : ((d.pending_hab_filter >= 0 && d.pending_hab_filter < kNumHabitats) ? -1.0f : 0.0f);
      f[69] = std::clamp((me_eval.total_projected_vp - opp_eval.total_projected_vp) / 40.0f, -2.5f, 2.5f);
      if (d.pink_q_len > 0 && d.pink_q_kind[0] >= kPowerPinkLayEggOnNest &&
          d.pink_q_kind[0] <= kPowerPinkGainFoodCache) {
        f[85] = static_cast<float>(d.pink_q_kind[0] - kPowerPinkLayEggOnNest + 1) / 5.0f;
      }
      if (d.phase != kPhasePowerMayCache && d.pink_q_len > 1 &&
          d.pink_q_kind[1] >= kPowerPinkLayEggOnNest &&
          d.pink_q_kind[1] <= kPowerPinkGainFoodCache) {
        f[50] = static_cast<float>(d.pink_q_kind[1] - kPowerPinkLayEggOnNest + 1) / 5.0f;
      }
    }
    if (d.pending_hab >= 0 && d.pending_hab < kNumHabitats) f[70 + d.pending_hab] = 1.0f;
    const int eff_fhab = (d.pending_forced_hab >= 0 && d.pending_forced_hab < kNumHabitats)
                             ? static_cast<int>(d.pending_forced_hab)
                             : static_cast<int>(d.pending_hab_filter);
    if (eff_fhab >= 0 && eff_fhab < kNumHabitats) f[73 + eff_fhab] = 1.0f;
    f[76] = (d.pending_is_additional != 0) ? 1.0f : 0.0f;
    f[77] = (d.pending_trade != 0) ? 1.0f : 0.0f;
    if (d.pending_nest_filter >= kNestBowl && d.pending_nest_filter <= kNestWild) {
      f[78 + d.pending_nest_filter] = 1.0f;
    }
    f[83] = (d.pending_second_actor >= 0) ? ((d.pending_second_actor == me) ? 1.0f : -1.0f) : 0.0f;
    f[84] = pred_ctx.roll_hit_prob;

    // f[86..100]: unseen bird pool & unseen bonus deck composition
    f[86] = pred_ctx.hunt_hit_prob(50);
    f[87] = pred_ctx.hunt_hit_prob(65);
    f[88] = pred_ctx.hunt_hit_prob(75);
    f[89] = pred_ctx.hunt_hit_prob(100);
    if (!ubi.unseen_birds.empty()) {
      std::array<int, kNumHabitats> uh{};
      std::array<int, 5> un{};
      int u_cheap = 0, u_egg4 = 0;
      for (int bid : ubi.unseen_birds) {
        const auto& usp = kBirdSpecs[at(bid)];
        for (int h = 0; h < kNumHabitats; ++h) {
          if (usp.CanLiveIn(static_cast<Habitat>(h))) uh[at(h)]++;
        }
        if (usp.nest >= 0 && usp.nest < 5) un[at(usp.nest)]++;
        if (usp.total_food_cost <= 1) ++u_cheap;
        if (usp.egg_limit >= 4) ++u_egg4;
      }
      const float inv_u = 1.0f / static_cast<float>(ubi.unseen_birds.size());
      for (int h = 0; h < kNumHabitats; ++h) f[90 + h] = static_cast<float>(uh[at(h)]) * inv_u;
      for (int n = 0; n < 5; ++n) f[93 + n] = static_cast<float>(un[at(n)]) * inv_u;
      f[98] = static_cast<float>(u_cheap) * inv_u;
      f[99] = static_cast<float>(u_egg4) * inv_u;
    }
    f[100] = static_cast<float>(unseen_bonuses.size()) / 26.0f;

    if (!d.terminal && d.round >= 0 && d.round < kNumRounds) {
      add_unique_link(t + kRelLinkCol, rel_goal(d.round));
    }
    if (d.active_habitat >= 0 && d.active_habitat < kNumHabitats) {
      add_unique_link(t + kRelLinkCol, rel_hab(d.turn_owner == me, d.active_habitat));
    }
    if (d.pending_hab >= 0 && d.pending_hab < kNumHabitats) {
      add_unique_link(t + kRelLinkCol, rel_hab(d.turn_owner == me, d.pending_hab));
    }
    if (d.pending_nest_filter >= kNestBowl && d.pending_nest_filter <= kNestWild) {
      add_unique_link(t + kRelLinkCol, rel_nest(d.pending_nest_filter));
    }
  }

  // --- 2. kTokPlayer (2 tokens: rel_seat = 0 [me], rel_seat = 1 [opp]) ---
  for (int rel_seat = 0; rel_seat < kNumPlayers; ++rel_seat) {
    const bool is_me = (rel_seat == 0);
    const int p = is_me ? me : opp;
    const auto& s = is_me ? me_eval : opp_eval;
    const auto& oth = is_me ? opp_eval : me_eval;
    float* t = push_tok(kTokPlayer, kEntNone, -1);
    float* f = t + kHeaderDim;

    const auto& p_food = is_me ? eff_me_food : d.food[at(p)];
    const auto& oth_pink = is_me ? opp_pink : me_pink;
    f[0] = is_me ? 1.0f : -1.0f;
    f[1] = (p == d.turn_owner) ? 1.0f : 0.0f;
    f[2] = (p == d.first_player) ? 1.0f : 0.0f;
    for (int fd = 0; fd < kNumFoods; ++fd) f[3 + fd] = static_cast<float>(std::max<int>(0, p_food[at(fd)])) / 6.0f;
    f[8] = static_cast<float>(s.total_food) / 12.0f;
    f[9] = static_cast<float>(std::max<int>(0, d.hand_count[at(p)])) / 12.0f;
    f[10] = static_cast<float>(std::max<int>(0, d.bonus_count[at(p)])) / 4.0f;
    f[11] = static_cast<float>(s.eff_cubes_in_round) / 8.0f;
    f[12] = static_cast<float>(s.total_rem_turns_game) / 26.0f;
    for (int h = 0; h < kNumHabitats; ++h) f[13 + h] = static_cast<float>(d.hab_count[at(p)][at(h)]) / 5.0f;
    f[16] = static_cast<float>(s.total_birds) / 15.0f;
    f[17] = static_cast<float>(s.total_eggs) / 20.0f;
    f[18] = static_cast<float>(s.total_egg_cap) / 25.0f;
    f[19] = static_cast<float>(s.rem_egg_cap) / 20.0f;
    for (int n = 0; n < 5; ++n) f[20 + n] = static_cast<float>(s.nest_counts[at(n)]) / 6.0f;
    for (int cl = 0; cl < 3; ++cl) f[25 + cl] = static_cast<float>(s.color_counts[at(cl)]) / 10.0f;

    // 1) Live public on-board VP breakdown
    f[28] = static_cast<float>(s.birds_vp) / 50.0f;
    f[29] = static_cast<float>(s.eggs_vp) / 25.0f;
    f[30] = static_cast<float>(s.cached_vp) / 20.0f;
    f[31] = static_cast<float>(s.tucked_vp) / 25.0f;
    f[32] = static_cast<float>(s.scored_goals_vp) / 22.0f;
    f[33] = static_cast<float>(s.public_vp_total) / 100.0f;
    f[34] = std::clamp(static_cast<float>(s.public_vp_total - oth.public_vp_total) / 40.0f, -2.5f, 2.5f);

    // 2) Unrealized current & future round-end goal VP
    f[35] = s.cur_round_goal_vp / 7.0f;
    f[36] = (s.cur_round_goal_vp - oth.cur_round_goal_vp) / 7.0f;
    f[37] = static_cast<float>(s.cur_round_goal_prog) / 10.0f;
    f[38] = std::clamp(static_cast<float>(s.cur_round_goal_prog - oth.cur_round_goal_prog) / 8.0f, -2.0f, 2.0f);
    f[39] = s.future_rounds_goal_vp / 18.0f;
    f[40] = s.unrealized_goals_vp / 22.0f;
    f[41] = std::clamp((s.unrealized_goals_vp - oth.unrealized_goals_vp) / 15.0f, -2.0f, 2.0f);

    // 3) Unrealized bonus card VP & near-threshold marginal potential
    f[42] = s.unrealized_bonus_vp / 20.0f;
    f[43] = is_me ? (s.bonus_unlock_plus1_vp / 10.0f) : 0.0f;
    f[44] = is_me ? (s.bonus_unlock_plus2_vp / 12.0f) : 0.0f;
    f[45] = is_me ? (static_cast<float>(s.hand_matching_bonus_birds) / 5.0f) : 0.0f;
    f[46] = is_me ? (static_cast<float>(s.tray_matching_bonus_birds) / 3.0f) : 0.0f;
    f[47] = std::clamp((s.unrealized_bonus_vp - oth.unrealized_bonus_vp) / 15.0f, -2.0f, 2.0f);

    // 4) Remaining action cubes latent engine yield
    for (int h = 0; h < kNumHabitats; ++h) f[48 + h] = s.row_total_ev[at(h)] / 6.0f;
    f[51] = s.best_row_yield / 6.0f;
    f[52] = s.remaining_engine_vp / 35.0f;
    f[53] = s.full_game_engine_vp / 60.0f;
    f[54] = std::clamp((s.remaining_engine_vp - oth.remaining_engine_vp) / 20.0f, -2.0f, 2.0f);

    // 5) Total projected VP & margin + tiebreaker
    f[55] = s.total_projected_vp / 100.0f;
    f[56] = (s.total_projected_vp + (is_me ? 0.5f * s.bonus_unlock_plus1_vp : 0.0f)) / 100.0f;
    f[57] = std::clamp((s.total_projected_vp - oth.total_projected_vp) / 35.0f, -2.5f, 2.5f);
    f[58] = std::clamp(static_cast<float>(s.total_food - oth.total_food) / 10.0f, -2.0f, 2.0f);
    f[59] = is_me ? (static_cast<float>(s.playable_hand_birds) / 6.0f) : 0.0f;
    f[60] = (d.goal_board_type == kGoalBoardBlue) ? 1.0f : 0.0f;
    f[61] = (d.include_lang_bonuses != 0) ? 1.0f : 0.0f;
    f[62] = (d.powerful_birds_mode == kPowerfulIncludeAll) ? 1.0f : 0.0f;
    f[63] = (d.powerful_birds_mode <= kPowerfulRemoveBig4) ? 1.0f : 0.0f;
    f[64] = (d.include_swift_start != 0) ? 1.0f : 0.0f;
    f[65] = oth_pink.on_lay_eggs ? 1.0f : 0.0f;
    f[66] = oth_pink.on_gain_food ? 1.0f : 0.0f;
    f[67] = oth_pink.on_predator ? 1.0f : 0.0f;
    for (int h = 0; h < kNumHabitats; ++h) f[68 + h] = oth_pink.on_play_hab[at(h)] ? 1.0f : 0.0f;
    f[71] = is_me ? 0.0f : (static_cast<float>(ubi.known_opp_birds.size()) / 6.0f);
    f[72] = mem ? (static_cast<float>(mem->hidden_tucks[at(p)]) / 8.0f) : 0.0f;
    f[73] = mem ? (static_cast<float>(mem->hidden_discards[at(p)]) / 8.0f) : 0.0f;
    f[74] = std::clamp(static_cast<float>(s.rem_egg_cap) / std::max(1.0f, s.grassland_egg_yield), 0.0f, 5.0f) / 5.0f;
    f[75] = s.true_full_game_projected_vp / 100.0f;
    f[76] = std::clamp((s.true_full_game_projected_vp - oth.true_full_game_projected_vp) / 35.0f, -2.5f, 2.5f);
    f[77] = std::clamp((s.full_game_engine_vp - oth.full_game_engine_vp) / 30.0f, -2.5f, 2.5f);
    f[78] = white_draw2_keep1_bonus_ev[at(p)] / 8.0f;
    f[79] = s.food_gen_rate / 4.0f;
    f[80] = s.card_draw_rate / 4.0f;
    f[81] = s.tuck_cache_uncapped_rate / 4.0f;
    f[82] = s.egg_cap_overflow_risk;
    f[83] = s.expected_pink_triggers_left / 6.0f;
    const bool late_close = (!d.terminal && d.round == kNumRounds - 1 &&
                             std::abs(s.true_full_game_projected_vp - oth.true_full_game_projected_vp) <= 3.0f);
    f[84] = late_close ? std::clamp(static_cast<float>(s.total_food - oth.total_food) / 4.0f, -2.0f, 2.0f) : 0.0f;
    if (!is_me && mem && mem->setup_sealed) {
      for (int fd = 0; fd < kNumFoods; ++fd) {
        f[85 + fd] = (((mem->setup_kept_food_mask[at(opp)] >> fd) & 1) != 0) ? 1.0f : 0.0f;
      }
    } else if (is_me) {
      f[89] = static_cast<float>(s.planned_hand_birds) / 6.0f;
    }
    f[90] = (!is_me && mem) ? (static_cast<float>(mem->setup_commits[at(opp)]) / 3.0f) : 0.0f;
    f[91] = is_me ? 0.0f : (static_cast<float>(opp_pub_hand.size() - ubi.known_opp_birds.size()) / 6.0f);
    f[92] = s.has_forest_food_brown ? 1.0f : 0.0f;
    f[93] = static_cast<float>(s.predator_count) / 4.0f;

    for (int h = 0; h < kNumHabitats; ++h) add_unique_link(t + kRelLinkCol, rel_hab(is_me, h));
  }

  // --- 3. kTokRoundGoal (4 tokens: Rounds 0..3) ---
  for (int r = 0; r < kNumRounds; ++r) {
    const int gid = d.round_goals[at(r)];
    const bool valid_g = (gid >= 0 && gid < kNumGoals);
    float* t = push_tok(kTokRoundGoal, valid_g ? (kEntGoalBase + gid) : kEntNone, -1);
    float* f = t + kHeaderDim;
    const bool is_past = d.terminal || (r < d.round);
    const bool is_cur = !d.terminal && (r == d.round);
    const bool is_fut = !d.terminal && (r > d.round);
    const bool is_blue = (d.goal_board_type == kGoalBoardBlue);
    f[r] = 1.0f;
    f[4] = is_past ? 1.0f : 0.0f;
    f[5] = is_cur ? 1.0f : 0.0f;
    f[6] = is_fut ? 1.0f : 0.0f;
    f[7] = is_blue ? (5.0f / 7.0f) : (static_cast<float>(kGreenGoal1stVp[at(r)]) / 7.0f);
    f[8] = is_blue ? 0.0f : (static_cast<float>(kGreenGoal2ndVp[at(r)]) / 7.0f);
    f[33] = is_blue ? 1.0f : 0.0f;
    if (valid_g) {
      const auto& gs = kGoalSpecs[at(gid)];
      f[9 + static_cast<int>(gs.kind)] = 1.0f;
      if (gs.target_habitat >= 0 && gs.target_habitat < kNumHabitats) f[15 + gs.target_habitat] = 1.0f;
      if (gs.target_nest >= kNestBowl && gs.target_nest <= kNestWild) f[18 + gs.target_nest] = 1.0f;
      const int p_me = st.eval_goal_progress(me, gid);
      const int p_opp = st.eval_goal_progress(opp, gid);
      const auto [proj_me, proj_opp] = ScoreGoal2P(d.goal_board_type, r, gid, p_me, p_opp);
      const int vp_me = is_past ? static_cast<int>(d.round_goal_pts[at(me)][at(r)]) : proj_me;
      const int vp_opp = is_past ? static_cast<int>(d.round_goal_pts[at(opp)][at(r)]) : proj_opp;
      const auto [p1_me, p1_opp] = ScoreGoal2P(d.goal_board_type, r, gid, p_me + 1, p_opp);
      const auto [m1_me, m1_opp] = ScoreGoal2P(d.goal_board_type, r, gid, p_me, p_opp + 1);
      f[23] = static_cast<float>(p_me) / 12.0f;
      f[24] = static_cast<float>(p_opp) / 12.0f;
      f[25] = std::clamp(static_cast<float>(p_me - p_opp) / 8.0f, -2.0f, 2.0f);
      f[26] = (p_me > 0) ? 1.0f : 0.0f;
      f[27] = (p_opp > 0) ? 1.0f : 0.0f;
      f[28] = static_cast<float>(vp_me) / 7.0f;
      f[29] = static_cast<float>(vp_opp) / 7.0f;
      f[30] = static_cast<float>(vp_me - vp_opp) / 7.0f;
      f[31] = is_past ? 0.0f : (static_cast<float>((p1_me - p1_opp) - (proj_me - proj_opp)) / 7.0f);
      f[32] = is_past ? 0.0f : (static_cast<float>((m1_opp - m1_me) - (proj_opp - proj_me)) / 7.0f);
      f[34] = (is_blue && p_me >= 5) ? 1.0f : 0.0f;
      f[35] = (!is_blue && !is_past && p_me == 0) ? 1.0f : 0.0f;
      f[36] = (!is_blue && !is_past && p_opp == 0) ? 1.0f : 0.0f;
      if (!is_past) {
        int turns_until = me_eval.eff_cubes_in_round;
        for (int rr = round_clamped + 1; rr <= r; ++rr) turns_until += kTurnsPerRound[at(rr)];
        f[37] = static_cast<float>(turns_until) / 15.0f;
        bool hand_helps = false;
        if (d.phase == kPhaseSetup) {
          const int c0 = d.pending_commits[at(me)][0];
          for (int i = 0; i < kStartDealBirds; ++i) {
            if (c0 > 0 && (((c0 - 1) >> i) & 1) == 0) continue;
            const int sb = d.setup_dealt_birds[at(me)][at(i)];
            if (sb >= 0 && bird_can_help_goal(gs, kBirdSpecs[at(sb)])) { hand_helps = true; break; }
          }
        } else {
          for (int b = 0; b < kNumBirds; ++b) {
            if (d.hand_has_bird[at(me)][at(b)] == 1 &&
                ((me_inflight_active && b == d.pending_bird && inflight_res_me.allocated_horizon) ||
                 (me_hand_idx[at(b)] >= 0 && me_hand_res[at(me_hand_idx[at(b)])].allocated_horizon)) &&
                bird_can_help_goal(gs, kBirdSpecs[at(b)])) {
              hand_helps = true;
              break;
            }
          }
        }
        bool tray_helps = false;
        for (int i = 0; i < kTraySize; ++i) {
          const int tb = d.tray_birds[at(i)];
          if (tb >= 0 &&
              (d.phase == kPhaseSetup || (me_can_draw_play_tray && me_tray_res[at(i)].allocated_horizon)) &&
              bird_can_help_goal(gs, kBirdSpecs[at(tb)])) {
            tray_helps = true;
            break;
          }
        }
        f[38] = hand_helps ? 1.0f : 0.0f;
        f[39] = tray_helps ? 1.0f : 0.0f;
        f[40] = (!is_blue && p_me == 0) ? (static_cast<float>(kGreenGoal2ndVp[at(r)]) / 7.0f) : 0.0f;
      }

      if (gs.target_nest >= kNestBowl && gs.target_nest <= kNestWild) {
        add_unique_link(t + kRelLinkCol, rel_nest(gs.target_nest));
      }
    }
    t[kRelKeyCol] = rel_goal(r);
  }

  // --- 4. kTokHabitatRow (6 tokens: 3 me + 3 opp) ---
  for (int rel_seat = 0; rel_seat < kNumPlayers; ++rel_seat) {
    const bool is_me = (rel_seat == 0);
    const int p = is_me ? me : opp;
    const auto& s = is_me ? me_eval : opp_eval;
    const auto& oth_pink = is_me ? opp_pink : me_pink;
    const float sum_row_ev = std::max(0.5f, s.row_total_ev[0] + s.row_total_ev[1] + s.row_total_ev[2]);
    for (int h = 0; h < kNumHabitats; ++h) {
      const int col = std::clamp<int>(d.hab_count[at(p)][at(h)], 0, kMaxHabitatSlots);
      float* t = push_tok(kTokHabitatRow, kEntNone, is_me ? (kAnchorHabBase + h) : -1);
      float* f = t + kHeaderDim;

      f[0] = is_me ? 1.0f : -1.0f;
      f[1 + h] = 1.0f;
      f[4] = static_cast<float>(col) / 5.0f;
      f[5 + col] = 1.0f;
      f[11] = (col < kMaxHabitatSlots) ? 1.0f : 0.0f;
      f[12] = (col < kMaxHabitatSlots) ? (static_cast<float>(kPlayBirdEggCost[at(col)]) / 2.0f) : 1.5f;
      f[13] = (col < kMaxHabitatSlots && s.total_eggs >= kPlayBirdEggCost[at(col)]) ? 1.0f : 0.0f;
      f[14] = static_cast<float>(kHabitatBaseYield[at(h)][at(col)]) / 4.0f;
      const bool can_tr = (kHabitatCanTrade[at(h)][at(col)] != 0);
      const bool afford_tr =
          can_tr && ((h == kHabForest && d.hand_count[at(p)] >= 1) ||
                     (h == kHabGrassland && s.total_food >= 1) ||
                     (h == kHabWetland && s.total_eggs >= 1));
      f[15] = can_tr ? 1.0f : 0.0f;
      f[16] = afford_tr ? 1.0f : 0.0f;
      f[17] = static_cast<float>(s.row_brown_count[at(h)]) / 5.0f;
      f[18] = static_cast<float>(s.row_pink_count[at(h)]) / 5.0f;
      f[19] = s.row_brown_ev[at(h)] / 5.0f;
      f[20] = s.row_total_ev[at(h)] / 6.0f;
      f[21] = static_cast<float>(s.row_eggs[at(h)]) / 15.0f;
      f[22] = static_cast<float>(s.row_egg_room[at(h)]) / 15.0f;
      f[23] = static_cast<float>(s.row_birds_vp[at(h)]) / 25.0f;
      f[24] = (p == d.turn_owner && d.active_habitat == h) ? 1.0f : 0.0f;
      f[25] = (is_me && d.phase == kPhasePlayChooseHabitat && is_legal_now[at(kActHabBase + h)]) ? 1.0f : 0.0f;
      f[26] = (is_me && d.phase == kPhasePowerMoveHabitat && is_legal_now[at(kActHabBase + h)]) ? 1.0f : 0.0f;

      const bool row_act_pink = (h == kHabForest && oth_pink.on_gain_food) ||
                                (h == kHabGrassland && oth_pink.on_lay_eggs);
      f[27] = row_act_pink ? 1.0f : 0.0f;
      const bool has_play_opp = player_has_play_opp(d, s, p);
      const int fut_main_turns = s.row_rem_fut_turns;
      f[28] = (has_play_opp && col < kMaxHabitatSlots &&
               kHabitatBaseYield[at(h)][at(col + 1)] > kHabitatBaseYield[at(h)][at(col)])
                  ? 1.0f
                  : 0.0f;
      f[29] = (has_play_opp && col < kMaxHabitatSlots &&
               kHabitatCanTrade[at(h)][at(col + 1)] > kHabitatCanTrade[at(h)][at(col)])
                  ? 1.0f
                  : 0.0f;
      f[30] = (has_play_opp && col < kMaxHabitatSlots - 1)
                  ? static_cast<float>(kPlayBirdEggCost[at(col + 1)] - kPlayBirdEggCost[at(col)])
                  : 0.0f;
      const float exp_row_acts =
          static_cast<float>(fut_main_turns) * (s.row_total_ev[at(h)] / sum_row_ev);
      f[31] = exp_row_acts / 12.0f;
      f[32] = std::clamp(static_cast<float>(s.rem_egg_cap) / std::max(1.0f, s.grassland_egg_yield), 0.0f, 5.0f) / 5.0f;
      f[33] = (p == d.turn_owner && d.pending_hab == h) ? 1.0f : 0.0f;
      f[34] = (p == d.turn_owner && (d.pending_forced_hab == h || d.pending_hab_filter == h)) ? 1.0f : 0.0f;
      f[35] = oth_pink.on_play_hab[at(h)] ? 1.0f : 0.0f;
      f[36] = oth_pink.on_predator ? 1.0f : 0.0f;
      f[37] = oth_pink.on_lay_eggs ? 1.0f : 0.0f;
      f[38] = oth_pink.on_gain_food ? 1.0f : 0.0f;

      t[kRelKeyCol] = rel_hab(is_me, h);
      for (int r = round_clamped; r < kNumRounds && !d.terminal; ++r) {
        const int gid = d.round_goals[at(r)];
        if (gid >= 0 && gid < kNumGoals &&
            (kGoalSpecs[at(gid)].target_habitat == static_cast<Habitat>(h) ||
             kGoalSpecs[at(gid)].kind == kGoalSetsOfEggs3Habitats)) {
          add_unique_link(t + kRelLinkCol, rel_goal(r));
        }
      }
      if (is_me) {
        for (int bn = 0; bn < kNumBonuses; ++bn) {
          if (me_active_bonus[at(bn)] && kBonusSpecs[at(bn)].kind == kBonusMinHabitatBirds) {
            add_unique_link(t + kRelLinkCol, rel_bonus(bn));
          }
        }
      }
    }
  }

  // Precompute food demand across me's hand (or kept setup deal), opp's known+maybe hand, & face-up tray.
  std::array<int, kNumFoods> hand_food_demand{};
  std::array<int, kNumFoods> hand_food_deficit{};
  std::array<int, kNumFoods> tray_food_demand{};
  std::array<float, kNumFoods> opp_kh_food_demand{};
  std::array<float, kNumFoods> opp_kh_food_deficit{};
  auto accum_demand = [&](int b, int mode, float weight = 1.0f) {
    if (b < 0 || b >= kNumBirds) return;
    const auto& sp = kBirdSpecs[at(b)];
    for (int fd = 0; fd < kNumFoods; ++fd) {
      if (sp.food_cost[at(fd)] > 0) {
        if (mode == 0) {
          hand_food_demand[at(fd)]++;
          const int hv = std::max<int>(0, eff_me_food[at(fd)]);
          hand_food_deficit[at(fd)] += std::max(0, static_cast<int>(sp.food_cost[at(fd)]) - hv);
        } else if (mode == 1) {
          tray_food_demand[at(fd)]++;
        } else {
          opp_kh_food_demand[at(fd)] += weight;
          const int ohv = std::max<int>(0, d.food[at(opp)][at(fd)]);
          opp_kh_food_deficit[at(fd)] +=
              weight * static_cast<float>(std::max(0, static_cast<int>(sp.food_cost[at(fd)]) - ohv));
        }
      }
    }
  };
  if (d.phase == kPhaseSetup) {
    const int c0 = d.pending_commits[at(me)][0];
    for (int i = 0; i < kStartDealBirds; ++i) {
      if (c0 > 0 && (((c0 - 1) >> i) & 1) == 0) continue;
      accum_demand(d.setup_dealt_birds[at(me)][at(i)], 0);
    }
  } else {
    for (int b = 0; b < kNumBirds; ++b) {
      if (d.hand_has_bird[at(me)][at(b)] == 1) accum_demand(b, 0);
    }
    if (d.turn_owner == me && d.pending_bird >= 0 && d.pending_bird < kNumBirds &&
        d.hand_has_bird[at(me)][at(d.pending_bird)] == 0) {
      accum_demand(d.pending_bird, 0);
    }
  }
  for (int i = 0; i < kTraySize; ++i) accum_demand(d.tray_birds[at(i)], 1);
  for (const auto& oe : opp_pub_hand) accum_demand(oe.bird, 2, oe.survival_prob);

  int tot_spec_food_rem = 0;
  for (int fd = 0; fd < kNumFoods; ++fd) tot_spec_food_rem += std::max<int>(0, d.pending_food_rem[at(fd)]);
  const float net_pay_tokens_rem =
      (d.pending_is_or_cost != 0)
          ? (d.pending_sub_half != 0 ? 1.0f : 1.0f)
          : std::max(0.0f, static_cast<float>(tot_spec_food_rem + std::max<int>(0, d.pending_wild_rem)) -
                               (d.pending_sub_half != 0 ? 0.5f : 0.0f));

  // --- 5. kTokFoodSupply (5 tokens: FoodType 0..4) ---
  for (int fd = 0; fd < kNumFoods; ++fd) {
    float* t = push_tok(kTokFoodSupply, kEntFoodBase + fd, kAnchorFoodBase + fd);
    float* f = t + kHeaderDim;
    const int me_cnt = std::max<int>(0, eff_me_food[at(fd)]);
    const int opp_cnt = std::max<int>(0, d.food[at(opp)][at(fd)]);
    const int single_f = feeder_face_cnt[at(fd)];
    const int dual_f = (fd == kFoodInvertebrate || fd == kFoodSeed) ? feeder_face_cnt[at(kDieInvOrSeed)] : 0;

    f[fd] = 1.0f;
    f[5] = static_cast<float>(me_cnt) / 6.0f;
    f[6] = (me_cnt > 0) ? 1.0f : 0.0f;
    f[7] = static_cast<float>(opp_cnt) / 6.0f;
    f[8] = static_cast<float>(single_f) / 5.0f;
    f[9] = static_cast<float>(dual_f) / 5.0f;
    f[10] = (single_f > 0 || dual_f > 0) ? 1.0f : 0.0f;
    f[11] = static_cast<float>(std::max<int>(0, d.pending_food_rem[at(fd)])) / 3.0f;
    f[12] = (((d.pending_food_mask >> fd) & 1u) != 0u) ? 1.0f : 0.0f;
    f[13] = static_cast<float>(hand_food_demand[at(fd)]) / 8.0f;
    f[14] = static_cast<float>(hand_food_deficit[at(fd)]) / 8.0f;
    f[15] = static_cast<float>(tray_food_demand[at(fd)]) / 3.0f;
    f[16] = is_legal_now[at(kActGainFoodBase + fd)] ? 1.0f : 0.0f;
    f[17] = is_legal_now[at(kActPayFoodBase + fd)] ? 1.0f : 0.0f;
    f[18] = (((d.turn_gained_food_mask >> fd) & 1u) != 0u) ? 1.0f : 0.0f;
    f[19] = (d.phase == kPhaseSetup && d.pending_commits[at(me)][1] > 0) ? static_cast<float>(me_cnt) : 0.0f;
    f[20] = static_cast<float>(tot_spec_food_rem) / 3.0f;
    f[21] = net_pay_tokens_rem / 4.0f;
    f[22] = opp_kh_food_demand[at(fd)] / 5.0f;
    f[23] = opp_kh_food_deficit[at(fd)] / 5.0f;
    const int avail_fd = single_f + dual_f;
    const bool opp_starved = (opp_eval.total_food <= 1 && !opp_eval.has_forest_food_brown);
    f[24] = opp_starved ? 1.0f : 0.0f;
    f[25] = (avail_fd == 0) ? 1.0f : 0.0f;
    f[26] = (avail_fd == 1) ? 1.0f : 0.0f;
    f[27] = (avail_fd == 1 && opp_kh_food_deficit[at(fd)] > 0.0f) ? 1.0f : 0.0f;

    t[kRelKeyCol] = rel_food(fd);
  }

  // --- 6. kTokFeederFace (6 tokens: DieFace 0..5) ---
  for (int df = 0; df < kNumDieFaces; ++df) {
    float* t = push_tok(kTokFeederFace, kEntDieFaceBase + df, kAnchorDieFaceBase + df);
    float* f = t + kHeaderDim;
    const int cnt = feeder_face_cnt[at(df)];
    const int fd0 = (df < kNumFoods) ? df : static_cast<int>(kFoodInvertebrate);
    const int fd1 = (df == kDieInvOrSeed) ? static_cast<int>(kFoodSeed) : -1;
    const int rem_after = (cnt > 0) ? std::max(0, static_cast<int>(d.feeder_count) - 1) : 0;
    const int distinct_after = distinct_feeder_faces - (cnt == 1 ? 1 : 0);
    const bool taking_unlocks_reroll = (cnt > 0) && (rem_after == 0 || distinct_after <= 1);
    const int avail_fd0 = feeder_face_cnt[at(fd0)] +
                          ((fd0 == kFoodInvertebrate || fd0 == kFoodSeed) ? feeder_face_cnt[at(kDieInvOrSeed)] : 0);
    const int avail_fd1 = (fd1 >= 0) ? (feeder_face_cnt[at(fd1)] + feeder_face_cnt[at(kDieInvOrSeed)]) : 0;
    const bool gifting_reroll =
        taking_unlocks_reroll && !(d.phase == kPhaseGainFeederDie && d.pending_count > 1);
    const bool opp_starved = (opp_eval.total_food <= 1 && !opp_eval.has_forest_food_brown);

    f[df] = 1.0f;
    f[6] = static_cast<float>(cnt) / 5.0f;
    f[7] = (cnt > 0) ? 1.0f : 0.0f;
    f[8] = (cnt == d.feeder_count && d.feeder_count > 0) ? 1.0f : 0.0f;
    f[9] = static_cast<float>(std::max<int>(0, d.feeder_count)) / 5.0f;
    f[10] = (st.can_reroll_feeder() && d.pending_can_reroll > 0) ? 1.0f : 0.0f;
    f[11] = static_cast<float>(std::max<int>(0, eff_me_food[at(fd0)])) / 6.0f;
    f[12] = (fd1 >= 0) ? (static_cast<float>(std::max<int>(0, eff_me_food[at(fd1)])) / 6.0f) : 0.0f;
    f[13] = static_cast<float>(hand_food_deficit[at(fd0)]) / 8.0f;
    f[14] = (fd1 >= 0) ? (static_cast<float>(hand_food_deficit[at(fd1)]) / 8.0f) : 0.0f;
    const ActionId a0 = (df < kNumFoods) ? (kActFeederDieBase + df) : kActFeederInvOrSeedAsInv;
    f[15] = is_legal_now[at(a0)] ? 1.0f : 0.0f;
    f[16] = (df == kDieInvOrSeed && is_legal_now[at(kActFeederInvOrSeedAsSeed)]) ? 1.0f : 0.0f;
    f[17] = taking_unlocks_reroll ? 1.0f : 0.0f;
    f[18] = (cnt > 0) ? (static_cast<float>(rem_after) / 5.0f) : 0.0f;
    f[19] = (cnt == 1 && d.feeder_count == 1) ? 1.0f : 0.0f;
    f[20] = opp_kh_food_deficit[at(fd0)] / 5.0f;
    f[21] = (fd1 >= 0) ? (opp_kh_food_deficit[at(fd1)] / 5.0f) : 0.0f;
    f[22] = st.can_reroll_feeder() ? 1.0f : 0.0f;
    f[23] = (d.pending_can_reroll > 0) ? 1.0f : 0.0f;
    f[24] = gifting_reroll ? 1.0f : 0.0f;
    f[25] = (cnt > 0 && avail_fd0 == 1) ? 1.0f : 0.0f;
    f[26] = (fd1 >= 0 && cnt > 0 && avail_fd1 == 1) ? 1.0f : 0.0f;
    f[27] = opp_starved ? 1.0f : 0.0f;
    f[28] = (cnt > 0 && avail_fd0 == 1 && opp_kh_food_deficit[at(fd0)] > 0.0f) ? 1.0f : 0.0f;

    add_unique_link(t + kRelLinkCol, rel_food(fd0));
    if (fd1 >= 0) add_unique_link(t + kRelLinkCol, rel_food(fd1));
  }

  // Helper calculating a bird's bonus & goal hits for me (and goal hits for opp).
  auto eval_bird_synergy = [&](const BirdSpec& sp, float* out_me_bonus_delta, int* out_me_bonus_cnt,
                               int* out_first_bonus, bool* out_cur_goal, int* out_fut_goals,
                               int* out_first_goal_r) {
    float b_delta = 0.0f;
    int b_cnt = 0;
    int first_bn = -1;
    for (int bn = 0; bn < kNumBonuses; ++bn) {
      if (!me_active_bonus[at(bn)]) continue;
      const auto& bs = kBonusSpecs[at(bn)];
      if (!bird_can_help_bonus(bs, sp)) continue;
      b_cnt++;
      if (first_bn < 0) first_bn = bn;
      if (bs.kind == kBonusBirdMask) {
        const int q = me_bonus_qual[at(bn)];
        b_delta += static_cast<float>(bs.ScoreCount(q + 1) - bs.ScoreCount(q));
      }
    }
    bool cur_g = false;
    int fut_g = 0;
    int first_gr = -1;
    if (!d.terminal) {
      for (int r = round_clamped; r < kNumRounds; ++r) {
        const int gid = d.round_goals[at(r)];
        if (gid >= 0 && gid < kNumGoals && bird_can_help_goal(kGoalSpecs[at(gid)], sp)) {
          if (first_gr < 0) first_gr = r;
          if (r == round_clamped) cur_g = true;
          else fut_g++;
        }
      }
    }
    *out_me_bonus_delta = b_delta;
    *out_me_bonus_cnt = b_cnt;
    *out_first_bonus = first_bn;
    *out_cur_goal = cur_g;
    *out_fut_goals = fut_g;
    *out_first_goal_r = first_gr;
  };

  auto populate_bird_rel_links = [&](float* t, const BirdSpec& sp, int first_bn, int first_gr) {
    t[kRelKeyCol] = rel_nest(sp.nest);
    for (int h = 0; h < kNumHabitats; ++h) {
      if (sp.CanLiveIn(static_cast<Habitat>(h))) {
        add_unique_link(t + kRelLinkCol, rel_hab(true, h));
        break;
      }
    }
    for (int fd = 0; fd < kNumFoods; ++fd) {
      if (sp.food_cost[at(fd)] > 0) {
        add_unique_link(t + kRelLinkCol, rel_food(fd));
        break;
      }
    }
    if (first_bn >= 0) add_unique_link(t + kRelLinkCol, rel_bonus(first_bn));
    if (first_gr >= 0) add_unique_link(t + kRelLinkCol, rel_goal(first_gr));
  };

  auto eval_seat_bird_goal_and_opp_synergy = [&](const BirdSpec& sp, int seat, bool* out_cur_g,
                                                 int* out_fut_g, int* out_first_gr,
                                                 float* out_cur_vp_swing) {
    bool cg = false;
    int fg = 0, fgr = -1;
    float cur_swing = 0.0f;
    if (!d.terminal) {
      for (int r = round_clamped; r < kNumRounds; ++r) {
        const int gid = d.round_goals[at(r)];
        if (gid < 0 || gid >= kNumGoals) continue;
        const auto& gs = kGoalSpecs[at(gid)];
        bool open_hab_helps = false;
        for (int h = 0; h < kNumHabitats; ++h) {
          if (sp.CanLiveIn(static_cast<Habitat>(h)) &&
              d.hab_count[at(seat)][at(h)] < kMaxHabitatSlots &&
              bird_can_help_goal(gs, sp, h)) {
            open_hab_helps = true;
            break;
          }
        }
        if (!open_hab_helps) continue;
        if (fgr < 0) fgr = r;
        if (r == round_clamped) {
          cg = true;
          const int p0 = st.eval_goal_progress(0, gid);
          const int p1 = st.eval_goal_progress(1, gid);
          const auto [v0, v1] = ScoreGoal2P(d.goal_board_type, r, gid, p0, p1);
          const auto [n0, n1] =
              ScoreGoal2P(d.goal_board_type, r, gid, p0 + (seat == 0 ? 1 : 0), p1 + (seat == 1 ? 1 : 0));
          const float imm_w = (gs.kind == kGoalBirdsInHabitat || gs.kind == kGoalTotalBirds) ? 1.0f : 0.55f;
          const int base_diff = (seat == 0) ? (v0 - v1) : (v1 - v0);
          const int next_diff = (seat == 0) ? (n0 - n1) : (n1 - n0);
          cur_swing = imm_w * static_cast<float>(next_diff - base_diff);
        } else {
          fg++;
        }
      }
    }
    *out_cur_g = cg;
    *out_fut_g = fg;
    *out_first_gr = fgr;
    *out_cur_vp_swing = cur_swing;
  };

  auto eval_opp_board_bonus_synergy = [&](const BirdSpec& sp) -> float {
    float syn = 0.0f;
    for (int bn = 0; bn < kNumBonuses; ++bn) {
      const float w = opp_bonus_weights[at(bn)];
      if (w <= 1e-5f) continue;
      const auto& bs = kBonusSpecs[at(bn)];
      if (!bird_can_help_bonus(bs, sp)) continue;
      const int q = count_qualifying_for_bonus(d, opp, bn);
      const float gain = (bs.kind == kBonusBirdMask)
                             ? static_cast<float>(bs.ScoreCount(q + 1) - bs.ScoreCount(q))
                             : ((bs.kind == kBonusBirdsWith4PlusEggs) ? 0.8f : 0.5f);
      syn += w * std::max(0.5f, gain);
    }
    if (sp.nest >= 0 && sp.nest < 5 && opp_eval.total_birds > 0) {
      syn += 0.35f * static_cast<float>(opp_eval.nest_counts[at(sp.nest)]) /
             static_cast<float>(std::max(3, opp_eval.total_birds));
    }
    return syn;
  };

  // --- 7. kTokTrayOrDisplayBird (up to 3 face-up tray + up to 3 Oystercatcher display birds) ---
  auto emit_public_offer_bird = [&](int b, int slot_idx, bool is_tray) {
    if (b < 0 || b >= kNumBirds) return;
    const auto& sp = kBirdSpecs[at(b)];
    const int anchor = is_tray ? (kAnchorTrayBase + slot_idx)
                               : ((d.phase == kPhaseDraftDisplay) ? (kAnchorBirdBase + b) : -1);
    float* t = push_tok(kTokTrayOrDisplayBird, kEntBirdBase + b, anchor);
    float* f = t + kHeaderDim;
    write_bird_static_features(f, sp, round_clamped, pred_ctx, white_draw2_keep1_bonus_ev[at(me)]);

    float b_delta = 0.0f, me_cur_swing = 0.0f, opp_cur_swing = 0.0f;
    int b_cnt = 0, first_bn = -1, fut_g = 0, first_gr = -1, opp_fut_g = 0, opp_fgr = -1;
    bool cur_g = false, opp_cur_g = false;
    eval_bird_synergy(sp, &b_delta, &b_cnt, &first_bn, &cur_g, &fut_g, &first_gr);
    bool dummy_me_cg = false;
    int dummy_me_fg = 0, dummy_me_fgr = -1;
    eval_seat_bird_goal_and_opp_synergy(sp, me, &dummy_me_cg, &dummy_me_fg, &dummy_me_fgr, &me_cur_swing);
    eval_seat_bird_goal_and_opp_synergy(sp, opp, &opp_cur_g, &opp_fut_g, &opp_fgr, &opp_cur_swing);

    int me_food_def = 0, me_ovp = 0, opp_food_def = 0, opp_ovp = 0;
    eval_food_cost_fit(eff_me_food, sp, &me_food_def, &me_ovp);
    eval_food_cost_fit(d.food[at(opp)], sp, &opp_food_def, &opp_ovp);
    int opp_min_egg_c = 2;
    for (int h = 0; h < kNumHabitats; ++h) {
      if (sp.CanLiveIn(static_cast<Habitat>(h)) && d.hab_count[at(opp)][at(h)] < kMaxHabitatSlots) {
        opp_min_egg_c = std::min<int>(opp_min_egg_c, kPlayBirdEggCost[at(d.hab_count[at(opp)][at(h)])]);
      }
    }

    f[40] = is_tray ? 1.0f : 0.0f;
    f[41] = is_tray ? 0.0f : 1.0f;
    if (slot_idx >= 0 && slot_idx < 3) f[42 + slot_idx] = 1.0f;
    f[45] = (me_food_def == 0) ? 1.0f : 0.0f;
    f[46] = can_play_bird_anywhere(st, me, b) ? 1.0f : 0.0f;
    f[47] = can_afford_bird_food(d, opp, b) ? 1.0f : 0.0f;
    f[48] = can_play_bird_anywhere(st, opp, b) ? 1.0f : 0.0f;
    f[49] = b_delta / 5.0f;
    f[50] = static_cast<float>(b_cnt) / 3.0f;
    f[51] = cur_g ? 1.0f : 0.0f;
    f[52] = static_cast<float>(fut_g) / 3.0f;
    f[53] = opp_cur_g ? 1.0f : 0.0f;
    f[54] = static_cast<float>(opp_fut_g) / 3.0f;
    f[55] = (is_tray && (me_eval.eff_cubes_in_round + opp_eval.eff_cubes_in_round) <= 1) ? 1.0f : 0.0f;
    const ActionId pick_act = is_tray ? (kActTrayBase + slot_idx) : (kActBirdBase + b);
    f[56] = is_legal_now[at(pick_act)] ? 1.0f : 0.0f;
    f[57] = me_cur_swing / 7.0f;
    f[58] = opp_cur_swing / 7.0f;
    f[59] = static_cast<float>(opp_food_def) / 3.0f;
    f[60] = static_cast<float>(opp_min_egg_c) / 2.0f;
    f[61] = eval_opp_board_bonus_synergy(sp) / 4.0f;
    f[62] = static_cast<float>(me_food_def) / 3.0f;
    bool opp_unlocks_row = false;
    bool me_unlocks_row = false;
    for (int h = 0; h < kNumHabitats; ++h) {
      const auto hab = static_cast<Habitat>(h);
      if (can_play_bird_in_hab(st, opp, b, hab)) f[63 + h] = 1.0f;
      if (sp.CanLiveIn(hab)) {
        const int oc = d.hab_count[at(opp)][at(h)];
        if (oc < kMaxHabitatSlots &&
            (kHabitatBaseYield[at(h)][at(oc + 1)] > kHabitatBaseYield[at(h)][at(oc)] ||
             kHabitatCanTrade[at(h)][at(oc + 1)] > kHabitatCanTrade[at(h)][at(oc)])) {
          opp_unlocks_row = true;
        }
        const int mc = d.hab_count[at(me)][at(h)];
        if (mc < kMaxHabitatSlots &&
            (kHabitatBaseYield[at(h)][at(mc + 1)] > kHabitatBaseYield[at(h)][at(mc)] ||
             kHabitatCanTrade[at(h)][at(mc + 1)] > kHabitatCanTrade[at(h)][at(mc)])) {
          me_unlocks_row = true;
        }
      }
    }
    f[66] = static_cast<float>(std::max(0, opp_min_egg_c - opp_eval.total_eggs)) / 2.0f;
    f[67] = can_reach_food_with_feeder_supply(d, opp, d.food[at(opp)], sp, feeder_face_cnt) ? 1.0f : 0.0f;
    f[68] = opp_unlocks_row ? 1.0f : 0.0f;
    f[69] = is_premier_engine_bird(sp, pred_ctx) ? 1.0f : 0.0f;
    f[70] = can_reach_food_with_feeder_supply(d, me, eff_me_food, sp, feeder_face_cnt) ? 1.0f : 0.0f;
    f[71] = (sp.power_kind == kPowerDrawBonusKeep) ? (white_draw2_keep1_bonus_ev[at(opp)] / 8.0f) : 0.0f;
    f[72] = me_unlocks_row ? 1.0f : 0.0f;

    if (d.phase != kPhaseSetup) {
      const bool me_ok =
          is_tray ? (me_can_draw_play_tray && slot_idx >= 0 && slot_idx < kTraySize &&
                     me_tray_res[at(slot_idx)].allocated_horizon)
                  : (me_can_play_display && slot_idx >= 0 && slot_idx < kMaxDisplayBirds &&
                     me_disp_res[at(slot_idx)].allocated_horizon);
      const bool opp_ok =
          is_tray ? (opp_can_draw_play_tray && slot_idx >= 0 && slot_idx < kTraySize &&
                     opp_tray_res[at(slot_idx)].allocated_horizon)
                  : (opp_can_play_display && slot_idx >= 0 && slot_idx < kMaxDisplayBirds &&
                     opp_disp_res[at(slot_idx)].allocated_horizon);
      // Layer 2: explicit tray plan flags (Layer-1 objective facts stay 100% intact)
      f[87] = me_ok ? 1.0f : 0.0f;
      f[88] = opp_ok ? 1.0f : 0.0f;
      // Layer 3: strictly gated deduplicated preview yields
      if (me_ok) {
        const auto& mr = is_tray ? me_tray_res[at(slot_idx)] : me_disp_res[at(slot_idx)];
        f[49] = mr.dedup_b_delta / 5.0f;
        f[57] = mr.dedup_cur_swing / 7.0f;
        f[86] = (sp.power_kind == kPowerDrawBonusKeep) ? (white_draw2_keep1_bonus_ev[at(me)] / 8.0f) : 0.0f;
      } else {
        f[49] = 0.0f;
        f[57] = 0.0f;
        f[86] = 0.0f;
      }
      if (opp_ok) {
        const auto& orr = is_tray ? opp_tray_res[at(slot_idx)] : opp_disp_res[at(slot_idx)];
        f[58] = orr.dedup_cur_swing / 7.0f;
        f[71] = (sp.power_kind == kPowerDrawBonusKeep) ? (white_draw2_keep1_bonus_ev[at(opp)] / 8.0f) : 0.0f;
      } else {
        f[58] = 0.0f;
        f[61] = 0.0f;
        f[71] = 0.0f;
      }
    }

    populate_bird_rel_links(t, sp, first_bn, first_gr >= 0 ? first_gr : opp_fgr);
    for (int h = 0; h < kNumHabitats; ++h) {
      if (sp.CanLiveIn(static_cast<Habitat>(h))) {
        add_unique_link(t + kRelLinkCol, rel_hab(false, h));
        break;
      }
    }
  };
  for (int i = 0; i < kTraySize; ++i) emit_public_offer_bird(d.tray_birds[at(i)], i, true);
  for (int i = 0; i < kMaxDisplayBirds; ++i) emit_public_offer_bird(d.display_birds[at(i)], i, false);

  // --- 8. kTokHandBird (me's setup_dealt_birds during kPhaseSetup, else me's hand_has_bird + in-flight pending_bird) ---
  auto emit_hand_bird = [&](int b, bool in_setup, int setup_slot, bool is_pending_play) {
    if (b < 0 || b >= kNumBirds) return;
    const auto& sp = kBirdSpecs[at(b)];
    const int anchor = (d.phase == kPhaseDraftDisplay || is_pending_play) ? -1 : (kAnchorBirdBase + b);
    float* t = push_tok(kTokHandBird, kEntBirdBase + b, anchor);
    float* f = t + kHeaderDim;
    write_bird_static_features(f, sp, round_clamped, pred_ctx, white_draw2_keep1_bonus_ev[at(me)]);

    float b_delta = 0.0f, me_cur_swing = 0.0f;
    int b_cnt = 0, first_bn = -1, fut_g = 0, first_gr = -1, dummy_fg = 0, dummy_fgr = -1;
    bool cur_g = false, dummy_cg = false;
    eval_bird_synergy(sp, &b_delta, &b_cnt, &first_bn, &cur_g, &fut_g, &first_gr);
    eval_seat_bird_goal_and_opp_synergy(sp, me, &dummy_cg, &dummy_fg, &dummy_fgr, &me_cur_swing);

    int food_def = 0, overpay = 0;
    eval_food_cost_fit(eff_me_food, sp, &food_def, &overpay);
    int min_egg_c = 3;
    bool unlocks_tier = false;
    bool triggers_opp_play_pink = false;
    for (int h = 0; h < kNumHabitats; ++h) {
      const auto hab = static_cast<Habitat>(h);
      if (!sp.CanLiveIn(hab)) continue;
      const int col = d.hab_count[at(me)][at(h)];
      if (col < kMaxHabitatSlots) {
        min_egg_c = std::min<int>(min_egg_c, kPlayBirdEggCost[at(col)]);
        if (col == 0 || col == 1 || col == 3) unlocks_tier = true;
        if (opp_pink.on_play_hab[at(h)]) triggers_opp_play_pink = true;
      }
      if (!in_setup && (is_pending_play || can_play_bird_in_hab(st, me, b, hab))) f[48 + h] = 1.0f;
    }
    if (min_egg_c > 2) min_egg_c = 2;
    const auto forced_h = (d.phase == kPhasePowerPlayAdditionalBird)
                              ? static_cast<Habitat>(d.pending_forced_hab)
                              : kHabNone;

    f[40] = in_setup ? 1.0f : 0.0f;
    if (in_setup && setup_slot >= 0 && setup_slot < kStartDealBirds) {
      f[41 + setup_slot] = 1.0f;
      if (d.pending_commits[at(me)][0] > 0) {
        const int bm = d.pending_commits[at(me)][0] - 1;
        const bool kept = (((bm >> setup_slot) & 1) != 0);
        f[46] = kept ? 1.0f : 0.0f;
        f[63] = kept ? 0.0f : 1.0f;
      }
    }
    f[47] = (!in_setup && (is_pending_play || can_play_bird_anywhere(st, me, b, forced_h))) ? 1.0f : 0.0f;
    f[51] = (food_def == 0) ? 1.0f : 0.0f;
    f[52] = static_cast<float>(food_def) / 3.0f;
    f[53] = static_cast<float>(overpay) / 3.0f;
    f[54] = static_cast<float>(min_egg_c) / 2.0f;
    f[55] = static_cast<float>(std::max(0, min_egg_c - me_eval.total_eggs)) / 2.0f;
    f[56] = b_delta / 5.0f;
    f[57] = static_cast<float>(b_cnt) / 3.0f;
    f[58] = cur_g ? 1.0f : 0.0f;
    f[59] = static_cast<float>(fut_g) / 3.0f;
    f[60] = unlocks_tier ? 1.0f : 0.0f;
    f[61] = ((d.phase == kPhaseTradeDiscardCard || d.phase == kPhasePowerTuckFromHand ||
              d.phase == kPhaseDiscardHand || d.phase == kPhasePinkResolve) &&
             is_legal_now[at(kActBirdBase + b)])
                ? 1.0f
                : 0.0f;
    f[62] = (static_cast<float>(sp.vp) + kBirdGmMargin[at(b)][0] + 1.5f * static_cast<float>(b_cnt) -
             1.2f * static_cast<float>(sp.total_food_cost)) /
            10.0f;
    f[64] = is_pending_play ? 1.0f : 0.0f;
    if (is_pending_play && d.pending_hab >= 0 && d.pending_hab < kNumHabitats) {
      f[65 + d.pending_hab] = 1.0f;
    }
    f[68] = triggers_opp_play_pink ? 1.0f : 0.0f;
    f[69] = me_cur_swing / 7.0f;
    f[70] = 0.0f;
    f[71] = 0.0f;
    f[72] = 0.0f;
    f[73] = can_reach_food_with_feeder_supply(d, me, eff_me_food, sp, feeder_face_cnt) ? 1.0f : 0.0f;
    f[87] = is_premier_engine_bird(sp, pred_ctx) ? 1.0f : 0.0f;

    if (!in_setup) {
      const BirdAllocResult ares =
          (me_inflight_active && b == d.pending_bird)
              ? inflight_res_me
              : ((me_hand_idx[at(b)] >= 0) ? me_hand_res[at(me_hand_idx[at(b)])] : BirdAllocResult{});
      // Layer 1 independent per-card facts (f[0..39, 47..55, 57..59, 61, 68, 73..85, 87]) stay intact!
      // Layer 2 explicit budget plan flags
      f[70] = ares.allocated_now ? 1.0f : 0.0f;
      f[71] = ares.allocated_horizon ? 1.0f : 0.0f;
      f[72] = ares.allocated_horizon ? 0.0f : 1.0f;
      // Layer 3 strictly gated deduplicated preview yields
      if (ares.allocated_horizon) {
        f[56] = ares.dedup_b_delta / 5.0f;
        f[60] = ares.dedup_unlocks_tier ? 1.0f : 0.0f;
        f[62] = ares.dedup_net_vp / 10.0f;
        f[69] = ares.dedup_cur_swing / 7.0f;
        f[86] = (sp.power_kind == kPowerDrawBonusKeep) ? (white_draw2_keep1_bonus_ev[at(me)] / 8.0f) : 0.0f;
      } else {
        f[56] = 0.0f;
        f[60] = 0.0f;
        f[62] = 0.0f;
        f[69] = 0.0f;
        f[86] = 0.0f;
      }
    }

    populate_bird_rel_links(t, sp, first_bn, first_gr);
  };
  if (d.phase == kPhaseSetup) {
    for (int i = 0; i < kStartDealBirds; ++i) emit_hand_bird(d.setup_dealt_birds[at(me)][at(i)], true, i, false);
  } else {
    for (int b = 0; b < kNumBirds; ++b) {
      if (d.hand_has_bird[at(me)][at(b)] == 1) {
        emit_hand_bird(b, false, -1, me_inflight_active && b == d.pending_bird);
      }
    }
    if (me_has_inflight_bird) emit_hand_bird(d.pending_bird, false, -1, true);
  }

  // --- 9. kTokBonusCard (me's held bonus_has_card + setup_dealt_bonuses + pending_bonus_choices) ---
  const bool masked_setup_bonuses =
      (d.phase == kPhaseSetup &&
       d.setup_dealt_bonuses[at(me)][0] == WingspanState::kPlaceholderInt8);
  const bool masked_draw_bonuses =
      (d.phase == kPhasePowerChooseBonus &&
       d.pending_bonus_choices[at(me)][0] == WingspanState::kPlaceholderInt8);
  for (int bn = 0; bn < kNumBonuses; ++bn) {
    if (!d.is_bonus_enabled(bn)) continue;
    const bool is_held = (d.bonus_has_card[at(me)][at(bn)] == 1);
    const bool is_setup =
        (d.phase == kPhaseSetup &&
         (masked_setup_bonuses || d.setup_dealt_bonuses[at(me)][0] == bn ||
          d.setup_dealt_bonuses[at(me)][1] == bn));
    const bool is_draw =
        (d.phase == kPhasePowerChooseBonus &&
         (masked_draw_bonuses || d.pending_bonus_choices[at(me)][0] == bn ||
          d.pending_bonus_choices[at(me)][1] == bn));
    if (!is_held && !is_setup && !is_draw) continue;

    const auto& bs = kBonusSpecs[at(bn)];
    float* t = push_tok(kTokBonusCard, kEntBonusBase + bn, kAnchorBonusBase + bn);
    float* f = t + kHeaderDim;

    const int qual = count_qualifying_for_bonus(d, me, bn);
    const int cur_vp = bs.ScoreCount(qual);
    int hand_m = 0;
    if (d.phase == kPhaseSetup) {
      const int c0 = d.pending_commits[at(me)][0];
      for (int i = 0; i < kStartDealBirds; ++i) {
        if (c0 > 0 && (((c0 - 1) >> i) & 1) == 0) continue;
        const int sb = d.setup_dealt_birds[at(me)][at(i)];
        if (sb >= 0 && bird_can_help_bonus(bs, kBirdSpecs[at(sb)])) hand_m++;
      }
    } else {
      for (std::size_t i = 0; i < me_hand_birds.size(); ++i) {
        if (me_hand_res[i].allocated_horizon &&
            bird_can_help_bonus(bs, kBirdSpecs[at(me_hand_birds[i])])) {
          hand_m++;
        }
      }
      if (me_inflight_active && inflight_res_me.allocated_horizon &&
          bird_can_help_bonus(bs, kBirdSpecs[at(d.pending_bird)])) {
        hand_m++;
      }
    }
    int tray_m = 0;
    for (int i = 0; i < kTraySize; ++i) {
      const int tb = d.tray_birds[at(i)];
      if (tb >= 0 &&
          (d.phase == kPhaseSetup || (me_can_draw_play_tray && me_tray_res[at(i)].allocated_horizon)) &&
          bird_can_help_bonus(bs, kBirdSpecs[at(tb)])) {
        tray_m++;
      }
    }

    int next_need = 0;
    int next_gain = 0;
    if (bs.per_bird_vp > 0) {
      next_need = 1;
      next_gain = bs.per_bird_vp;
    } else if (bs.tier1_min > 0 && qual < bs.tier1_min) {
      next_need = bs.tier1_min - qual;
      next_gain = bs.tier1_vp;
    } else if (bs.tier2_min > 0 && qual < bs.tier2_min) {
      next_need = bs.tier2_min - qual;
      next_gain = bs.tier2_vp - cur_vp;
    }
    const int reach_vp = bs.ScoreCount(qual + hand_m + tray_m);

    f[0] = is_held ? 1.0f : 0.0f;
    f[1] = is_setup ? 1.0f : 0.0f;
    f[2] = is_draw ? 1.0f : 0.0f;
    f[3 + static_cast<int>(bs.kind)] = 1.0f;
    f[8] = (bs.per_bird_vp > 0) ? 1.0f : 0.0f;
    f[9] = static_cast<float>(bs.per_bird_vp) / 3.0f;
    f[10] = static_cast<float>(bs.tier1_min) / 8.0f;
    f[11] = static_cast<float>(bs.tier1_vp) / 8.0f;
    f[12] = static_cast<float>(bs.tier2_min) / 8.0f;
    f[13] = static_cast<float>(bs.tier2_vp) / 8.0f;
    f[14] = static_cast<float>(bs.eligible_deck_count) / 100.0f;
    f[15] = static_cast<float>(qual) / 8.0f;
    f[16] = static_cast<float>(hand_m) / 5.0f;
    f[17] = static_cast<float>(tray_m) / 3.0f;
    f[18] = static_cast<float>(cur_vp) / 10.0f;
    f[19] = static_cast<float>(next_need) / 6.0f;
    f[20] = static_cast<float>(next_gain) / 8.0f;
    f[21] = static_cast<float>(reach_vp) / 10.0f;
    f[22] = static_cast<float>(reach_vp - cur_vp) / 8.0f;
    f[23] = kBonusGmExpectedVp[at(bn)] / 8.0f;
    int unseen_m = 0, disc_m = 0, opp_board_m = 0;
    for (int bid : ubi.unseen_birds) {
      if (bird_can_help_bonus(bs, kBirdSpecs[at(bid)])) ++unseen_m;
    }
    for (int bid : ubi.known_discarded_birds) {
      if (bird_can_help_bonus(bs, kBirdSpecs[at(bid)])) ++disc_m;
    }
    if (bs.kind == kBonusBirdMask || bs.kind == kBonusBirdsWith4PlusEggs || bs.kind == kBonusBirdsWith1PlusEggs) {
      for (int h = 0; h < kNumHabitats; ++h) {
        for (int c = 0; c < d.hab_count[at(opp)][at(h)]; ++c) {
          const int ob = d.slot_bird[at(opp)][at(h)][at(c)];
          if (ob >= 0 && bird_can_help_bonus(bs, kBirdSpecs[at(ob)])) ++opp_board_m;
        }
      }
    }
    const float unseen_rate = ubi.unseen_birds.empty()
                                  ? 0.0f
                                  : (static_cast<float>(unseen_m) / static_cast<float>(ubi.unseen_birds.size()));
    const float exp_future_m = unseen_rate * me_eval.card_draw_rate *
                                   std::min(4.0f, 0.35f * static_cast<float>(me_eval.total_rem_turns_game)) +
                               static_cast<float>(hand_m + tray_m);
    f[24] = static_cast<float>(unseen_m) / 40.0f;
    f[25] = unseen_rate;
    f[26] = static_cast<float>(disc_m) / 15.0f;
    f[27] = static_cast<float>(opp_board_m) / 8.0f;
    f[28] = (next_need > 0) ? (std::clamp(exp_future_m / static_cast<float>(next_need), 0.0f, 2.0f) / 2.0f) : 1.0f;

    t[kRelKeyCol] = rel_bonus(bn);
    if (!d.terminal) {
      add_unique_link(t + kRelLinkCol, rel_goal(round_clamped));
    }
  }

  // --- 10. kTokBoardBird (occupied me board birds with slot anchors + occupied opp board birds) ---
  for (int rel_seat = 0; rel_seat < kNumPlayers; ++rel_seat) {
    const bool is_me = (rel_seat == 0);
    const int p = is_me ? me : opp;
    const auto& s_p = is_me ? me_eval : opp_eval;
    std::array<std::array<float, kMaxHabitatSlots>, kNumHabitats> dedup_lay_goal{};
    std::array<std::array<float, kMaxHabitatSlots>, kNumHabitats> dedup_lay_bonus{};
    compute_dedup_board_egg_deltas(st, s_p, p, round_clamped, is_me, me_active_bonus, me_bonus_qual,
                                   is_legal_now, &dedup_lay_goal, &dedup_lay_bonus);
    for (int h = 0; h < kNumHabitats; ++h) {
      const int n = d.hab_count[at(p)][at(h)];
      for (int c = 0; c < n; ++c) {
        const int b = d.slot_bird[at(p)][at(h)][at(c)];
        if (b < 0 || b >= kNumBirds) continue;
        const auto& sp = kBirdSpecs[at(b)];
        const int slot = h * kMaxHabitatSlots + c;
        float* t = push_tok(kTokBoardBird, kEntBirdBase + b, is_me ? (kAnchorSlotBase + slot) : -1);
        float* f = t + kHeaderDim;
        write_bird_static_features(f, sp, round_clamped, pred_ctx, 0.0f);

        const int eg = d.slot_eggs[at(p)][at(h)][at(c)];
        const int ca = d.slot_cached[at(p)][at(h)][at(c)];
        const int tu = d.slot_tucked[at(p)][at(h)][at(c)];
        const int room = std::max(0, static_cast<int>(sp.egg_limit) - eg);
        const bool pk_used = (d.pink_used[at(p)][at(h)][at(c)] != 0);

        int b_matches = 0;
        int first_bn = -1;
        if (is_me) {
          for (int bn = 0; bn < kNumBonuses; ++bn) {
            if (me_active_bonus[at(bn)] && bird_can_help_bonus(kBonusSpecs[at(bn)], sp)) {
              b_matches++;
              if (first_bn < 0) first_bn = bn;
            }
          }
        }
        int g_matches = 0;
        int first_gr = -1;
        const float lay_goal_delta = dedup_lay_goal[at(h)][at(c)];
        float pay_goal_loss = 0.0f;
        if (!d.terminal) {
          for (int r = round_clamped; r < kNumRounds; ++r) {
            const int gid = d.round_goals[at(r)];
            if (gid < 0 || gid >= kNumGoals) continue;
            const auto& gs = kGoalSpecs[at(gid)];
            if (bird_can_help_goal(gs, sp, h)) {
              g_matches++;
              if (first_gr < 0) first_gr = r;
            }
            const float p_step = egg_goal_step(gs, s_p.row_eggs, sp, h, eg, room, false);
            const float r_w = (r == round_clamped) ? 1.0f : 0.55f;
            if (p_step > 0.0f) {
              const int p0 = st.eval_goal_progress(0, gid);
              const int p1 = st.eval_goal_progress(1, gid);
              const auto [v0, v1] = ScoreGoal2P(d.goal_board_type, r, gid, p0, p1);
              const auto [n0, n1] = ScoreGoal2P(d.goal_board_type, r, gid,
                                                std::max(0, p0 - (p == 0 ? 1 : 0)),
                                                std::max(0, p1 - (p == 1 ? 1 : 0)));
              const int loss = (p == 0) ? ((v0 - v1) - (n0 - n1)) : ((v1 - v0) - (n1 - n0));
              pay_goal_loss += r_w * std::max(p_step, static_cast<float>(loss));
            }
          }
        }
        const float lay_bonus_delta = is_me ? dedup_lay_bonus[at(h)][at(c)] : 0.0f;
        float pay_bonus_loss = 0.0f;
        if (is_me) {
          for (int bn = 0; bn < kNumBonuses; ++bn) {
            if (!me_active_bonus[at(bn)]) continue;
            const auto& bs = kBonusSpecs[at(bn)];
            const int q = me_bonus_qual[at(bn)];
            if (bs.kind == kBonusBirdsWith1PlusEggs) {
              if (eg == 1) {
                pay_bonus_loss += std::max(0.6f, static_cast<float>(bs.ScoreCount(q) - bs.ScoreCount(std::max(0, q - 1))));
              }
            } else if (bs.kind == kBonusBirdsWith4PlusEggs && sp.egg_limit >= 4) {
              if (eg == 4) pay_bonus_loss += 1.0f;
            }
          }
        }

        f[40] = is_me ? 1.0f : -1.0f;
        f[41 + h] = 1.0f;
        f[44 + c] = 1.0f;
        f[49] = (c == n - 1) ? 1.0f : 0.0f;
        f[50] = (p == d.turn_owner && d.active_habitat == h && d.brown_col == c) ? 1.0f : 0.0f;
        f[51] = (p == st.current_player() && d.active_slot == slot) ? 1.0f : 0.0f;
        f[52] = static_cast<float>(eg) / 6.0f;
        f[53] = static_cast<float>(room) / 6.0f;
        f[54] = (room > 0) ? 1.0f : 0.0f;
        f[55] = (eg > 0) ? 1.0f : 0.0f;
        f[56] = static_cast<float>(ca) / 8.0f;
        f[57] = static_cast<float>(tu) / 10.0f;
        f[58] = static_cast<float>(sp.vp + eg + ca + tu) / 15.0f;
        f[59] = (sp.power_color == kColorPink && sp.power_kind != kPowerNone && !pk_used) ? 1.0f : 0.0f;
        f[60] = pk_used ? 1.0f : 0.0f;
        f[61] = is_me ? (static_cast<float>(b_matches) / 3.0f) : 0.0f;
        f[62] = static_cast<float>(g_matches) / 3.0f;
        const bool slot_leg = is_me && is_legal_now[at(kActSlotBase + slot)];
        f[63] = (slot_leg && (d.phase == kPhaseLayEggs || d.phase == kPhasePowerLayEggs ||
                              d.phase == kPhasePinkResolve))
                    ? 1.0f
                    : 0.0f;
        f[64] = (slot_leg && (d.phase == kPhasePlayPayEggs || d.phase == kPhaseTradePayEgg ||
                              d.phase == kPhasePowerPayEgg))
                    ? 1.0f
                    : 0.0f;
        bool is_queued_pink = false;
        for (int qi = 0; qi < std::clamp<int>(d.pink_q_len, 0, kMaxPinkQueue); ++qi) {
          if (d.pink_q_player[at(qi)] == p && d.pink_q_slot[at(qi)] == slot) {
            is_queued_pink = true;
            break;
          }
        }
        const bool in_egg_lay_plan = (lay_goal_delta > 0.0f || lay_bonus_delta > 0.0f);
        f[65] = (slot_leg && d.phase == kPhasePowerChooseRepeatTarget) ? 1.0f : 0.0f;
        f[66] = in_egg_lay_plan ? 1.0f : 0.0f;
        f[67] = (is_me && d.pending_exclude_slot == slot) ? 1.0f : 0.0f;
        f[68] = (d.pink_q_len > 0 && d.pink_q_player[0] == p && d.pink_q_slot[0] == slot) ? 1.0f : 0.0f;
        f[69] = is_queued_pink ? 1.0f : 0.0f;
        f[70] = in_egg_lay_plan ? (lay_goal_delta / 4.0f) : 0.0f;
        f[71] = in_egg_lay_plan ? (lay_bonus_delta / 3.0f) : 0.0f;
        f[72] = pay_goal_loss / 4.0f;
        f[73] = pay_bonus_loss / 3.0f;
        f[87] = in_egg_lay_plan ? 1.0f : 0.0f;
        f[88] = (p == d.turn_owner && d.active_slot == slot) ? 1.0f : 0.0f;
        f[89] = (d.active_spec_bird == b) ? 1.0f : 0.0f;

        t[kRelKeyCol] = rel_hab(is_me, h);
        add_unique_link(t + kRelLinkCol, rel_hab(is_me, h));
        if (sp.power_food_a >= 0 && sp.power_food_a < kNumFoods) {
          add_unique_link(t + kRelLinkCol, rel_food(sp.power_food_a));
        }
        if (is_me && first_bn >= 0) add_unique_link(t + kRelLinkCol, rel_bonus(first_bn));
        if (first_gr >= 0) add_unique_link(t + kRelLinkCol, rel_goal(first_gr));
      }
    }
  }

  // --- 11. kTokOppKnownHandBird (known + maybe_public survival-aware, unanchored, opp rel_hab 4..6) ---
  auto emit_opp_known_hand_bird = [&](int b, bool is_inflight, bool is_certain,
                                      float survival_prob, int tucks_since_take) {
    if (b < 0 || b >= kNumBirds) return;
    const auto& sp = kBirdSpecs[at(b)];
    float* t = push_tok(kTokOppKnownHandBird, kEntBirdBase + b, -1);
    float* f = t + kHeaderDim;
    write_bird_static_features(f, sp, round_clamped, pred_ctx, 0.0f);

    bool opp_cur_g = false;
    int opp_fut_g = 0, opp_fgr = -1;
    float opp_cur_swing = 0.0f;
    eval_seat_bird_goal_and_opp_synergy(sp, opp, &opp_cur_g, &opp_fut_g, &opp_fgr, &opp_cur_swing);

    int opp_food_def = 0, opp_ovp = 0;
    eval_food_cost_fit(d.food[at(opp)], sp, &opp_food_def, &opp_ovp);
    int opp_min_egg_c = 3;
    bool opp_unlocks_tier = false;
    for (int h = 0; h < kNumHabitats; ++h) {
      const auto hab = static_cast<Habitat>(h);
      if (!sp.CanLiveIn(hab)) continue;
      const int col = d.hab_count[at(opp)][at(h)];
      if (col < kMaxHabitatSlots) {
        opp_min_egg_c = std::min<int>(opp_min_egg_c, kPlayBirdEggCost[at(col)]);
        if (col == 0 || col == 1 || col == 3) opp_unlocks_tier = true;
      }
      if (is_inflight || can_play_bird_in_hab(st, opp, b, hab)) f[47 + h] = 1.0f;
    }
    if (opp_min_egg_c > 2) opp_min_egg_c = 2;

    f[40] = -1.0f;  // opp seat sign
    f[44] = is_inflight ? 1.0f : 0.0f;
    f[45] = (opp_food_def == 0) ? 1.0f : 0.0f;
    f[46] = (is_inflight || can_play_bird_anywhere(st, opp, b)) ? 1.0f : 0.0f;
    f[50] = static_cast<float>(opp_food_def) / 3.0f;
    f[51] = static_cast<float>(opp_ovp) / 3.0f;
    f[52] = static_cast<float>(opp_min_egg_c) / 2.0f;
    f[53] = static_cast<float>(std::max(0, opp_min_egg_c - opp_eval.total_eggs)) / 2.0f;
    f[54] = opp_cur_g ? 1.0f : 0.0f;
    f[55] = static_cast<float>(opp_fut_g) / 3.0f;
    f[56] = opp_cur_swing / 7.0f;
    f[58] = eval_opp_board_bonus_synergy(sp) / 4.0f;
    f[59] = (sp.power_color == kColorPink && sp.power_kind != kPowerNone) ? 1.0f : 0.0f;
    f[60] = opp_unlocks_tier ? 1.0f : 0.0f;
    f[61] = is_certain ? 1.0f : 0.0f;
    f[62] = (!is_certain && !is_inflight) ? 1.0f : 0.0f;
    f[63] = survival_prob;
    f[64] = static_cast<float>(tucks_since_take) / 4.0f;
    f[65] = (sp.power_kind == kPowerDrawBonusKeep) ? (white_draw2_keep1_bonus_ev[at(opp)] / 8.0f) : 0.0f;
    f[66] = can_reach_food_with_feeder_supply(d, opp, d.food[at(opp)], sp, feeder_face_cnt) ? 1.0f : 0.0f;
    f[67] = 0.0f;
    f[68] = 0.0f;
    f[69] = is_premier_engine_bird(sp, pred_ctx) ? 1.0f : 0.0f;

    if (d.phase != kPhaseSetup) {
      const BirdAllocResult o_res =
          is_inflight
              ? inflight_res_opp
              : ((opp_hand_idx[at(b)] >= 0) ? opp_hand_res[at(opp_hand_idx[at(b)])] : BirdAllocResult{});
      // Layer 1 independent per-card facts (f[0..39, 44..55, 59, 61..64, 66, 69, 74..85]) stay intact!
      // Layer 2 explicit budget plan flags
      f[67] = o_res.allocated_horizon ? 1.0f : 0.0f;
      f[68] = o_res.allocated_now ? 1.0f : 0.0f;
      // Layer 3 strictly gated deduplicated preview yields
      if (o_res.allocated_horizon) {
        f[56] = o_res.dedup_cur_swing / 7.0f;
        f[60] = o_res.dedup_unlocks_tier ? 1.0f : 0.0f;
        f[65] = (sp.power_kind == kPowerDrawBonusKeep) ? (white_draw2_keep1_bonus_ev[at(opp)] / 8.0f) : 0.0f;
      } else {
        f[56] = 0.0f;
        f[58] = 0.0f;
        f[60] = 0.0f;
        f[65] = 0.0f;
      }
    }

    t[kRelKeyCol] = rel_nest(sp.nest);
    for (int h = 0; h < kNumHabitats; ++h) {
      if (sp.CanLiveIn(static_cast<Habitat>(h))) {
        add_unique_link(t + kRelLinkCol, rel_hab(/*is_me=*/false, h));
        break;
      }
    }
    for (int fd = 0; fd < kNumFoods; ++fd) {
      if (sp.food_cost[at(fd)] > 0) {
        add_unique_link(t + kRelLinkCol, rel_food(fd));
        break;
      }
    }
    if (opp_fgr >= 0) add_unique_link(t + kRelLinkCol, rel_goal(opp_fgr));
  };
  for (const auto& oe : opp_pub_hand) {
    emit_opp_known_hand_bird(oe.bird, false, oe.is_certain, oe.survival_prob, oe.tucks_since_take);
  }
  if (d.turn_owner == opp &&
      (d.phase == kPhasePlayChooseHabitat || d.phase == kPhasePlayPayFood || d.phase == kPhasePlayPayEggs) &&
      d.pending_bird >= 0 && d.pending_bird < kNumBirds) {
    emit_opp_known_hand_bird(d.pending_bird, true, true, 1.0f, 0);
  }

  // Clamp continuous domain features [4..104] strictly to [-2.5f, +3.0f] for FP16 stability.
  const std::size_t n_toks = out->size() / static_cast<std::size_t>(kTokenDim);
  for (std::size_t ti = 0; ti < n_toks; ++ti) {
    float* tf = out->data() + ti * static_cast<std::size_t>(kTokenDim) + kHeaderDim;
    for (int ci = 0; ci < kFeatureDim; ++ci) {
      tf[ci] = std::clamp(tf[ci], -2.5f, 3.0f);
    }
  }
}

}  // namespace board_ai::wingspan
