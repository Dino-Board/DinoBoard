#include "wingspan_heuristic.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

#include "../wingspan_data.h"
#include "../wingspan_rules.h"
#include "../wingspan_state.h"

namespace board_ai::wingspan {

namespace {

inline std::size_t at(int i) { return static_cast<std::size_t>(i); }

int popcount5(int mask) {
  int c = 0;
  for (int i = 0; i < 5; ++i) c += (mask >> i) & 1;
  return c;
}

struct FoodEval {
  bool affordable = false;
  int overpay = 0;
  int missing_tokens = 0;
  std::uint8_t missing_mask = 0;
};

FoodEval eval_food_with_supply(const std::array<int, kNumFoods>& sup, int bird_id) {
  FoodEval res;
  const auto& sp = kBirdSpecs[at(bird_id)];
  int tot_sup = 0;
  for (int f = 0; f < kNumFoods; ++f) tot_sup += std::max(0, sup[at(f)]);

  if (sp.is_or_cost) {
    int listed_sum = 0;
    std::uint8_t mask = 0;
    bool has_any = false;
    for (int f = 0; f < kNumFoods; ++f) {
      if (sp.food_cost[at(f)] > 0) {
        listed_sum += sp.food_cost[at(f)];
        mask |= static_cast<std::uint8_t>(1u << f);
        if (sup[at(f)] > 0) has_any = true;
      }
    }
    if (listed_sum == 0 || has_any) {
      res.affordable = true;
      return res;
    }
    if (tot_sup >= 2) {
      res.affordable = true;
      res.overpay = 1;
      return res;
    }
    res.affordable = false;
    res.missing_tokens = 1;
    res.missing_mask = mask;
    return res;
  }

  int def = 0;
  int rem = 0;
  std::uint8_t miss_mask = 0;
  for (int f = 0; f < kNumFoods; ++f) {
    const int need = sp.food_cost[at(f)];
    const int have = std::max(0, sup[at(f)]);
    const int used = std::min(have, need);
    def += (need - used);
    rem += (have - used);
    if (have < need) miss_mask |= static_cast<std::uint8_t>(1u << f);
  }
  const int wild = sp.wild_food_cost;
  if (rem >= wild + 2 * def) {
    res.affordable = true;
    res.overpay = def;
    return res;
  }
  res.affordable = false;
  const int wild_short = std::max(0, wild - rem);
  const int rem_for_sub = std::max(0, rem - wild);
  const int uncov_def = std::max(0, def - (rem_for_sub / 2));
  res.missing_tokens = uncov_def + wild_short;
  res.missing_mask = (miss_mask != 0) ? miss_mask : static_cast<std::uint8_t>(0x1Fu);
  return res;
}

FoodEval eval_player_food(const WingspanData& d, int me, int bird_id) {
  std::array<int, kNumFoods> sup{};
  for (int f = 0; f < kNumFoods; ++f) sup[at(f)] = std::max<int>(0, d.food[at(me)][at(f)]);
  return eval_food_with_supply(sup, bird_id);
}

bool feeder_has_any_mask(const WingspanState& st, std::uint8_t mask) {
  for (int f = 0; f < kNumFoods; ++f) {
    if ((mask & (1u << f)) == 0) continue;
    if (st.has_feeder_die(static_cast<DieFace>(f))) return true;
    if ((f == kFoodInvertebrate || f == kFoodSeed) && st.has_feeder_die(kDieInvOrSeed)) return true;
  }
  return false;
}

double power_single_trigger_ev(PowerKind pk, int amt, int round_idx) {
  const double early = (3 - round_idx) * 0.18;
  switch (pk) {
    case kPowerGainFoodSupply: return 1.15 * std::max(1, amt) + early;
    case kPowerGainDieAny: return 1.05 * std::max(1, amt) + early;
    case kPowerGainFoodFeeder:
    case kPowerGainFoodFeederChoice: return 0.85 * std::max(1, amt) + early * 0.8;
    case kPowerGainFoodFeederMayCache: return 1.05;
    case kPowerCacheFoodSupply: return 1.05 * std::max(1, amt);
    case kPowerRollNotInFeederCache: return 0.55;
    case kPowerPredatorHunt: return 0.65;
    case kPowerLayEggOnThis:
    case kPowerLayEggAny: return 1.05 * std::max(1, amt);
    case kPowerAllPlayersLayEggOnNest: return 0.35;
    case kPowerDrawCards: return (0.75 + early) * std::max(1, amt);
    case kPowerDrawCardsThenDiscardEot: return 0.45 + early * 0.5;
    case kPowerAllPlayersDraw:
    case kPowerAllPlayersGainFood: return 0.25 + early * 0.3;
    case kPowerEachPlayerGainsDieChooseOrder: return 0.45 + early * 0.4;
    case kPowerFewestForestGainsDie:
    case kPowerFewestWetlandDrawsCard: return 0.55 + early * 0.3;
    case kPowerDiscardEggForWild: return (round_idx <= 1) ? (0.85 * std::max(1, amt)) : 0.15;
    case kPowerDiscardEggForCards: return (round_idx <= 1) ? (0.75 * std::max(1, amt)) : 0.10;
    case kPowerTradeWildFood: return 0.35;
    case kPowerTuckFromDeckPaid: return 1.15;
    case kPowerTuckFromHandThenDraw: return 1.55 + early * 0.5;
    case kPowerTuckFromHandThenLayOnThis:
    case kPowerTuckFromHandThenLayAny: return 1.85;
    case kPowerTuckFromHandThenGainFoodSupply:
    case kPowerTuckFromHandThenGainFoodChoice: return 1.75 + early * 0.4;
    case kPowerMoveBirdIfRightmost: return 0.45;
    case kPowerRepeatBrownPower: return 1.35;
    case kPowerRepeatPredatorPower: return 0.70;
    case kPowerPinkLayEggOnNest: return 1.05;
    case kPowerPinkPredatorFeeder: return 0.85;
    case kPowerPinkPlayBirdGainFood: return 0.95 + early;
    case kPowerPinkPlayBirdTuck: return 1.05;
    case kPowerPinkGainFoodCache: return 1.00;
    default: return 0.0;
  }
}

double white_on_play_ev(const WingspanState& st, int me, int bird_id, int round_idx) {
  const auto& d = st.data;
  const auto& sp = kBirdSpecs[at(bird_id)];
  switch (sp.power_kind) {
    case kPowerDrawBonusKeep:
      if ((d.bonus_deck_size + d.bonus_discard_size) <= 0) return 0.0;
      return (d.include_lang_bonuses != 0 ? 3.6 : 3.55) + 0.35 * (3 - round_idx);
    case kPowerDrawFromTrayAll: {
      int cnt = 0;
      for (int i = 0; i < kTraySize; ++i) {
        if (d.tray_birds[at(i)] >= 0) ++cnt;
      }
      return cnt * (0.95 + 0.25 * (3 - round_idx));
    }
    case kPowerDrawNPlusOneDraft:
      return 1.5 + 0.3 * (3 - round_idx);
    case kPowerGainAllFoodFeeder: {
      int cnt = 0;
      for (int i = 0; i < d.feeder_count; ++i) {
        const int face = d.feeder_dice[at(i)];
        if (face == sp.power_food_a ||
            (face == kDieInvOrSeed && (sp.power_food_a == kFoodInvertebrate || sp.power_food_a == kFoodSeed))) {
          ++cnt;
        }
      }
      return cnt * (1.05 + 0.15 * (3 - round_idx));
    }
    case kPowerLayEggAllNest: {
      int cnt = 0;
      for (int h = 0; h < kNumHabitats; ++h) {
        for (int c = 0; c < d.hab_count[at(me)][at(h)]; ++c) {
          const int sb = d.slot_bird[at(me)][at(h)][at(c)];
          if (sb >= 0 && NestMatches(kBirdSpecs[at(sb)].nest, sp.power_nest) &&
              d.slot_eggs[at(me)][at(h)][at(c)] < kBirdSpecs[at(sb)].egg_limit) {
            ++cnt;
          }
        }
      }
      return static_cast<double>(cnt);
    }
    case kPowerPlayAdditionalBird:
    case kPowerPlayAdditionalBirdHere:
      return (d.hand_count[at(me)] >= 2 && st.total_food_supply(me) >= 2) ? 2.4 : 0.6;
    default:
      return 0.0;
  }
}

double bonus_bird_delta_ev(const WingspanState& st, int me, int bird_id, int target_hab) {
  const auto& d = st.data;
  const auto& sp = kBirdSpecs[at(bird_id)];
  double delta = 0.0;
  for (int bn = 0; bn < kNumBonuses; ++bn) {
    if (d.bonus_has_card[at(me)][at(bn)] != 1) continue;
    const auto& bs = kBonusSpecs[at(bn)];
    if (bs.kind == kBonusBirdMask) {
      if (!bs.MatchesBird(bird_id)) continue;
      if (bs.per_bird_vp > 0) {
        delta += static_cast<double>(bs.per_bird_vp);
      } else {
        int q_board = 0;
        for (int h = 0; h < kNumHabitats; ++h) {
          for (int c = 0; c < d.hab_count[at(me)][at(h)]; ++c) {
            const int sb = d.slot_bird[at(me)][at(h)][at(c)];
            if (sb >= 0 && bs.MatchesBird(sb)) ++q_board;
          }
        }
        int q_hand = 0;
        for (int hb = 0; hb < kNumBirds; ++hb) {
          if (hb != bird_id && d.hand_has_bird[at(me)][at(hb)] == 1 && bs.MatchesBird(hb)) ++q_hand;
        }
        const int jump = bs.ScoreCount(q_board + 1) - bs.ScoreCount(q_board);
        delta += static_cast<double>(jump);
        if (jump == 0) {
          if (q_board < bs.tier1_min && (q_board + 1 + q_hand >= bs.tier1_min - 1 || d.round <= 1)) {
            delta += 0.72 * static_cast<double>(bs.tier1_vp) / std::max<int>(1, bs.tier1_min);
          } else if (bs.tier2_min > 0 && q_board >= bs.tier1_min && q_board < bs.tier2_min) {
            delta += 0.65 * static_cast<double>(bs.tier2_vp - bs.tier1_vp) /
                     std::max<int>(1, bs.tier2_min - bs.tier1_min);
          }
        }
      }
    } else if (bs.kind == kBonusBirdsWith4PlusEggs && sp.egg_limit >= 4) {
      delta += (d.round <= 2) ? 1.55 : 0.45;
    } else if (bs.kind == kBonusBirdsWith1PlusEggs && sp.egg_limit >= 1) {
      delta += (d.round <= 2) ? 1.05 : 0.45;
    } else if (bs.kind == kBonusMinHabitatBirds && target_hab >= 0) {
      const int c0 = d.hab_count[at(me)][0] + (target_hab == 0 ? 1 : 0);
      const int c1 = d.hab_count[at(me)][1] + (target_hab == 1 ? 1 : 0);
      const int c2 = d.hab_count[at(me)][2] + (target_hab == 2 ? 1 : 0);
      const int old_min = std::min({d.hab_count[at(me)][0], d.hab_count[at(me)][1], d.hab_count[at(me)][2]});
      const int new_min = std::min({c0, c1, c2});
      if (new_min > old_min) {
        delta += 2.0;
      } else if (d.hab_count[at(me)][at(target_hab)] == old_min) {
        delta += 1.05;
      }
    }
  }
  return delta;
}

double green_goal_swing(const WingspanState& st, int me, int gr, int delta_prog) {
  if (delta_prog <= 0 || gr < st.data.round || gr >= kNumRounds) return 0.0;
  const int gid = st.data.round_goals[at(gr)];
  if (gid < 0 || gid >= kNumGoals) return 0.0;
  const int my_p = st.eval_goal_progress(me, gid);
  const int opp_p = st.eval_goal_progress(1 - me, gid);
  const double w = (gr == st.data.round) ? 1.0 : ((gr == st.data.round + 1) ? 0.65 : 0.42);
  if (st.data.goal_board_type == kGoalBoardBlue) {
    const auto cur = ScoreBlueGoal2P(gid, my_p, opp_p);
    const auto nxt = ScoreBlueGoal2P(gid, my_p + delta_prog, opp_p);
    return w * static_cast<double>(nxt.first - cur.first);
  }
  const auto cur = ScoreGreenGoal2P(gr, me == 0 ? my_p : opp_p, me == 0 ? opp_p : my_p);
  const int n_my = my_p + delta_prog;
  const auto nxt = ScoreGreenGoal2P(gr, me == 0 ? n_my : opp_p, me == 0 ? opp_p : n_my);
  const int cur_diff = (me == 0) ? (cur.first - cur.second) : (cur.second - cur.first);
  const int nxt_diff = (me == 0) ? (nxt.first - nxt.second) : (nxt.second - nxt.first);
  double swing = w * static_cast<double>(nxt_diff - cur_diff);
  if (nxt_diff == cur_diff && my_p <= opp_p + 1) swing += 0.35 * w * delta_prog;
  return swing;
}

double bird_habitat_play_ev(const WingspanState& st, int me, int bird_id, int hab, int overpay) {
  const auto& d = st.data;
  const int r = std::clamp<int>(d.round, 0, kNumRounds - 1);
  const int col = d.hab_count[at(me)][at(hab)];
  if (col >= kMaxHabitatSlots) return -100.0;
  const int egg_cost = kPlayBirdEggCost[at(col)];
  const auto& sp = kBirdSpecs[at(bird_id)];

  static constexpr double kExpHabActs[4][3] = {
      {5.2, 4.4, 4.6},
      {3.2, 3.8, 2.8},
      {1.5, 3.2, 1.3},
      {0.4, 2.1, 0.3},
  };
  static constexpr double kRoundMarginW[4] = {0.82, 0.58, 0.34, 0.16};

  double engine_ev = 0.0;
  if (sp.power_color == kColorBrown) {
    engine_ev = kExpHabActs[r][hab] * power_single_trigger_ev(sp.power_kind, sp.power_amount, r);
  } else if (sp.power_color == kColorPink) {
    engine_ev = (3.6 - 0.85 * r) * power_single_trigger_ev(sp.power_kind, sp.power_amount, r);
  } else if (sp.power_color == kColorWhite) {
    engine_ev = white_on_play_ev(st, me, bird_id, r);
  }

  const double gm_extra = std::max(0.0, static_cast<double>(kBirdGmPriorVp[at(bird_id)][at(r)]) - sp.vp);
  double ev = static_cast<double>(sp.vp) + 0.72 * engine_ev + 0.32 * gm_extra +
              kRoundMarginW[r] * static_cast<double>(kBirdGmMargin[at(bird_id)][at(r)]);

  if (col == 1 || col == 3) {
    ev += 0.65 * kExpHabActs[r][hab];
  }
  ev += bonus_bird_delta_ev(st, me, bird_id, hab);

  for (int gr = r; gr < kNumRounds; ++gr) {
    const int gid = d.round_goals[at(gr)];
    if (gid < 0 || gid >= kNumGoals) continue;
    const auto& gs = kGoalSpecs[at(gid)];
    if (gs.kind == kGoalTotalBirds ||
        (gs.kind == kGoalBirdsInHabitat && gs.target_habitat == static_cast<Habitat>(hab))) {
      ev += green_goal_swing(st, me, gr, 1);
    } else if (sp.egg_limit > 0) {
      if ((gs.kind == kGoalEggsInNest || gs.kind == kGoalNestBirdsWithEggs) &&
          NestMatches(sp.nest, gs.target_nest)) {
        ev += 0.55 * (4 - gr) * 0.35;
      } else if (gs.kind == kGoalEggsInHabitat && gs.target_habitat == static_cast<Habitat>(hab)) {
        ev += 0.50 * (4 - gr) * 0.30;
      }
    }
  }

  ev -= 1.04 * static_cast<double>(egg_cost) + 0.85 * static_cast<double>(overpay);
  return ev;
}

double best_play_ev_for_bird(const WingspanState& st, int me, int bird_id, int overpay,
                             Habitat forced_hab = kHabNone, bool check_can_play = true) {
  const auto& sp = kBirdSpecs[at(bird_id)];
  double best = -1e9;
  for (int h = 0; h < kNumHabitats; ++h) {
    const auto hab = static_cast<Habitat>(h);
    if (forced_hab != kHabNone && hab != forced_hab) continue;
    if (!sp.CanLiveIn(hab)) continue;
    if (check_can_play && !can_play_bird_in_hab(st, me, bird_id, hab)) continue;
    if (!check_can_play && st.data.hab_count[at(me)][at(h)] >= kMaxHabitatSlots) continue;
    best = std::max(best, bird_habitat_play_ev(st, me, bird_id, h, overpay));
  }
  return best;
}

double hand_card_keep_value(const WingspanState& st, int me, int bird_id) {
  const auto& d = st.data;
  const auto fe = eval_player_food(d, me, bird_id);
  const double raw = best_play_ev_for_bird(st, me, bird_id, fe.affordable ? fe.overpay : 0, kHabNone, false);
  if (raw < -50.0) return 0.1;
  const double food_pen = fe.affordable ? 0.0 : (1.25 * fe.missing_tokens);
  const double late_pen = (d.round == 3 && !fe.affordable) ? 2.5 : 0.0;
  return std::max(0.15, raw - food_pen - late_pen);
}

double habitat_row_brown_ev(const WingspanState& st, int me, int hab) {
  const auto& d = st.data;
  const int r = std::clamp<int>(d.round, 0, kNumRounds - 1);
  double sum = 0.0;
  for (int c = d.hab_count[at(me)][at(hab)] - 1; c >= 0; --c) {
    const int sb = d.slot_bird[at(me)][at(hab)][at(c)];
    if (sb >= 0 && kBirdSpecs[at(sb)].power_color == kColorBrown) {
      sum += power_single_trigger_ev(kBirdSpecs[at(sb)].power_kind, kBirdSpecs[at(sb)].power_amount, r);
    }
  }
  return sum;
}

double score_egg_lay_slot(const WingspanState& st, int me, int slot) {
  const auto& d = st.data;
  const int h = slot / kMaxHabitatSlots;
  const int c = slot % kMaxHabitatSlots;
  if (h < 0 || h >= kNumHabitats || c < 0 || c >= d.hab_count[at(me)][at(h)]) return -50.0;
  const int sb = d.slot_bird[at(me)][at(h)][at(c)];
  if (sb < 0) return -50.0;
  const auto& sp = kBirdSpecs[at(sb)];
  const int eggs = d.slot_eggs[at(me)][at(h)][at(c)];
  double val = 1.0 + 0.03 * std::max(0, sp.egg_limit - eggs);

  for (int gr = std::max<int>(0, d.round); gr < kNumRounds; ++gr) {
    const int gid = d.round_goals[at(gr)];
    if (gid < 0 || gid >= kNumGoals) continue;
    const auto& gs = kGoalSpecs[at(gid)];
    if (gs.kind == kGoalEggsInNest && NestMatches(sp.nest, gs.target_nest)) {
      val += green_goal_swing(st, me, gr, 1) + 0.45;
    } else if (gs.kind == kGoalNestBirdsWithEggs && NestMatches(sp.nest, gs.target_nest) && eggs == 0) {
      val += green_goal_swing(st, me, gr, 1) + 1.45;
    } else if (gs.kind == kGoalEggsInHabitat && gs.target_habitat == static_cast<Habitat>(h)) {
      val += green_goal_swing(st, me, gr, 1) + 0.45;
    } else if (gs.kind == kGoalSetsOfEggs3Habitats) {
      std::array<int, 3> he{};
      for (int hh = 0; hh < 3; ++hh) {
        for (int cc = 0; cc < d.hab_count[at(me)][at(hh)]; ++cc) he[at(hh)] += d.slot_eggs[at(me)][at(hh)][at(cc)];
      }
      const int old_min = std::min({he[0], he[1], he[2]});
      he[at(h)] += 1;
      const int new_min = std::min({he[0], he[1], he[2]});
      if (new_min > old_min) val += green_goal_swing(st, me, gr, 1) + 1.4;
      else if (he[at(h)] - 1 == old_min) val += 0.85;
    }
  }
  for (int bn = 0; bn < kNumBonuses; ++bn) {
    if (d.bonus_has_card[at(me)][at(bn)] != 1) continue;
    const auto& bs = kBonusSpecs[at(bn)];
    if (bs.kind == kBonusBirdsWith1PlusEggs && eggs == 0) val += 1.65;
    if (bs.kind == kBonusBirdsWith4PlusEggs && sp.egg_limit >= 4 && eggs < 4) val += (eggs == 3) ? 2.4 : 1.15;
  }
  return val;
}

double score_setup_combo(const WingspanState& st, int me, int bmask, int fmask, int bonus_id) {
  const auto& d = st.data;
  std::array<int, kNumFoods> sup{};
  for (int f = 0; f < kNumFoods; ++f) sup[at(f)] = (fmask >> f) & 1;

  double val = (bonus_id >= 0 && bonus_id < kNumBonuses)
                   ? static_cast<double>(kBonusGmExpectedVp[at(bonus_id)])
                   : 0.0;
  int playable_r1 = 0;
  int near_r1 = 0;
  double best_playable_ev = -10.0;

  for (int i = 0; i < kStartDealBirds; ++i) {
    if (((bmask >> i) & 1) == 0) continue;
    const int bid = d.setup_dealt_birds[at(me)][at(i)];
    if (bid < 0 || bid >= kNumBirds) continue;
    const auto& sp = kBirdSpecs[at(bid)];
    const auto fe = eval_food_with_supply(sup, bid);

    double bval = 0.55 * static_cast<double>(kBirdGmPriorVp[at(bid)][0]) +
                  0.85 * static_cast<double>(kBirdGmMargin[at(bid)][0]);
    if (sp.power_color == kColorBrown) {
      bval += 3.8 * power_single_trigger_ev(sp.power_kind, sp.power_amount, 0);
    } else if (sp.power_color == kColorPink) {
      bval += 2.8 * power_single_trigger_ev(sp.power_kind, sp.power_amount, 0);
    } else if (sp.power_color == kColorWhite) {
      bval += 0.85 * white_on_play_ev(st, me, bid, 0);
    }
    if (bonus_id >= 0 && bonus_id < kNumBonuses && kBonusSpecs[at(bonus_id)].MatchesBird(bid)) {
      bval += 2.4;
    }
    for (int gr = 0; gr < 2; ++gr) {
      const int gid = d.round_goals[at(gr)];
      if (gid >= 0 && gid < kNumGoals) {
        const auto& gs = kGoalSpecs[at(gid)];
        if (gs.kind == kGoalBirdsInHabitat && sp.CanLiveIn(gs.target_habitat)) bval += 1.1;
        if ((gs.kind == kGoalEggsInNest || gs.kind == kGoalNestBirdsWithEggs) &&
            sp.egg_limit > 0 && NestMatches(sp.nest, gs.target_nest)) {
          bval += 1.0;
        }
      }
    }
    if (fe.affordable) {
      ++playable_r1;
      bval += 3.2 - 0.8 * fe.overpay;
      best_playable_ev = std::max(best_playable_ev, bval);
    } else if (fe.missing_tokens == 1) {
      ++near_r1;
      bval += (feeder_has_any_mask(st, fe.missing_mask) ? 1.4 : 0.4);
    } else {
      bval -= 1.6 * (fe.missing_tokens - 1);
    }
    val += bval;
  }

  const int kept_k = popcount5(bmask);
  if (playable_r1 >= 1) {
    val += 4.5 + 0.25 * std::max(0.0, best_playable_ev);
  } else if (near_r1 >= 1 && kept_k <= 3) {
    val += 1.2;
  } else if (kept_k > 0) {
    val -= 4.5;
  }
  if (kept_k == 0) val -= 6.0;
  if (kept_k == 5 && playable_r1 == 0) val -= 6.0;
  return val;
}

double score_setup_action(const WingspanState& st, int me, ActionId action) {
  const auto& d = st.data;
  const auto& pc = d.pending_commits[at(me)];
  if (pc[0] == 0) {
    const int bmask = action - kActSetupMaskBase;
    const int need_food = kStartKeepResourcesTotal - popcount5(bmask);
    double best = -1e9;
    for (int fmask = 0; fmask < 32; ++fmask) {
      if (popcount5(fmask) != need_food) continue;
      for (int bi = 0; bi < kStartDealBonuses; ++bi) {
        const int bn = d.setup_dealt_bonuses[at(me)][at(bi)];
        if (bn < 0) continue;
        best = std::max(best, score_setup_combo(st, me, bmask, fmask, bn));
      }
    }
    return best;
  }
  if (pc[1] == 0) {
    const int bmask = pc[0] - 1;
    const int fmask = action - kActSetupMaskBase;
    double best = -1e9;
    for (int bi = 0; bi < kStartDealBonuses; ++bi) {
      const int bn = d.setup_dealt_bonuses[at(me)][at(bi)];
      if (bn < 0) continue;
      best = std::max(best, score_setup_combo(st, me, bmask, fmask, bn));
    }
    for (int f = 0; f < kNumFoods; ++f) {
      if ((fmask >> f) & 1) best += 0.04 * f;
    }
    return best;
  }
  const int bmask = pc[0] - 1;
  const int fmask = pc[1] - 1;
  const int bn = action - kActBonusBase;
  return score_setup_combo(st, me, bmask, fmask, bn);
}

std::array<double, kNumFoods> compute_hand_food_demand(const WingspanState& st, int me, int exclude_bird = -1) {
  const auto& d = st.data;
  std::array<double, kNumFoods> dem{};
  for (int b = 0; b < kNumBirds; ++b) {
    if (b == exclude_bird || d.hand_has_bird[at(me)][at(b)] != 1) continue;
    const auto fe = eval_player_food(d, me, b);
    if (fe.missing_tokens > 2) continue;
    const double w = std::max(0.3, hand_card_keep_value(st, me, b)) * (fe.affordable ? 0.35 : 0.65);
    const auto& sp = kBirdSpecs[at(b)];
    for (int f = 0; f < kNumFoods; ++f) {
      if (sp.food_cost[at(f)] > 0) {
        dem[at(f)] += w * (sp.is_or_cost ? 0.55 : static_cast<double>(sp.food_cost[at(f)]));
      }
    }
  }
  return dem;
}

double score_main_turn_action(const WingspanState& st, int me, ActionId action) {
  const auto& d = st.data;
  const int r = std::clamp<int>(d.round, 0, kNumRounds - 1);
  const int cubes = std::max<int>(1, d.cubes_left[at(me)]);
  const int tot_food = st.total_food_supply(me);
  const int h_cnt = d.hand_count[at(me)];

  if (action >= kActBirdBase && action < kActBirdBase + kNumBirds) {
    const int b = action - kActBirdBase;
    const auto fe = eval_player_food(d, me, b);
    double ev = best_play_ev_for_bird(st, me, b, fe.overpay, kHabNone, true);
    ev += (r <= 1 ? 1.85 : (r == 2 ? 1.15 : 0.45));
    return ev;
  }

  const bool is_trade = (action >= kActHabTradeBase && action < kActHabTradeBase + kNumHabitats);
  const int hab = is_trade ? (action - kActHabTradeBase) : (action - kActHabBase);
  const int col = std::clamp<int>(d.hab_count[at(me)][at(hab)], 0, kMaxHabitatSlots);
  const double brown_ev = habitat_row_brown_ev(st, me, hab);

  double min_hand_keep = 99.0;
  double best_playable_ev = -99.0;
  double best_unlock_ev = 0.0;
  bool egg_blocked_good_bird = false;
  std::uint8_t top_miss_mask = 0;
  int top_miss_cnt = 99;

  for (int b = 0; b < kNumBirds; ++b) {
    if (d.hand_has_bird[at(me)][at(b)] != 1) continue;
    min_hand_keep = std::min(min_hand_keep, hand_card_keep_value(st, me, b));
    const auto fe = eval_player_food(d, me, b);
    const double raw_ev = best_play_ev_for_bird(st, me, b, fe.affordable ? fe.overpay : 0, kHabNone, false);
    if (fe.affordable && can_play_bird_anywhere(st, me, b)) {
      best_playable_ev = std::max(best_playable_ev, best_play_ev_for_bird(st, me, b, fe.overpay, kHabNone, true));
    } else if (fe.affordable && raw_ev >= 3.0) {
      egg_blocked_good_bird = true;
    } else if (!fe.affordable && fe.missing_tokens <= 2 && raw_ev >= 3.0) {
      if (raw_ev > best_unlock_ev) {
        best_unlock_ev = raw_ev;
        top_miss_mask = fe.missing_mask;
        top_miss_cnt = fe.missing_tokens;
      }
    }
  }
  if (min_hand_keep > 90.0) min_hand_keep = 2.0;
  if (h_cnt >= 4 || h_cnt > cubes) min_hand_keep = std::min(min_hand_keep, 0.25);

  if (hab == kHabForest) {
    if (r == 3 && cubes <= 1) return 0.05 * kForestFoodGain[at(col)] + brown_ev - (is_trade ? 1.0 : 0.0);
    const int dice = kForestFoodGain[at(col)] + (is_trade ? 1 : 0);
    const double stock_decay = (tot_food >= 5) ? 0.18 : ((tot_food >= 3) ? 0.45 : 0.85);
    double ev = dice * stock_decay * (0.55 + 0.22 * (3 - r)) + brown_ev;
    if (best_unlock_ev > 0.0 && (r < 3 || cubes >= 2)) {
      const bool in_feeder = feeder_has_any_mask(st, top_miss_mask) || st.can_reroll_feeder() || d.feeder_count <= 1;
      const double already_have_Factor = (best_playable_ev >= 3.5) ? 0.28 : 1.0;
      const double mult = (dice >= top_miss_cnt) ? (in_feeder ? 0.58 : 0.34) : (in_feeder ? 0.30 : 0.18);
      ev += already_have_Factor * mult * best_unlock_ev;
    }
    if (is_trade) {
      ev -= min_hand_keep;
      if (best_unlock_ev <= 0.0 || top_miss_cnt <= kForestFoodGain[at(col)]) ev -= 0.75;
    }
    return ev;
  }

  if (hab == kHabGrassland) {
    const int raw_lay = kGrasslandEggLay[at(col)] + (is_trade ? 1 : 0);
    int room = 0;
    double best_slot_bonus = 0.0;
    for (int h = 0; h < kNumHabitats; ++h) {
      for (int c = 0; c < d.hab_count[at(me)][at(h)]; ++c) {
        const int sb = d.slot_bird[at(me)][at(h)][at(c)];
        if (sb >= 0) {
          const int cap = std::max(0, kBirdSpecs[at(sb)].egg_limit - d.slot_eggs[at(me)][at(h)][at(c)]);
          room += cap;
          if (cap > 0) best_slot_bonus = std::max(best_slot_bonus, score_egg_lay_slot(st, me, h * 5 + c) - 1.0);
        }
      }
    }
    const int eff_eggs = std::min(raw_lay, room);
    double ev = 1.05 * static_cast<double>(eff_eggs) + brown_ev + (eff_eggs > 0 ? best_slot_bonus : -3.0);
    if (egg_blocked_good_bird && eff_eggs > 0) ev += 3.4;
    if (r == 3 && eff_eggs >= 3) ev += 0.45;
    if (is_trade) {
      if (room < raw_lay) {
        ev -= 2.5;
      } else if (tot_food >= 3 || (r == 3 && cubes <= tot_food)) {
        ev -= 0.25;
      } else {
        ev -= (best_unlock_ev > 0.0 || best_playable_ev > 3.0) ? 1.35 : 0.55;
      }
    }
    return ev;
  }

  // Wetland: draw cards + 2P tray evaluation & denial
  const int draws = kWetlandCardDraw[at(col)] + (is_trade ? 1 : 0);
  bool has_visionary = false;
  for (int bn = 0; bn < kNumBonuses; ++bn) {
    if (d.bonus_has_card[at(me)][at(bn)] == 1 && kBonusSpecs[at(bn)].kind == kBonusHandSizeAtEnd) {
      if (h_cnt < kBonusSpecs[at(bn)].tier2_min) has_visionary = true;
    }
  }
  if (r == 3 && cubes <= 1 && !has_visionary) {
    return brown_ev - (is_trade ? 1.5 : 0.2);
  }
  std::array<double, kTraySize> tray_vals = {-1.0, -1.0, -1.0};
  for (int i = 0; i < kTraySize; ++i) {
    const int tb = d.tray_birds[at(i)];
    if (tb >= 0) {
      const double denial = 0.35 * std::max(0.0f, kBirdGmMargin[at(tb)][at(r)]);
      tray_vals[at(i)] = hand_card_keep_value(st, me, tb) + denial;
    }
  }
  std::sort(tray_vals.begin(), tray_vals.end(), std::greater<double>());
  const double deck_ev = 1.45 + 0.55 * (3 - r);
  const double hand_sat = (h_cnt >= 5) ? 0.15 : ((h_cnt >= 3) ? 0.48 : 1.0);
  double draw_gain = 0.0;
  int t_used = 0;
  for (int k = 0; k < draws; ++k) {
    if (t_used < kTraySize && tray_vals[at(t_used)] > deck_ev) {
      draw_gain += 0.44 * hand_sat * tray_vals[at(t_used)];
      ++t_used;
    } else {
      draw_gain += 0.34 * hand_sat * deck_ev;
    }
  }
  double ev = draw_gain + brown_ev;
  if (r <= 1 && best_playable_ev < 2.8 && best_unlock_ev < 4.2 && h_cnt <= 2) {
    ev += (r == 0 ? 3.2 : 2.0);
  }
  if (has_visionary) ev += (r >= 2 ? 2.2 : 0.9);
  if (is_trade) {
    if (r >= 2 && !has_visionary && h_cnt >= 1) {
      ev -= 2.2;
    } else {
      double min_egg_loss = 99.0;
      for (int h = 0; h < kNumHabitats; ++h) {
        for (int c = 0; c < d.hab_count[at(me)][at(h)]; ++c) {
          if (d.slot_eggs[at(me)][at(h)][at(c)] > 0) {
            min_egg_loss = std::min(min_egg_loss, score_egg_lay_slot(st, me, h * 5 + c));
          }
        }
      }
      ev -= (min_egg_loss < 90.0 ? min_egg_loss : 1.5);
    }
  }
  return ev;
}

double score_food_gain_choice(const WingspanState& st, int me, int food_type) {
  const auto& d = st.data;
  const auto dem = compute_hand_food_demand(st, me);
  static constexpr double kScarcity[5] = {0.10, 0.15, 0.25, 0.28, 0.30};
  double sc = 0.85 + 0.32 * dem[at(food_type)] + kScarcity[at(food_type)] -
              0.22 * std::max<int>(0, d.food[at(me)][at(food_type)]);
  for (int b = 0; b < kNumBirds; ++b) {
    if (d.hand_has_bird[at(me)][at(b)] != 1) continue;
    const auto fe = eval_player_food(d, me, b);
    if (!fe.affordable && fe.missing_tokens <= 2 && ((fe.missing_mask & (1u << food_type)) != 0)) {
      sc += 1.65 + (fe.missing_tokens == 1 ? 1.35 : 0.0);
    }
  }
  return sc;
}

double score_subphase_action(const WingspanState& st, int me, ActionId action) {
  const auto& d = st.data;
  const int r = std::clamp<int>(d.round, 0, kNumRounds - 1);

  switch (static_cast<Phase>(d.phase)) {
    case kPhasePlayChooseHabitat:
      if (action >= kActHabBase && action < kActHabBase + kNumHabitats && d.pending_bird >= 0) {
        return bird_habitat_play_ev(st, me, d.pending_bird, action - kActHabBase, 0);
      }
      return 0.0;

    case kPhasePowerMoveHabitat:
      if (action == kActSkipOptional) return 0.4;
      if (action >= kActHabBase && action < kActHabBase + kNumHabitats) {
        const int dst_h = action - kActHabBase;
        const int src_h = (d.active_slot >= 0) ? (d.active_slot / kMaxHabitatSlots) : 0;
        const int bid = (d.active_spec_bird >= 0) ? d.active_spec_bird : 0;
        const int dst_col = d.hab_count[at(me)][at(dst_h)];
        double sc = (dst_col == 1 || dst_col == 3) ? 1.5 : 0.0;
        sc += bonus_bird_delta_ev(st, me, bid, dst_h) - bonus_bird_delta_ev(st, me, bid, src_h);
        for (int gr = r; gr < kNumRounds; ++gr) {
          const int gid = d.round_goals[at(gr)];
          if (gid >= 0 && kGoalSpecs[at(gid)].kind == kGoalBirdsInHabitat) {
            if (kGoalSpecs[at(gid)].target_habitat == static_cast<Habitat>(dst_h)) sc += green_goal_swing(st, me, gr, 1);
            if (kGoalSpecs[at(gid)].target_habitat == static_cast<Habitat>(src_h)) {
              if (d.goal_board_type == kGoalBoardBlue) {
                const int my_p = st.eval_goal_progress(me, gid);
                if (my_p > 0 && my_p <= 5) sc -= (gr == d.round ? 1.0 : 0.65);
              } else {
                sc -= 1.8;
              }
            }
          }
        }
        return sc;
      }
      return 0.0;

    case kPhasePlayPayFood:
    case kPhaseTradePayFood:
    case kPhasePowerPayFood:
      if (action >= kActPayFoodBase && action < kActPayFoodBase + kNumFoods) {
        const int f = action - kActPayFoodBase;
        const auto dem = compute_hand_food_demand(st, me, d.pending_bird);
        double exact_boost = 0.0;
        if (d.phase == kPhasePlayPayFood) {
          if (d.pending_is_or_cost && d.pending_bird >= 0 && kBirdSpecs[at(d.pending_bird)].food_cost[at(f)] > 0) {
            exact_boost = 6.0;
          } else if (!d.pending_is_or_cost && d.pending_food_rem[at(f)] > 0) {
            exact_boost = 6.0;
          }
        }
        return exact_boost + 0.35 * d.food[at(me)][at(f)] - 0.28 * dem[at(f)] - 0.04 * f;
      }
      return 0.0;

    case kPhaseGainFeederDie:
    case kPhasePowerGainFeederDie:
      if (action == kActRerollFeeder) return 1.15;
      if (action == kActSkipOptional) return -1.0;
      if (action >= kActFeederDieBase && action < kActFeederDieBase + kNumFeederDieActions) {
        const int idx = action - kActFeederDieBase;
        const int f = (idx == 5) ? kFoodInvertebrate : ((idx == 6) ? kFoodSeed : idx);
        return (d.pending_cache_dest != 0) ? 2.5 : score_food_gain_choice(st, me, f);
      }
      return 0.0;

    case kPhasePowerChooseSupplyFood:
      if (action >= kActGainFoodBase && action < kActGainFoodBase + kNumFoods) {
        return (d.pending_cache_dest != 0) ? 2.5 : score_food_gain_choice(st, me, action - kActGainFoodBase);
      }
      return 0.0;

    case kPhaseLayEggs:
    case kPhasePowerLayEggs:
      if (action == kActSkipOptional) return -2.0;
      if (action >= kActSlotBase && action < kActSlotBase + kNumBoardSlots) {
        return score_egg_lay_slot(st, me, action - kActSlotBase);
      }
      return 0.0;

    case kPhasePlayPayEggs:
    case kPhaseTradePayEgg:
    case kPhasePowerPayEgg:
      if (action >= kActSlotBase && action < kActSlotBase + kNumBoardSlots) {
        return -score_egg_lay_slot(st, me, action - kActSlotBase);
      }
      return 0.0;

    case kPhaseDrawCards:
    case kPhaseDraftDisplay:
      if (action == kActDrawDeck) return 1.75 + 0.55 * (3 - r);
      if (action >= kActTrayBase && action < kActTrayBase + kTraySize) {
        const int tb = d.tray_birds[at(action - kActTrayBase)];
        return (tb >= 0) ? (hand_card_keep_value(st, me, tb) + 0.35 * std::max(0.0f, kBirdGmMargin[at(tb)][at(r)])) : -5.0;
      }
      if (action >= kActBirdBase && action < kActBirdBase + kNumBirds) {
        const int db = action - kActBirdBase;
        return hand_card_keep_value(st, me, db) + 0.35 * std::max(0.0f, kBirdGmMargin[at(db)][at(r)]);
      }
      return 0.0;

    case kPhaseTradeDiscardCard:
    case kPhaseDiscardHand:
      if (action >= kActBirdBase && action < kActBirdBase + kNumBirds) {
        return -hand_card_keep_value(st, me, action - kActBirdBase);
      }
      return 0.0;

    case kPhasePowerTuckFromHand:
      if (action == kActSkipOptional) return 0.0;
      if (action >= kActBirdBase && action < kActBirdBase + kNumBirds) {
        double gain = 2.15;
        if (d.active_spec_bird >= 0) {
          gain = 1.0 + power_single_trigger_ev(kBirdSpecs[at(d.active_spec_bird)].power_kind, 1, r) * 0.65;
        }
        return gain - hand_card_keep_value(st, me, action - kActBirdBase);
      }
      return 0.0;

    default:
      break;
  }
  return 0.0;
}

double score_remaining_subphases(const WingspanState& st, int me, ActionId action) {
  const auto& d = st.data;
  const int r = std::clamp<int>(d.round, 0, kNumRounds - 1);

  switch (static_cast<Phase>(d.phase)) {
    case kPhasePowerChooseBonus:
      if (action >= kActBonusBase && action < kActBonusBase + kNumBonuses) {
        const int bn = action - kActBonusBase;
        if (!d.is_bonus_enabled(bn)) return -100.0;
        double sc = static_cast<double>(st.eval_single_bonus(me, bn)) +
                    0.35 * (4 - r) * 0.25 * static_cast<double>(kBonusGmExpectedVp[at(bn)]);
        const auto& bs = kBonusSpecs[at(bn)];
        if (bs.kind == kBonusBirdMask) {
          for (int b = 0; b < kNumBirds; ++b) {
            if (d.hand_has_bird[at(me)][at(b)] == 1 && bs.MatchesBird(b)) {
              sc += (bs.per_bird_vp > 0) ? (0.85 * bs.per_bird_vp) : 1.35;
            }
          }
        }
        return sc;
      }
      return 0.0;

    case kPhasePowerChooseRepeatTarget:
      if (action == kActSkipOptional) return -0.5;
      if (action >= kActSlotBase && action < kActSlotBase + kNumBoardSlots) {
        const int slot = action - kActSlotBase;
        const int sb = d.slot_bird[at(me)][at(slot / kMaxHabitatSlots)][at(slot % kMaxHabitatSlots)];
        if (sb >= 0) {
          return power_single_trigger_ev(kBirdSpecs[at(sb)].power_kind, kBirdSpecs[at(sb)].power_amount, r);
        }
      }
      return 0.0;

    case kPhasePowerPlayAdditionalBird:
      if (action == kActSkipOptional) return 0.2;
      if (action >= kActBirdBase && action < kActBirdBase + kNumBirds) {
        const int b = action - kActBirdBase;
        const auto fe = eval_player_food(d, me, b);
        const Habitat fhab = (d.pending_forced_hab >= 0) ? static_cast<Habitat>(d.pending_forced_hab) : kHabNone;
        return best_play_ev_for_bird(st, me, b, fe.overpay, fhab, true);
      }
      return 0.0;

    case kPhasePowerMayCache:
      if (action == kActConfirm) {
        const int f = (d.active_spec_bird >= 0) ? kBirdSpecs[at(d.active_spec_bird)].power_food_a : -1;
        if (r <= 1 && f >= 0 && d.food[at(me)][at(f)] <= 1 && score_food_gain_choice(st, me, f) >= 2.6) {
          return -0.2;
        }
        return 1.05;
      }
      return 0.0;

    case kPhasePowerConfirm:
    case kPhasePinkResolve: {
      if (action >= kActSetupMaskBase && action < kActSetupMaskBase + 2) {
        return (action - kActSetupMaskBase == me) ? 2.0 : 0.0;
      }
      if (action == kActSkipOptional) return 0.0;
      if (action == kActConfirm) {
        if (d.phase == kPhasePinkResolve) return 1.5;
        const int sb = d.active_spec_bird;
        if (sb < 0) return 1.0;
        const auto pk = kBirdSpecs[at(sb)].power_kind;
        if (pk == kPowerDiscardEggForWild) {
          return (r <= 1 || st.total_food_supply(me) == 0) ? 0.65 : -0.45;
        }
        if (pk == kPowerDiscardEggForCards) {
          return (r <= 1 && d.hand_count[at(me)] <= 2) ? 0.65 : -0.55;
        }
        if (pk == kPowerTradeWildFood) {
          return (st.total_food_supply(me) >= 2) ? 0.35 : -0.2;
        }
        if (pk == kPowerTuckFromDeckPaid) {
          return (r >= 2 || st.total_food_supply(me) >= 2) ? 1.25 : 0.25;
        }
        return 1.5;
      }
      return 0.0;
    }

    default:
      return score_subphase_action(st, me, action);
  }
}

}  // namespace

HeuristicResult WingspanRuleHeuristic::pick(IGameState& masked_state,
                                            const IBeliefTracker* tracker,
                                            const IGameRules& rules,
                                            std::uint64_t rng_seed) const {
  (void)tracker;
  const auto& st = checked_cast<WingspanState>(masked_state);
  const int me = st.current_player();
  auto actions = rules.legal_actions(masked_state);
  HeuristicResult out;
  out.actions = std::move(actions);
  out.scores.resize(out.actions.size(), 0.0);
  if (out.actions.size() <= 1) return out;

  std::mt19937_64 rng(rng_seed ^ 0x9E3779B97F4A7C15ULL);
  std::uniform_real_distribution<double> noise(0.0, 1e-4);

  const auto ph = static_cast<Phase>(st.data.phase);
  for (std::size_t i = 0; i < out.actions.size(); ++i) {
    const ActionId a = out.actions[i];
    double s = 0.0;
    if (ph == kPhaseSetup) {
      s = score_setup_action(st, me, a);
    } else if (ph == kPhaseMainTurn) {
      s = score_main_turn_action(st, me, a);
    } else {
      s = score_remaining_subphases(st, me, a);
    }
    out.scores[i] = s + noise(rng);
  }
  return out;
}

}  // namespace board_ai::wingspan
