#include "seasalt_rule_heuristic.h"

#include <algorithm>
#include <cmath>
#include <cstddef>

#include "../seasalt_belief.h"

namespace board_ai::seasalt {

namespace {

inline std::size_t at(int i) { return static_cast<std::size_t>(i); }

SeaSaltData build_known_opp_state(const SeaSaltData& d, int opp, const SeaSaltBeliefTracker* bt,
                                  int* out_unknown_cards) {
  SeaSaltData sim = d;
  const bool opp_vis = (d.hand_counts[at(opp)][0] >= 0);
  int known_sum = 0;
  for (int a = 0; a < kNumArchetypes; ++a) {
    int c = 0;
    if (opp_vis) {
      c = std::max(0, static_cast<int>(d.hand_counts[at(opp)][at(a)]));
    } else if (bt != nullptr) {
      c = std::max(0, static_cast<int>(bt->memory().min_known_hand[at(opp)][at(a)]));
    }
    sim.hand_counts[at(opp)][at(a)] = static_cast<std::int8_t>(c);
    known_sum += c;
  }
  if (out_unknown_cards != nullptr) {
    *out_unknown_cards = opp_vis ? 0 : std::max(0, static_cast<int>(d.hand_size[at(opp)]) - known_sum);
  }
  return sim;
}

double card_strategic_gain(const SeaSaltData& d, int me, int arch, const SeaSaltBeliefTracker* bt) {
  if (arch < 0 || arch >= kNumArchetypes) return -1.0;
  const int opp = 1 - me;
  SeaSaltData sim = d;
  for (int a = 0; a < kNumArchetypes; ++a) {
    sim.hand_counts[at(me)][at(a)] =
        static_cast<std::int8_t>(std::max(0, static_cast<int>(d.hand_counts[at(me)][at(a)])));
  }
  const auto base_bd = compute_score_breakdown(sim, me);
  ++sim.hand_counts[at(me)][at(arch)];
  ++sim.hand_size[at(me)];
  const auto new_bd = compute_score_breakdown(sim, me);

  double val = static_cast<double>(new_bd.total - base_bd.total) +
               0.32 * static_cast<double>(new_bd.color_bonus - base_bd.color_bonus);

  const int kind = kArchetypes[at(arch)].kind;
  if (arch == kMermaidArch) {
    const int held_after = sim.hand_counts[at(me)][kMermaidArch];
    const int target_m = mermaids_to_win(d, me);
    if (held_after >= target_m) val += 35.0;
    else if (held_after == target_m - 1) val += 6.5;
    else val += player_has_event(d, me, kEventTornado) ? 0.5 : 1.4;
    // Mermaid denial against Dance of the Mermaids or known opponent Mermaids.
    const int opp_m = (d.hand_counts[at(opp)][0] >= 0)
                          ? static_cast<int>(d.hand_counts[at(opp)][kMermaidArch])
                          : (bt ? static_cast<int>(bt->memory().min_known_hand[at(opp)][kMermaidArch]) : 0);
    if (opp_m + 1 >= mermaids_to_win(d, opp)) val += 14.0;
    else if (player_has_event(d, opp, kEventDanceMermaids)) val += 2.5;
  } else if (arch == kSeahorseArch) {
    val += 1.2;
  } else if (kind >= kKindLighthouse && kind <= kKindCastCrabs) {
    val += 0.9;
  } else if (kind == kKindBoat || kind == kKindCrab || kind == kKindLobster || kind == kKindFish) {
    // Unpaired action-duo starter potential.
    if (new_bd.pairs == base_bd.pairs) val += 0.55;
  } else if (kind == kKindStarfish) {
    val += 0.65;
  } else if (kind == kKindSailor && new_bd.collection == base_bd.collection) {
    val += 0.75;  // 1st Sailor sets up +5 jump (or +8 with Captain)
  }
  return val;
}

double event_keep_value(const SeaSaltData& d, int me, int ev) {
  switch (ev) {
    case kEventDanceMermaids: return 4.8;
    case kEventSunfish: return 4.2;
    case kEventHermitCrab: return 4.0;
    case kEventDolphins: return 3.7;
    case kEventWaterRodeo: return 3.5;
    case kEventDanceShells: return 3.4;
    case kEventAngelfish: return 3.2;
    case kEventCoralReef: return 2.8;
    case kEventTreasureChest: return (d.scores[at(me)] >= 32) ? -1.5 : -2.6;
    case kEventDiodonFish: return -3.2;
    case kEventKraken: return -3.6;
    case kEventTornado: return -4.0;
    default: return 0.0;
  }
}

}  // namespace

float evaluate_seasalt_public(const SeaSaltData& d, int seat) {
  const int opp = 1 - seat;
  const int diff = d.scores[at(seat)] - d.scores[at(opp)];
  return std::max(-1.0f, std::min(1.0f, static_cast<float>(diff) / 40.0f));
}

HeuristicResult SeaSaltRuleHeuristic::pick(IGameState& masked_state,
                                           const IBeliefTracker* tracker,
                                           const IGameRules& rules,
                                           std::uint64_t /*rng_seed*/) const {
  HeuristicResult res;
  res.actions = rules.legal_actions(masked_state);
  const auto& d = checked_cast<SeaSaltState>(masked_state).data;
  const int me = d.current_player;
  const int opp = 1 - me;
  const auto* bt = dynamic_cast<const SeaSaltBeliefTracker*>(tracker);
  res.scores.assign(res.actions.size(), 0.0);

  SeaSaltData sim_me = d;
  for (int a = 0; a < kNumArchetypes; ++a) {
    sim_me.hand_counts[at(me)][at(a)] =
        static_cast<std::int8_t>(std::max(0, static_cast<int>(d.hand_counts[at(me)][at(a)])));
  }
  const auto my_bd = compute_score_breakdown(sim_me, me);

  int opp_unknown = 0;
  const SeaSaltData sim_opp = build_known_opp_state(d, opp, bt, &opp_unknown);
  const auto opp_min_bd = compute_score_breakdown(sim_opp, opp);
  const double opp_now_est = static_cast<double>(opp_min_bd.total) + 1.15 * opp_unknown;
  const double opp_lc_est = opp_now_est + 1.75;
  const double opp_cb_est =
      std::max<double>(opp_min_bd.color_bonus, std::min(6, 1 + d.hand_size[at(opp)] / 2));

  // Extra Pepper trophy polarity bias: '+' (award_high=true) is a handicap for leader;
  // '-' (award_high=false) is a bonus for trailing player.
  double trophy_leader_bias = 0.0;
  if (d.table_event >= 1 && d.table_event <= kNumEvents) {
    trophy_leader_bias = kEvents[at(d.table_event)].award_high ? -0.9 : -0.6;
  }

  for (std::size_t i = 0; i < res.actions.size(); ++i) {
    const ActionId act = res.actions[i];
    double s = 0.0;

    if (act == kActWinMermaids) {
      s = 1000.0;
    } else if (act == kActDrawDeck) {
      s = player_has_event(d, me, kEventDolphins) ? 2.15 : 1.75;
    } else if (act == kActTakeDiscard0 || act == kActTakeDiscard1) {
      const int pile = act - kActTakeDiscard0;
      s = card_strategic_gain(d, me, d.discard_top[at(pile)], bt);
    } else if (act >= kActKeepDrawnBase && act < kActKeepDrawnBase + kNumArchetypes) {
      const int keep_a = act - kActKeepDrawnBase;
      s = card_strategic_gain(d, me, keep_a, bt);
      // Event #11 Dolphins: in 2-card draw, discarding a collector grants +1 free deck card!
      if (d.pending_effect == kEffDraw && d.pending_drawn_count == 2 &&
          player_has_event(d, me, kEventDolphins) && d.deck_size > 0) {
        int disc_a = -1;
        for (int a = 0; a < kNumArchetypes; ++a) {
          const int cnt = std::max(0, static_cast<int>(d.drawn_counts[at(me)][at(a)]));
          if (cnt == 2 && a == keep_a) { disc_a = a; break; }
          if (cnt == 1 && a != keep_a) { disc_a = a; break; }
        }
        if (disc_a >= 0 && is_collector_for_dolphins(disc_a)) s += 1.95;
      }
    } else if (act == kActDiscardPile0 || act == kActDiscardPile1) {
      const int pile = act - kActDiscardPile0;
      const int other = 1 - pile;
      const int pend_a = d.private_pending_arch[at(me)];
      if (pend_a >= 0 && d.discard_size[at(other)] > 0 && d.discard_top[at(other)] >= 0 &&
          kArchetypes[at(pend_a)].color == kArchetypes[at(d.discard_top[at(other)])].color) {
        // Event #10 Angelfish: setup for self at end of turn vs denial against opponent!
        if (player_has_event(d, me, kEventAngelfish)) {
          const double g0 = card_strategic_gain(d, me, pend_a, bt);
          const double g1 = card_strategic_gain(d, me, d.discard_top[at(other)], bt);
          s += 2.6 + std::max(g0, g1);
        } else if (player_has_event(d, opp, kEventAngelfish)) {
          s -= 2.8;
        }
      }
      // Prefer covering a high-value visible top card that opponent might want.
      if (d.discard_size[at(pile)] > 0 && d.discard_top[at(pile)] >= 0) {
        if (d.discard_top[at(pile)] == kMermaidArch) s += 1.5;
        else if (d.discard_top[at(pile)] == kSeahorseArch) s += 0.8;
      }
    } else if (act >= kActPlayDuoBase && act < kActPlayDuoBase + kNumDuos) {
      const auto& duo = all_duos()[at(act - kActPlayDuoBase)];
      const int k1 = kArchetypes[at(duo.arch1)].kind;
      const int k2 = kArchetypes[at(duo.arch2)].kind;
      if (k1 == kKindBoat && k2 == kKindBoat) {
        s = (d.deck_size > 1) ? 5.2 : 1.5;
      } else if (k1 == kKindFish && k2 == kKindFish) {
        s = player_has_event(d, me, kEventSunfish) ? 5.0 : 3.6;
      } else if ((k1 == kKindCrab || k1 == kKindLobster) && (k2 == kKindCrab || k2 == kKindLobster)) {
        if (k1 == kKindLobster || k2 == kKindLobster) s = (d.deck_size >= 2) ? 4.8 : 2.0;
        else s = player_has_event(d, me, kEventHermitCrab) ? 4.9 : 3.7;
      } else if (k1 == kKindShark && k2 == kKindShark) {
        s = (!is_protected(d, opp) && total_played_duos(d, opp) > 0) ? 5.1 : 1.6;
      } else if ((k1 == kKindSwimmer && k2 == kKindShark) || (k1 == kKindShark && k2 == kKindSwimmer)) {
        s = (!is_protected(d, opp) && d.hand_size[at(opp)] > 0) ? 4.6 : 1.5;
      } else if ((k1 == kKindSwimmer && k2 == kKindJellyfish) || (k1 == kKindJellyfish && k2 == kKindSwimmer)) {
        s = (!is_protected(d, opp)) ? 4.3 : 1.5;
      } else if (k1 == kKindSwimmer && k2 == kKindSwimmer) {
        s = (!is_protected(d, opp) && d.hand_size[at(opp)] >= 2) ? 3.8 : 1.4;
      } else {
        s = 3.0;
      }
    } else if (act >= kActStartTrioBase && act < kActStartTrioBase + kNumStarfishArchs) {
      s = 3.9;  // +2 guaranteed Trio jump over unplayed Duo
    } else if (act >= kActPlayTrioDuoBase && act < kActPlayTrioDuoBase + kNumDuos) {
      // Spend weakest-effect duo on Starfish Trio (save Boat+Boat / Lobster / attack duos!).
      const auto& duo = all_duos()[at(act - kActPlayTrioDuoBase)];
      const int k1 = kArchetypes[at(duo.arch1)].kind;
      const int k2 = kArchetypes[at(duo.arch2)].kind;
      s = 4.0;
      if (k1 == kKindBoat && k2 == kKindBoat) s -= 1.6;
      else if (k1 == kKindLobster || k2 == kKindLobster) s -= 1.3;
      else if (k1 == kKindFish && k2 == kKindFish && player_has_event(d, me, kEventSunfish)) s -= 1.4;
    } else if (act >= kActPlaceShieldBase && act < kActPlaceShieldBase + kNumShellArchs) {
      // Event #12 Coral Reef: weigh Shell point loss vs immunity from active attack threats.
      const int sh_arch = kFirstShellArch + (act - kActPlaceShieldBase);
      SeaSaltData after_sh = sim_me;
      --after_sh.hand_counts[at(me)][at(sh_arch)];
      --after_sh.hand_size[at(me)];
      const auto after_bd = compute_score_breakdown(after_sh, me);
      const double cost = static_cast<double>(my_bd.total - after_bd.total) +
                          0.3 * static_cast<double>(my_bd.color_bonus - after_bd.color_bonus);
      double threat = 0.8 + 0.35 * std::min<int>(6, d.hand_size[at(me)]);
      if (sim_me.hand_counts[at(me)][kMermaidArch] >= 2) threat += 1.6;
      if (player_has_event(d, opp, kEventWaterRodeo) && total_played_duos(d, me) >= 2) threat += 1.5;
      if (d.scores[at(me)] + after_bd.total >= points_to_end_round(d, me) && d.deck_size <= 8) threat -= 2.0;
      s = threat - cost;
    } else if (act == kActCallStop || act == kActCallLastChance) {
      const double my_stop_match = d.scores[at(me)] + my_bd.total;
      const double opp_stop_match = d.scores[at(opp)] + opp_now_est;
      const double ev_stop = static_cast<double>(my_bd.total) - opp_now_est +
                             ((my_stop_match > opp_stop_match) ? trophy_leader_bias : -trophy_leader_bias);
      const double margin = static_cast<double>(my_bd.total) - opp_lc_est;
      const double p_win = 1.0 / (1.0 + std::exp(-0.7 * (margin - 0.4)));
      const double ev_lc = p_win * (my_bd.total + my_bd.color_bonus - opp_cb_est) +
                           (1.0 - p_win) * (my_bd.color_bonus - (opp_lc_est + opp_cb_est));

      if (act == kActCallStop) {
        if (my_stop_match >= kTargetScore && my_stop_match > opp_stop_match + 1.5) {
          s = 90.0;  // Deterministic match-clinching STOP!
        } else if (opp_stop_match >= kTargetScore && my_stop_match < opp_stop_match) {
          s = -25.0;  // Calling STOP loses the match!
        } else {
          s = 2.2 + 0.55 * ev_stop + ((d.deck_size <= 6) ? 1.5 : 0.0);
        }
      } else {
        const double my_lc_match = d.scores[at(me)] + my_bd.total + my_bd.color_bonus;
        s = 2.0 + 0.55 * ev_lc;
        if (my_lc_match >= kTargetScore && p_win >= 0.68 && my_stop_match < kTargetScore) s += 18.0;
        if (d.deck_size <= 2) s -= 4.0;  // Empty-deck wipe risk on final LC turn!
      }
    } else if (act == kActEndTurn) {
      // Keep playing if hand is still building and opponent isn't close to ending round.
      s = (opp_now_est >= points_to_end_round(d, opp) - 1) ? 1.8 : 3.1;
    } else if (act == kActCrabPile0 || act == kActCrabPile1) {
      const int pile = act - kActCrabPile0;
      s = 0.15 * d.discard_size[at(pile)] + card_strategic_gain(d, me, d.discard_top[at(pile)], bt);
    } else if (act >= kActCrabTakeArchBase && act < kActCrabTakeArchBase + kNumArchetypes) {
      s = card_strategic_gain(d, me, act - kActCrabTakeArchBase, bt);
    } else if (act >= kActSwapTakeArchBase && act < kActSwapTakeArchBase + kNumArchetypes) {
      const int a = act - kActSwapTakeArchBase;
      s = card_strategic_gain(d, me, a, bt) + ((a == kMermaidArch) ? 3.0 : 0.4);
    } else if (act == kActSwapPass) {
      s = 0.25;
    } else if (act >= kActSwapGiveArchBase && act < kActSwapGiveArchBase + kNumArchetypes) {
      const int a = act - kActSwapGiveArchBase;
      SeaSaltData tmp = sim_me;
      --tmp.hand_counts[at(me)][at(a)];
      --tmp.hand_size[at(me)];
      const auto after_bd = compute_score_breakdown(tmp, me);
      s = static_cast<double>(after_bd.total - my_bd.total) +
          0.3 * static_cast<double>(after_bd.color_bonus - my_bd.color_bonus) -
          ((a == kMermaidArch) ? 15.0 : 0.0);
    } else if (act >= kActStealDuoBase && act < kActStealDuoBase + kNumDuos) {
      const auto& duo = all_duos()[at(act - kActStealDuoBase)];
      s = 2.0 + 0.5 * (card_strategic_gain(d, me, duo.arch1, bt) +
                       card_strategic_gain(d, me, duo.arch2, bt));
    } else if (act == kActAngelfishPile0 || act == kActAngelfishPile1) {
      const int pile = act - kActAngelfishPile0;
      s = card_strategic_gain(d, me, d.discard_top[at(pile)], bt);
    } else if (act >= kActKeepEventBase && act < kActKeepEventBase + kNumEvents) {
      s = event_keep_value(d, me, 1 + (act - kActKeepEventBase));
    }
    res.scores[i] = s;
  }
  return res;
}

}  // namespace board_ai::seasalt
