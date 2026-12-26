#include "seasalt_net_adapter.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

#include "../../engine/core/viz_runtime.h"
#include "seasalt_belief.h"

namespace board_ai::seasalt {

namespace {

inline std::size_t at(int i) { return static_cast<std::size_t>(i); }

inline float normf(float v, float scale) {
  return std::max(-1.5f, std::min(2.0f, v / scale));
}

float* push_token(std::vector<float>& out, int entity_id, int anchor_idx, int token_type) {
  const std::size_t off = out.size();
  out.resize(off + SeaSaltFeatureEncoder::kTokenDim, 0.0f);
  float* t = out.data() + off;
  t[0] = 1.0f;
  t[1] = static_cast<float>(entity_id);
  t[2] = (anchor_idx >= 0) ? static_cast<float>(1 + anchor_idx) : 0.0f;
  t[3] = static_cast<float>(token_type);
  return t;
}

void set_rel(float* t, int key, std::initializer_list<int> links) {
  t[SeaSaltFeatureEncoder::kRelKeyCol] = static_cast<float>(key);
  int idx = 0;
  for (int l : links) {
    if (l > 0 && idx < SeaSaltFeatureEncoder::kRelLinkCount) {
      t[SeaSaltFeatureEncoder::kRelLinkCol + idx] = static_cast<float>(l);
      ++idx;
    }
  }
}

struct GreedyDuoPlan {
  int crab_lobster = 0;
  int boat_boat = 0;
  int swim_shark = 0;
  int swim_jelly = 0;
  int crab_crab = 0;
  int rodeo = 0;
  int fish_fish = 0;
  int passive_swim = 0;
  int eff_shark = 0;
  int eff_crab = 0;
  int eff_fish_lobster = 0;
  int total_duos = 0;
  int extra_acqs = 0;
  std::array<int, kNumArchetypes> used_arch_count{};
  std::array<int, kNumArchetypes> rodeo_arch_count{};
};

struct RoundBudget {
  int max_plays_left = 99;
  int max_acq_left = 8;
};

GreedyDuoPlan match_greedy_duos(const SeaSaltData& d, int seat,
                                const std::array<int, kNumArchetypes>& known_hand) {
  GreedyDuoPlan g;
  const bool has_salt = (d.extra_salt != 0);
  const bool has_pepper = (d.extra_pepper != 0);
  const int opp = 1 - seat;
  const bool opp_prot = is_protected(d, opp);
  const int opp_hand_sz = std::max(0, static_cast<int>(d.hand_size[at(opp)]));

  std::array<int, kNumArchetypes> rem_hand{};
  int crabs = 0, lobsters = 0, boats = 0, fish = 0, swim = 0, shark = 0, jelly = 0;
  for (int a = 0; a < kNumArchetypes; ++a) {
    if (!has_salt && is_extra_salt_arch(a)) continue;
    const int h = std::max(0, known_hand[at(a)]);
    rem_hand[at(a)] = h;
    if (h == 0) continue;
    const int k = kArchetypes[at(a)].kind;
    if (k == kKindCrab) crabs += h;
    else if (has_salt && k == kKindLobster) lobsters += h;
    else if (k == kKindBoat) boats += h;
    else if (k == kKindFish) fish += h;
    else if (k == kKindSwimmer) swim += h;
    else if (k == kKindShark) shark += h;
    else if (has_salt && k == kKindJellyfish) jelly += h;
  }
  auto take_kind = [&](int kind, int need, std::array<int, kNumArchetypes>* extra_out = nullptr) {
    int left = need;
    for (int a = 0; a < kNumArchetypes && left > 0; ++a) {
      if (!has_salt && is_extra_salt_arch(a)) continue;
      if (kArchetypes[at(a)].kind != kind || rem_hand[at(a)] <= 0) continue;
      const int tk = std::min(left, rem_hand[at(a)]);
      rem_hand[at(a)] -= tk;
      g.used_arch_count[at(a)] += tk;
      if (extra_out != nullptr) (*extra_out)[at(a)] += tk;
      left -= tk;
    }
    return need - left;
  };

  g.crab_lobster = has_salt ? std::min(crabs, lobsters) : 0;
  crabs -= g.crab_lobster;
  lobsters -= g.crab_lobster;
  take_kind(kKindCrab, g.crab_lobster);
  take_kind(kKindLobster, g.crab_lobster);

  g.boat_boat = boats / 2;
  take_kind(kKindBoat, 2 * g.boat_boat);

  g.swim_shark = (!opp_prot && opp_hand_sz > 0) ? std::min({swim, shark, opp_hand_sz}) : 0;
  swim -= g.swim_shark;
  shark -= g.swim_shark;
  take_kind(kKindSwimmer, g.swim_shark);
  take_kind(kKindShark, g.swim_shark);

  g.swim_jelly = (!opp_prot && has_salt) ? std::min(swim, jelly) : 0;
  swim -= g.swim_jelly;
  jelly -= g.swim_jelly;
  take_kind(kKindSwimmer, g.swim_jelly);
  take_kind(kKindJellyfish, g.swim_jelly);

  g.crab_crab = crabs / 2;
  take_kind(kKindCrab, 2 * g.crab_crab);

  if (has_pepper && player_has_event(d, seat, kEventWaterRodeo)) {
    const int r_sw = swim / 2;
    const int r_sh = shark / 2;
    g.rodeo = r_sw + r_sh;
    take_kind(kKindSwimmer, 2 * r_sw, &g.rodeo_arch_count);
    take_kind(kKindShark, 2 * r_sh, &g.rodeo_arch_count);
    swim %= 2;
    shark %= 2;
  }

  g.fish_fish = fish / 2;
  take_kind(kKindFish, 2 * g.fish_fish);
  g.passive_swim = std::min(swim, shark + (has_salt ? jelly : 0));
  take_kind(kKindSwimmer, g.passive_swim);
  const int p_sh = take_kind(kKindShark, g.passive_swim);
  if (has_salt && p_sh < g.passive_swim) take_kind(kKindJellyfish, g.passive_swim - p_sh);

  g.eff_shark = std::min(g.swim_shark, opp_prot ? 0 : opp_hand_sz);
  g.eff_crab = std::min(g.crab_crab, static_cast<int>(d.discard_size[0] + d.discard_size[1]));
  g.eff_fish_lobster = std::min(g.fish_fish + g.crab_lobster, static_cast<int>(d.deck_size));
  g.total_duos = g.crab_lobster + g.boat_boat + g.swim_shark + g.swim_jelly + g.crab_crab +
                 g.rodeo + g.fish_fish + g.passive_swim;
  g.extra_acqs = g.boat_boat + g.eff_fish_lobster + g.eff_crab + g.eff_shark;
  return g;
}

RoundBudget compute_round_budget(const SeaSaltData& d, int p, int other_known_score,
                                 const GreedyDuoPlan& duos) {
  RoundBudget b;
  if (d.terminal || d.announcement == kAnnStop || d.announcement == kAnnEmpty ||
      d.announcement == kAnnMermaids) {
    b.max_plays_left = 0;
    b.max_acq_left = 0;
    return b;
  }
  if (d.announcement == kAnnLastChance) {
    if (p == d.caller) {
      b.max_plays_left = 0;
      b.max_acq_left = 0;
      return b;
    }
    if (d.stunned[at(p)] != 0) {
      b.max_plays_left = 0;
      b.max_acq_left = (d.turn_player != p || d.phase == kPhaseDraw) ? 1 : 0;
      return b;
    }
    b.max_plays_left = 99;
    int base_draw = (d.turn_player != p || d.phase == kPhaseDraw) ? 1 : 0;
    if (d.current_player == p &&
        (d.phase == kPhaseKeepDrawn || d.phase == kPhaseCrabPile ||
         d.phase == kPhaseCrabCard || d.phase == kPhaseAngelfish)) {
      ++base_draw;
    }
    b.max_acq_left = base_draw + duos.extra_acqs;
    return b;
  }
  if (d.turn_player == p && d.stunned[at(p)] != 0) {
    b.max_plays_left = (other_known_score >= points_to_end_round(d, 1 - p)) ? 0 : 99;
    if (b.max_plays_left == 0) {
      b.max_acq_left =
          (d.phase == kPhaseDraw || (d.current_player == p && d.phase == kPhaseKeepDrawn)) ? 1 : 0;
    } else {
      b.max_acq_left = (d.deck_size == 0 && d.phase >= kPhasePlay) ? 0 : 8;
    }
    return b;
  }
  b.max_plays_left = 99;
  b.max_acq_left = (d.deck_size == 0 && d.turn_player == p && d.phase >= kPhasePlay)
                       ? duos.extra_acqs
                       : 8;
  return b;
}

struct PlayerPotential {
  SeaSaltScoreBreakdown bd{};
  int known_hand_total = 0;
  int unknown_hand_cards = 0;
  int unplayed_duos = 0;
  int eff_starfish_trios = 0;
  int unplayed_trio_bonus = 0;
  int best_collector_jump = 0;
  std::array<int, kNumStarfishArchs> starfish_arch_realizable{};
  int mermaids_held = 0;
  int mermaid_gap = 4;
  int threshold_pts = 7;
  int threshold_gap = 7;
  int match_gap_stop = 40;
  int match_gap_lc = 40;
  float expected_total = 0.0f;
  float upper_threat = 0.0f;
};

PlayerPotential analyze_potential(const SeaSaltData& d, int seat,
                                  const std::array<int, kNumArchetypes>& known_hand,
                                  bool exact_hand, bool v2_fixes,
                                  const GreedyDuoPlan& duos, const RoundBudget& budget) {
  PlayerPotential p;
  SeaSaltData sim = d;
  for (int a = 0; a < kNumArchetypes; ++a) {
    sim.hand_counts[at(seat)][at(a)] = static_cast<std::int8_t>(std::max(0, known_hand[at(a)]));
    p.known_hand_total += std::max(0, known_hand[at(a)]);
  }
  p.unknown_hand_cards = exact_hand ? 0 : std::max(0, static_cast<int>(d.hand_size[at(seat)]) - p.known_hand_total);
  p.bd = compute_score_breakdown(sim, seat);

  const bool has_salt = (d.extra_salt != 0);
  const bool has_pepper = (d.extra_pepper != 0);

  // Count unplayed duo pairs and Starfish trio jump (+2 per trio played).
  int crabs_lob = 0, boats = 0, fish = 0, swim = 0, shark = 0, jelly = 0, starfish = 0;
  int shells = 0, octo = 0, peng = 0, sailor = 0;
  for (int a = 0; a < kNumArchetypes; ++a) {
    if (!has_salt && is_extra_salt_arch(a)) continue;
    const int h = std::max(0, known_hand[at(a)]);
    if (h == 0) continue;
    const int k = kArchetypes[at(a)].kind;
    if (k == kKindCrab || (has_salt && k == kKindLobster)) crabs_lob += h;
    else if (k == kKindBoat) boats += h;
    else if (k == kKindFish) fish += h;
    else if (k == kKindSwimmer) swim += h;
    else if (k == kKindShark) shark += h;
    else if (has_salt && k == kKindJellyfish) jelly += h;
    else if (has_salt && k == kKindStarfish) starfish += h;
    else if (k == kKindShell) shells += h;
    else if (k == kKindOctopus) octo += h;
    else if (k == kKindPenguin) peng += h;
    else if (k == kKindSailor) sailor += h;
  }
  const int hand_non_rodeo_duos =
      (crabs_lob / 2) + (boats / 2) + (fish / 2) + std::min(swim, shark + jelly);
  if (!v2_fixes) {
    const bool rodeo = has_pepper && player_has_event(d, seat, kEventWaterRodeo);
    int swim_duos = 0;
    if (rodeo) {
      const int cross = std::min(swim, shark + jelly);
      const int rem_sw = swim - cross;
      const int rem_sh = std::max(0, shark - std::max(0, cross - jelly));
      swim_duos = cross + (rem_sw / 2) + (rem_sh / 2);
    } else {
      swim_duos = std::min(swim, shark + jelly);
    }
    p.unplayed_duos = (crabs_lob / 2) + (boats / 2) + (fish / 2) + swim_duos;
    if (d.bga_rules != 0) {
      const int used_sf = has_salt ? std::min(starfish, hand_non_rodeo_duos) : 0;
      const int rodeo_extra = std::max(0, p.unplayed_duos - hand_non_rodeo_duos);
      const int rodeo_sf =
          has_salt ? std::min(std::max(0, starfish - used_sf), rodeo_extra) : 0;
      p.eff_starfish_trios = used_sf + rodeo_sf;
      p.unplayed_trio_bonus = rodeo_extra + 2 * rodeo_sf;
    } else {
      p.eff_starfish_trios = has_salt ? std::min(starfish, p.unplayed_duos) : 0;
      p.unplayed_trio_bonus = 2 * p.eff_starfish_trios;
    }
  } else if (budget.max_plays_left == 0) {
    p.unplayed_duos = 0;
    p.eff_starfish_trios =
        (d.bga_rules != 0 && has_salt) ? std::min(starfish, hand_non_rodeo_duos) : 0;
    p.unplayed_trio_bonus = 0;
  } else {
    p.unplayed_duos = duos.total_duos;
    const bool in_trio_duo = (d.phase == kPhaseTrioDuo && d.current_player == seat);
    const int pend_sf = (in_trio_duo && d.private_pending_arch[at(seat)] >= kFirstStarfishArch &&
                         d.private_pending_arch[at(seat)] < kFirstStarfishArch + kNumStarfishArchs)
                            ? static_cast<int>(d.private_pending_arch[at(seat)])
                            : -1;
    const int in_flight_starfish =
        (in_trio_duo && !exact_hand && (pend_sf >= 0 ? known_hand[at(pend_sf)] == 0 : starfish == 0))
            ? 1
            : 0;
    if (d.bga_rules != 0) {
      const int used_sf = has_salt ? std::min(starfish, hand_non_rodeo_duos) : 0;
      const int rodeo_extra = std::max(0, p.unplayed_duos - hand_non_rodeo_duos);
      const int rem_sf_for_rodeo =
          has_salt ? std::max(0, starfish + in_flight_starfish - used_sf) : 0;
      const int rodeo_sf = std::min(rem_sf_for_rodeo, rodeo_extra);
      p.eff_starfish_trios = used_sf + rodeo_sf;
      p.unplayed_trio_bonus = rodeo_extra + 2 * rodeo_sf;
    } else {
      p.eff_starfish_trios =
          has_salt ? std::min(starfish + in_flight_starfish, p.unplayed_duos) : 0;
      p.unplayed_trio_bonus = 2 * p.eff_starfish_trios;
    }
    if (has_salt && p.eff_starfish_trios > 0) {
      int rem_sf = p.eff_starfish_trios;
      if (pend_sf >= kFirstStarfishArch && pend_sf < kFirstStarfishArch + kNumStarfishArchs &&
          known_hand[at(pend_sf)] > 0) {
        p.starfish_arch_realizable[at(pend_sf - kFirstStarfishArch)] = 1;
        --rem_sf;
      }
      for (int s = 0; s < kNumStarfishArchs && rem_sf > 0; ++s) {
        const int a = kFirstStarfishArch + s;
        const int avail = std::max(0, known_hand[at(a)] - p.starfish_arch_realizable[at(s)]);
        const int take = std::min(rem_sf, avail);
        p.starfish_arch_realizable[at(s)] += take;
        rem_sf -= take;
      }
    }
  }

  // Marginal next-tier collector jump in hand+table.
  int tbl_sh = 0, tbl_oc = 0, tbl_pe = 0, tbl_sa = 0;
  for (int a = 0; a < kNumArchetypes; ++a) {
    const int tc = std::max(0, static_cast<int>(d.played_trio_card_counts[at(seat)][at(a)]));
    const int k = kArchetypes[at(a)].kind;
    if (k == kKindShell) tbl_sh += tc;
    else if (k == kKindOctopus) tbl_oc += tc;
    else if (k == kKindPenguin) tbl_pe += tc;
    else if (k == kKindSailor) tbl_sa += tc;
  }
  if (!v2_fixes || budget.max_acq_left > 0) {
    const bool dance_shells = v2_fixes && has_pepper && player_has_event(d, seat, kEventDanceShells);
    const bool kraken = has_pepper && player_has_event(d, seat, kEventKraken);
    if (dance_shells) {
      if (shells + tbl_sh < 6) p.best_collector_jump = std::max(p.best_collector_jump, 2);
    } else {
      if (shells + tbl_sh >= 1 && shells + tbl_sh < 6) p.best_collector_jump = std::max(p.best_collector_jump, 2);
    }
    if (octo + tbl_oc >= 1 && octo + tbl_oc < 5) {
      if (!kraken) {
        p.best_collector_jump = std::max(p.best_collector_jump, 3);
      } else if (v2_fixes) {
        p.best_collector_jump = std::max(p.best_collector_jump, 1);
      }
    }
    if (peng + tbl_pe == 1 || peng + tbl_pe == 2) p.best_collector_jump = std::max(p.best_collector_jump, 2);
    if (sailor + tbl_sa == 1) p.best_collector_jump = std::max(p.best_collector_jump, 5);
  }

  p.mermaids_held = std::max(0, known_hand[kMermaidArch]);
  p.mermaid_gap = std::max(0, mermaids_to_win(d, seat) - p.mermaids_held);
  p.threshold_pts = points_to_end_round(d, seat);
  p.threshold_gap = std::max(0, p.threshold_pts - p.bd.total);
  p.match_gap_stop = std::max(0, kTargetScore - (d.scores[at(seat)] + p.bd.total));
  p.match_gap_lc = std::max(0, kTargetScore - (d.scores[at(seat)] + p.bd.total + p.bd.color_bonus));
  p.expected_total = static_cast<float>(p.bd.total + p.unplayed_trio_bonus) +
                     1.2f * static_cast<float>(p.unknown_hand_cards);
  p.upper_threat = static_cast<float>(p.bd.total + p.unplayed_trio_bonus) +
                   2.25f * static_cast<float>(p.unknown_hand_cards);
  return p;
}

std::array<float, kNumArchetypes> compute_acq_weights(
    const SeaSaltData& d, int seat, int me, const RoundBudget& budget,
    const GreedyDuoPlan& duos, const std::array<float, kNumArchetypes>& unseen_pool_f,
    const std::array<std::array<int, kNumArchetypes>, 2>& buried_est,
    const std::array<int, kNumArchetypes>& delta_pts,
    const std::array<int, kNumArchetypes>& delta_cb,
    int best_drawn_arch, int best_crab_buried_arch) {
  std::array<float, kNumArchetypes> w_acq{};
  if (budget.max_acq_left <= 0) return w_acq;

  const bool has_salt = (d.extra_salt != 0);
  const float B_p = static_cast<float>(std::min(budget.max_acq_left, 2));
  auto is_pos = [&](int a) { return delta_pts[at(a)] > 0 || delta_cb[at(a)] > 0; };

  std::array<float, kNumArchetypes> reachable{};
  float used = 0.0f;
  const bool in_keep = (seat == me && d.phase == kPhaseKeepDrawn && d.current_player == me);
  const bool in_crab = (seat == me && d.phase == kPhaseCrabCard && d.current_player == me);
  if (in_keep && budget.max_acq_left == 1) {
    if (best_drawn_arch >= 0 && best_drawn_arch < kNumArchetypes &&
        (has_salt || !is_extra_salt_arch(best_drawn_arch))) {
      reachable[at(best_drawn_arch)] = 1.0f;
    }
  } else if (in_crab && budget.max_acq_left == 1) {
    if (best_crab_buried_arch >= 0 && best_crab_buried_arch < kNumArchetypes &&
        (has_salt || !is_extra_salt_arch(best_crab_buried_arch))) {
      reachable[at(best_crab_buried_arch)] = 1.0f;
    }
  } else {
    for (int a = 0; a < kNumArchetypes; ++a) {
      if (!has_salt && is_extra_salt_arch(a)) continue;
      if (in_keep && d.drawn_counts[at(me)][at(a)] > 0) continue;
      float r = unseen_pool_f[at(a)];
      if (d.discard_size[0] > 0 && d.discard_top[0] == a) r += 1.0f;
      if (d.discard_size[1] > 0 && d.discard_top[1] == a) r += 1.0f;
      if (duos.eff_crab > 0) {
        r += static_cast<float>(buried_est[0][at(a)] + buried_est[1][at(a)]);
      }
      reachable[at(a)] = r;
    }
    if (in_keep) {
      if (best_drawn_arch >= 0 && best_drawn_arch < kNumArchetypes && is_pos(best_drawn_arch)) {
        w_acq[at(best_drawn_arch)] = 1.0f;
      }
      used += 1.0f;
    } else if (in_crab && best_crab_buried_arch >= 0 && best_crab_buried_arch < kNumArchetypes) {
      if (is_pos(best_crab_buried_arch)) {
        w_acq[at(best_crab_buried_arch)] = 1.0f;
      }
      reachable[at(best_crab_buried_arch)] = 0.0f;
      used += 1.0f;
    }
  }

  if (used + 1.0f <= B_p + 1e-6f &&
      ((d.phase == kPhaseDraw && d.current_player == seat) || seat != d.current_player)) {
    int best_top = -1;
    float best_sc = -1e9f;
    for (int pile = 0; pile < 2; ++pile) {
      if (d.discard_size[at(pile)] <= 0) continue;
      const int a = d.discard_top[at(pile)];
      if (a < 0 || a >= kNumArchetypes || reachable[at(a)] <= 1e-6f || !is_pos(a)) continue;
      if (w_acq[at(a)] >= 1.0f - 1e-6f) continue;
      const float sc = static_cast<float>(delta_pts[at(a)]) + 0.35f * static_cast<float>(delta_cb[at(a)]);
      if (sc > best_sc) {
        best_sc = sc;
        best_top = a;
      }
    }
    if (best_top >= 0) {
      w_acq[at(best_top)] = 1.0f;
      used += 1.0f;
    }
  }

  float B_rem = std::max(0.0f, B_p - used);
  for (int pass = 0; pass < 3 && B_rem > 1e-6f; ++pass) {
    float sum_r = 0.0f;
    for (int a = 0; a < kNumArchetypes; ++a) {
      if (w_acq[at(a)] < 1.0f - 1e-6f && reachable[at(a)] > 1e-6f && is_pos(a)) {
        sum_r += reachable[at(a)];
      }
    }
    if (sum_r <= 1e-6f) break;
    float newly_used = 0.0f;
    for (int a = 0; a < kNumArchetypes; ++a) {
      if (w_acq[at(a)] < 1.0f - 1e-6f && reachable[at(a)] > 1e-6f && is_pos(a)) {
        const float add = std::min(1.0f - w_acq[at(a)], B_rem * (reachable[at(a)] / sum_r));
        w_acq[at(a)] += add;
        newly_used += add;
      }
    }
    B_rem = std::max(0.0f, B_rem - newly_used);
    if (newly_used <= 1e-6f) break;
  }
  return w_acq;
}

std::array<float, kNumArchetypes> compute_tier2_acq_plan(
    const SeaSaltData& d, int seat, int me, const RoundBudget& budget,
    const GreedyDuoPlan& duos, const std::array<float, kNumArchetypes>& unseen_pool_f,
    const std::array<std::array<int, kNumArchetypes>, 2>& buried_est,
    const std::array<int, kNumArchetypes>& delta_pts,
    const std::array<int, kNumArchetypes>& delta_cb,
    int best_drawn_arch, int best_crab_buried_arch) {
  std::array<float, kNumArchetypes> w_plan{};
  if (budget.max_acq_left <= 0) return w_plan;

  const bool has_salt = (d.extra_salt != 0);
  const int K_acq = std::min(budget.max_acq_left, 2);
  auto is_pos = [&](int a) { return delta_pts[at(a)] > 0 || delta_cb[at(a)] > 0; };
  auto single_val = [&](int a) {
    return static_cast<float>(delta_pts[at(a)]) + 0.35f * static_cast<float>(delta_cb[at(a)]);
  };
  const bool in_keep = (seat == me && d.phase == kPhaseKeepDrawn && d.current_player == me);
  const bool in_crab = (seat == me && d.phase == kPhaseCrabCard && d.current_player == me);

  if (in_keep && budget.max_acq_left == 1) {
    if (best_drawn_arch >= 0 && best_drawn_arch < kNumArchetypes &&
        (has_salt || !is_extra_salt_arch(best_drawn_arch)) && is_pos(best_drawn_arch)) {
      w_plan[at(best_drawn_arch)] = 1.0f;
    }
    return w_plan;
  }
  if (in_crab && budget.max_acq_left == 1) {
    if (best_crab_buried_arch >= 0 && best_crab_buried_arch < kNumArchetypes &&
        (has_salt || !is_extra_salt_arch(best_crab_buried_arch)) &&
        is_pos(best_crab_buried_arch)) {
      w_plan[at(best_crab_buried_arch)] = 1.0f;
    }
    return w_plan;
  }

  std::array<float, kNumArchetypes> reachable{};
  float total_unseen = 0.0f;
  for (int a = 0; a < kNumArchetypes; ++a) {
    if (!has_salt && is_extra_salt_arch(a)) continue;
    total_unseen += unseen_pool_f[at(a)];
    float r = (in_keep && d.drawn_counts[at(me)][at(a)] > 0) ? 0.0f : unseen_pool_f[at(a)];
    if (d.discard_size[0] > 0 && d.discard_top[0] == a) r += 1.0f;
    if (d.discard_size[1] > 0 && d.discard_top[1] == a) r += 1.0f;
    if (duos.eff_crab > 0) {
      r += static_cast<float>(buried_est[0][at(a)] + buried_est[1][at(a)]);
    }
    reachable[at(a)] = r;
  }
  const float denom = std::max(1.0f, total_unseen);

  int slots_used = 0;
  if (in_keep && best_drawn_arch >= 0 && best_drawn_arch < kNumArchetypes &&
      is_pos(best_drawn_arch)) {
    w_plan[at(best_drawn_arch)] = 1.0f;
    ++slots_used;
  } else if (in_crab && best_crab_buried_arch >= 0 && best_crab_buried_arch < kNumArchetypes &&
             is_pos(best_crab_buried_arch)) {
    w_plan[at(best_crab_buried_arch)] = 1.0f;
    ++slots_used;
  }

  while (slots_used < K_acq) {
    int best_a = -1;
    float best_sc = -1e9f;
    float best_rp = 0.0f;
    for (int a = 0; a < kNumArchetypes; ++a) {
      if (!has_salt && is_extra_salt_arch(a)) continue;
      if (w_plan[at(a)] > 0.0f || reachable[at(a)] <= 1e-6f || !is_pos(a)) continue;
      const bool direct_top =
          ((d.phase == kPhaseDraw && d.current_player == seat) || seat != d.current_player) &&
          ((d.discard_size[0] > 0 && d.discard_top[0] == a) ||
           (d.discard_size[1] > 0 && d.discard_top[1] == a));
      const float rp = direct_top ? 1.0f : std::min(1.0f, reachable[at(a)] / denom);
      const float sc = (direct_top ? 100.0f : 0.0f) + rp * single_val(a);
      if (sc > best_sc) {
        best_sc = sc;
        best_a = a;
        best_rp = rp;
      }
    }
    if (best_a < 0) break;
    w_plan[at(best_a)] = best_rp;
    ++slots_used;
  }
  return w_plan;
}

void init_seasalt_token_layout(TokenLayout& layout, int num_token_types, int num_entity_ids,
                               int rel_max_id) {
  layout.variable_tokens = true;
  layout.token_positions = false;
  layout.token_dim = SeaSaltFeatureEncoder::kTokenDim;
  layout.num_token_types = num_token_types;
  layout.num_entity_ids = num_entity_ids;
  layout.num_pointer_heads = SeaSaltFeatureEncoder::kNumPointerHeads;
  layout.action_token.assign(at(kActionSpace), -1);
  layout.action_head.assign(at(kActionSpace), -1);
  layout.num_anchor_ids = SeaSaltFeatureEncoder::kNumAnchors;
  layout.anchor_action.assign(
      at(SeaSaltFeatureEncoder::kNumAnchors * SeaSaltFeatureEncoder::kNumPointerHeads), -1);
  layout.relation_key_column = SeaSaltFeatureEncoder::kRelKeyCol;
  layout.relation_link_column = SeaSaltFeatureEncoder::kRelLinkCol;
  layout.relation_link_count = SeaSaltFeatureEncoder::kRelLinkCount;
  layout.relation_max_id = rel_max_id;
  layout.graph_sparse_mask = false;

  auto bind = [&](int anchor_idx, int head, int action) {
    layout.anchor_action[at(anchor_idx * SeaSaltFeatureEncoder::kNumPointerHeads + head)] = action;
  };

  bind(SeaSaltFeatureEncoder::kAnchorGlobal, 0, kActDrawDeck);
  bind(SeaSaltFeatureEncoder::kAnchorGlobal, 1, kActEndTurn);
  bind(SeaSaltFeatureEncoder::kAnchorGlobal, 2, kActCallStop);
  bind(SeaSaltFeatureEncoder::kAnchorGlobal, 3, kActCallLastChance);
  bind(SeaSaltFeatureEncoder::kAnchorGlobal, 4, kActWinMermaids);
  bind(SeaSaltFeatureEncoder::kAnchorGlobal, 5, kActSwapPass);

  for (int p = 0; p < 2; ++p) {
    bind(SeaSaltFeatureEncoder::kAnchorPileBase + p, 0, kActTakeDiscard0 + p);
    bind(SeaSaltFeatureEncoder::kAnchorPileBase + p, 1, kActDiscardPile0 + p);
    bind(SeaSaltFeatureEncoder::kAnchorPileBase + p, 2, kActCrabPile0 + p);
    bind(SeaSaltFeatureEncoder::kAnchorPileBase + p, 3, kActAngelfishPile0 + p);
  }
  for (int ev = 0; ev < kNumEvents; ++ev) {
    bind(SeaSaltFeatureEncoder::kAnchorEventBase + ev, 0, kActKeepEventBase + ev);
  }
  for (int a = 0; a < kNumArchetypes; ++a) {
    bind(SeaSaltFeatureEncoder::kAnchorArchBase + a, 0, kActKeepDrawnBase + a);
    bind(SeaSaltFeatureEncoder::kAnchorArchBase + a, 1, kActCrabTakeArchBase + a);
    bind(SeaSaltFeatureEncoder::kAnchorArchBase + a, 2, kActSwapTakeArchBase + a);
    bind(SeaSaltFeatureEncoder::kAnchorArchBase + a, 3, kActSwapGiveArchBase + a);
    if (a >= kFirstShellArch && a < kFirstShellArch + kNumShellArchs) {
      bind(SeaSaltFeatureEncoder::kAnchorArchBase + a, 4, kActPlaceShieldBase + (a - kFirstShellArch));
    } else if (a >= kFirstStarfishArch && a < kFirstStarfishArch + kNumStarfishArchs) {
      bind(SeaSaltFeatureEncoder::kAnchorArchBase + a, 4, kActStartTrioBase + (a - kFirstStarfishArch));
    }
  }
}

}  // namespace

SeaSaltV1FeatureEncoder::SeaSaltV1FeatureEncoder() {
  init_seasalt_token_layout(layout_, kNumTokenTypes, kNumEntityIds, kRelMaxId);
}

std::string SeaSaltV1FeatureEncoder::layout_json() {
  return "{\"token_dim\":64,\"header\":4,"
         "\"header_fields\":[\"valid\",\"entity\",\"anchor\",\"type\"],"
         "\"num_heads\":6,\"relation_key_column\":57,\"relation_link_column\":58,"
         "\"relation_link_count\":6,\"relation_max_id\":35,"
         "\"token_positions\":false,\"graph_sparse_mask\":false,"
         "\"types\":[\"global\",\"player\",\"discard_pile\",\"event\",\"archetype\"]}";
}

void encode_seasalt_tokens(const IGameState& masked_state, int perspective_player,
                           const IBeliefTracker* tracker, std::vector<float>* out,
                           bool v2_mode) {
  using E = SeaSaltFeatureEncoder;
  constexpr int kHeaderDim = E::kHeaderDim;
  constexpr int kAnchorGlobal = E::kAnchorGlobal;
  constexpr int kAnchorPileBase = E::kAnchorPileBase;
  constexpr int kAnchorEventBase = E::kAnchorEventBase;
  constexpr int kAnchorArchBase = E::kAnchorArchBase;
  constexpr int kTokGlobal = E::kTokGlobal;
  constexpr int kTokPlayer = E::kTokPlayer;
  constexpr int kTokDiscardPile = E::kTokDiscardPile;
  constexpr int kTokEvent = E::kTokEvent;
  constexpr int kTokArchetype = E::kTokArchetype;
  constexpr int kRelPlayerBase = E::kRelPlayerBase;
  constexpr int kRelPileBase = E::kRelPileBase;
  constexpr int kRelEventBase = E::kRelEventBase;

  out->clear();
  if (perspective_player < 0 || perspective_player >= kNumPlayers) return;
  out->reserve(at(v2_mode ? SeaSaltFeatureEncoder::kExpectedTokens * SeaSaltFeatureEncoder::kTokenDim
                          : SeaSaltV1FeatureEncoder::kExpectedTokens * SeaSaltV1FeatureEncoder::kTokenDim));

  const auto& st = checked_cast<SeaSaltState>(masked_state);
  const auto& d = st.data;
  const bool has_salt = (d.extra_salt != 0);
  const bool has_pepper = (d.extra_pepper != 0);
  const float total_cards_f = static_cast<float>(active_num_cards(has_salt));
  const int me = perspective_player;
  const int opp = 1 - me;
  const auto* bt = dynamic_cast<const SeaSaltBeliefTracker*>(tracker);
  const SeaSaltBeliefMemory* mem = (bt != nullptr) ? &bt->memory() : nullptr;

  // Build viz-safe known hand arrays and public table counts (duo_tbl vs trio_tbl) per archetype.
  const std::string kHandCountsKey = "hand_counts";
  const std::string kBuriedCountsKey = "discard_buried_counts";
  const auto& hv = viz::viz_get(st, kHandCountsKey);
  const bool opp_vis = (hv.data[at((opp * kNumArchetypes + 0) * kNumPlayers + me)] != 0) &&
                       (d.hand_counts[at(opp)][0] >= 0);
  const auto& bv = viz::viz_get(st, kBuriedCountsKey);
  const std::array<bool, 2> buried_vis{
      (bv.data[at((0 * kNumArchetypes + 0) * kNumPlayers + me)] != 0) &&
          (d.discard_buried_counts[0][0] >= 0),
      (bv.data[at((1 * kNumArchetypes + 0) * kNumPlayers + me)] != 0) &&
          (d.discard_buried_counts[1][0] >= 0),
  };

  std::array<int, kNumArchetypes> opp_known_hand = effective_min_opp_hand(st, me, mem);
  std::array<int, kNumArchetypes> my_hand{}, unseen_pool{};
  for (int a = 0; a < kNumArchetypes; ++a) {
    unseen_pool[at(a)] = active_arch_copies(a, has_salt);
    if (!has_salt && is_extra_salt_arch(a)) {
      opp_known_hand[at(a)] = 0;
      continue;
    }
    my_hand[at(a)] = std::max(0, static_cast<int>(d.hand_counts[at(me)][at(a)]));
  }

  std::array<std::array<int, kNumArchetypes>, 2> duo_tbl{}, trio_tbl{}, tbl{};
  const auto& duos = all_duos();
  for (int seat = 0; seat < kNumPlayers; ++seat) {
    for (int i = 0; i < kNumDuos; ++i) {
      const int cnt = d.played_duo_counts[at(seat)][at(i)];
      if (cnt > 0) {
        duo_tbl[at(seat)][at(duos[at(i)].arch1)] += cnt;
        duo_tbl[at(seat)][at(duos[at(i)].arch2)] += cnt;
      }
    }
    for (int a = 0; a < kNumArchetypes; ++a) {
      trio_tbl[at(seat)][at(a)] =
          std::max(0, static_cast<int>(d.played_trio_card_counts[at(seat)][at(a)]));
      tbl[at(seat)][at(a)] = duo_tbl[at(seat)][at(a)] + trio_tbl[at(seat)][at(a)];
      unseen_pool[at(a)] -= tbl[at(seat)][at(a)];
    }
  }
  for (int pile = 0; pile < 2; ++pile) {
    if (d.discard_size[at(pile)] > 0 && d.discard_top[at(pile)] >= 0) {
      --unseen_pool[at(d.discard_top[at(pile)])];
    }
    if (buried_vis[at(pile)]) {
      for (int a = 0; a < kNumArchetypes; ++a) {
        unseen_pool[at(a)] -=
            std::max(0, static_cast<int>(d.discard_buried_counts[at(pile)][at(a)]));
      }
    }
  }
  if (d.current_player == me && d.phase == kPhaseDiscardDrawn &&
      d.private_pending_arch[at(me)] >= 0 && d.private_pending_arch[at(me)] < kNumArchetypes) {
    --unseen_pool[at(d.private_pending_arch[at(me)])];
  }
  if (d.has_shield[at(me)] && d.shield_arch[at(me)] >= 0 &&
      d.shield_arch[at(me)] < kNumArchetypes) {
    --unseen_pool[at(d.shield_arch[at(me)])];
  }
  bool opp_shield_known = false;
  if (v2_mode && d.has_shield[at(opp)] != 0) {
    static const std::string kShieldKey = "shield_arch";
    const auto& sv = viz::viz_get(st, kShieldKey);
    if (sv.data[at(opp * kNumPlayers + me)] != 0 && d.shield_arch[at(opp)] >= 0 &&
        d.shield_arch[at(opp)] < kNumArchetypes) {
      --unseen_pool[at(d.shield_arch[at(opp)])];
      opp_shield_known = true;
    }
  }
  for (int a = 0; a < kNumArchetypes; ++a) {
    unseen_pool[at(a)] -= my_hand[at(a)];
    unseen_pool[at(a)] -= std::max(0, static_cast<int>(d.drawn_counts[at(me)][at(a)]));
    if (opp_vis) {
      unseen_pool[at(a)] -= opp_known_hand[at(a)];
    } else {
      const int sub_k = std::min(std::max(0, unseen_pool[at(a)]), opp_known_hand[at(a)]);
      unseen_pool[at(a)] -= sub_k;
    }
    unseen_pool[at(a)] = std::max(0, unseen_pool[at(a)]);
  }
  std::array<float, kNumArchetypes> unseen_pool_f{};
  for (int a = 0; a < kNumArchetypes; ++a) {
    unseen_pool_f[at(a)] = static_cast<float>(unseen_pool[at(a)]);
  }
  if (v2_mode && d.has_shield[at(opp)] != 0 && !opp_shield_known) {
    float shell_sum = 0.0f;
    for (int s = 0; s < kNumShellArchs; ++s) {
      shell_sum += unseen_pool_f[at(kFirstShellArch + s)];
    }
    if (shell_sum > 1e-6f) {
      const float take = std::min(1.0f, shell_sum) / shell_sum;
      for (int s = 0; s < kNumShellArchs; ++s) {
        const int sa = kFirstShellArch + s;
        unseen_pool_f[at(sa)] = std::max(0.0f, unseen_pool_f[at(sa)] * (1.0f - take));
      }
    }
  }

  const SeaSaltAnalyticBeliefSummary belief =
      v2_mode ? compute_analytic_belief_summary(st, me, mem) : SeaSaltAnalyticBeliefSummary{};
  auto known_total_for = [&](int seat, const std::array<int, kNumArchetypes>& hand) {
    SeaSaltData sim = d;
    for (int a = 0; a < kNumArchetypes; ++a) {
      sim.hand_counts[at(seat)][at(a)] = static_cast<std::int8_t>(std::max(0, hand[at(a)]));
    }
    return compute_score_breakdown(sim, seat).total;
  };
  const GreedyDuoPlan duos_me = match_greedy_duos(d, me, my_hand);
  const GreedyDuoPlan duos_opp = match_greedy_duos(d, opp, opp_known_hand);
  std::array<RoundBudget, kNumPlayers> budgets{};
  {
    const int known_tot_me = known_total_for(me, my_hand);
    const int known_tot_opp = known_total_for(opp, opp_known_hand);
    budgets[at(me)] = compute_round_budget(d, me, known_tot_opp, duos_me);
    budgets[at(opp)] = compute_round_budget(d, opp, known_tot_me, duos_opp);
  }
  const PlayerPotential pot_me =
      analyze_potential(d, me, my_hand, true, true, duos_me, budgets[at(me)]);
  const PlayerPotential pot_opp =
      analyze_potential(d, opp, opp_known_hand, opp_vis, true, duos_opp, budgets[at(opp)]);

  // Precompute buried estimates and +1 copy marginal point / color-bonus deltas for me and opp.
  std::array<std::array<int, kNumArchetypes>, 2> buried_est{};
  for (int pile = 0; pile < 2; ++pile) {
    const int max_b = std::max(0, static_cast<int>(d.discard_size[at(pile)]) - 1);
    if (max_b <= 0) continue;
    for (int a = 0; a < kNumArchetypes; ++a) {
      if (buried_vis[at(pile)]) {
        buried_est[at(pile)][at(a)] =
            std::max(0, static_cast<int>(d.discard_buried_counts[at(pile)][at(a)]));
      } else if (bt != nullptr) {
        const int top_sub = (d.discard_size[at(pile)] > 0 && d.discard_top[at(pile)] == a) ? 1 : 0;
        buried_est[at(pile)][at(a)] = std::min(
            max_b,
            std::max(0, static_cast<int>(bt->memory().pile_seen_counts[at(pile)][at(a)]) - top_sub));
      }
    }
  }

  SeaSaltData sim_me = d;
  SeaSaltData sim_opp = d;
  for (int a = 0; a < kNumArchetypes; ++a) {
    sim_me.hand_counts[at(me)][at(a)] = static_cast<std::int8_t>(my_hand[at(a)]);
    sim_opp.hand_counts[at(opp)][at(a)] = static_cast<std::int8_t>(opp_known_hand[at(a)]);
  }
  std::array<int, kNumArchetypes> my_delta_pts{}, my_delta_cb{}, opp_delta_pts{}, opp_delta_cb{};
  for (int a = 0; a < kNumArchetypes; ++a) {
    if (!has_salt && is_extra_salt_arch(a)) continue;
    ++sim_me.hand_counts[at(me)][at(a)];
    const auto me_plus_bd = compute_score_breakdown(sim_me, me);
    --sim_me.hand_counts[at(me)][at(a)];
    my_delta_pts[at(a)] = me_plus_bd.total - pot_me.bd.total;
    my_delta_cb[at(a)] = (me_plus_bd.color_bonus - pot_me.bd.color_bonus) +
                         ((v2_mode && a != kMermaidArch) ? (me_plus_bd.mermaid - pot_me.bd.mermaid) : 0);

    ++sim_opp.hand_counts[at(opp)][at(a)];
    const auto opp_plus_bd = compute_score_breakdown(sim_opp, opp);
    --sim_opp.hand_counts[at(opp)][at(a)];
    opp_delta_pts[at(a)] = opp_plus_bd.total - pot_opp.bd.total;
    opp_delta_cb[at(a)] = (opp_plus_bd.color_bonus - pot_opp.bd.color_bonus) +
                          ((v2_mode && a != kMermaidArch) ? (opp_plus_bd.mermaid - pot_opp.bd.mermaid) : 0);
  }

  int best_drawn_arch = -1;
  if (d.phase == kPhaseKeepDrawn && d.current_player == me) {
    float best_drawn_score = -1e9f;
    for (int a = 0; a < kNumArchetypes; ++a) {
      if (!has_salt && is_extra_salt_arch(a)) continue;
      if (d.drawn_counts[at(me)][at(a)] <= 0) continue;
      const float sc = static_cast<float>(my_delta_pts[at(a)]) +
                       0.35f * static_cast<float>(my_delta_cb[at(a)]);
      if (sc > best_drawn_score) {
        best_drawn_score = sc;
        best_drawn_arch = a;
      }
    }
  }
  int best_crab_buried_arch = -1;
  if (d.phase == kPhaseCrabCard && d.current_player == me &&
      d.pending_pile >= 0 && d.pending_pile < 2) {
    const int cpile = d.pending_pile;
    float best_crab_score = -1e9f;
    for (int a = 0; a < kNumArchetypes; ++a) {
      if (!has_salt && is_extra_salt_arch(a)) continue;
      const bool in_pile =
          (d.discard_size[at(cpile)] > 0 && d.discard_top[at(cpile)] == a) ||
          (buried_est[at(cpile)][at(a)] > 0);
      if (!in_pile) continue;
      const float sc = static_cast<float>(my_delta_pts[at(a)]) +
                       0.35f * static_cast<float>(my_delta_cb[at(a)]);
      if (sc > best_crab_score) {
        best_crab_score = sc;
        best_crab_buried_arch = a;
      }
    }
  }
  const std::array<float, kNumArchetypes> w_acq_me =
      compute_acq_weights(d, me, me, budgets[at(me)], duos_me, unseen_pool_f, buried_est,
                          my_delta_pts, my_delta_cb, best_drawn_arch, best_crab_buried_arch);
  const std::array<float, kNumArchetypes> w_acq_opp =
      compute_acq_weights(d, opp, me, budgets[at(opp)], duos_opp, unseen_pool_f, buried_est,
                          opp_delta_pts, opp_delta_cb, best_drawn_arch, best_crab_buried_arch);

  const int proj_stop_me = d.scores[at(me)] + pot_me.bd.total;
  const int proj_stop_opp =
      d.scores[at(opp)] + static_cast<int>(std::lround(pot_opp.expected_total));
  int stop_trophy_winner = -1;
  bool stop_trophy_burned = false;
  if (has_pepper && d.table_event >= 1 && d.table_event <= kNumEvents) {
    if (proj_stop_me == proj_stop_opp) {
      stop_trophy_burned = true;
    } else if (kEvents[at(d.table_event)].award_high) {
      stop_trophy_winner = (proj_stop_me > proj_stop_opp) ? me : opp;
    } else {
      stop_trophy_winner = (proj_stop_me < proj_stop_opp) ? me : opp;
    }
  }
  int me_hand_crabs = 0;
  int me_hand_lobsters = 0;
  for (int a = 0; a < kNumArchetypes; ++a) {
    if (!has_salt && is_extra_salt_arch(a)) continue;
    if (kArchetypes[at(a)].kind == kKindCrab) me_hand_crabs += my_hand[at(a)];
    else if (has_salt && kArchetypes[at(a)].kind == kKindLobster) me_hand_lobsters += my_hand[at(a)];
  }
  const bool me_holds_crab_tutor =
      (me_hand_crabs >= 1) && ((me_hand_crabs + me_hand_lobsters) >= 2);

  // 1. Global token (entity=0, anchor=kAnchorGlobal).
  {
    float* t = push_token(*out, 0, kAnchorGlobal, kTokGlobal);
    float* f = t + kHeaderDim;
    if (d.phase >= 0 && d.phase <= kPhaseKeepEvent) f[d.phase] = 1.0f;
    if (d.pending_effect >= 0 && d.pending_effect <= 4) f[13 + d.pending_effect] = 1.0f;
    if (d.pending_end_action >= 0 && d.pending_end_action <= 4) f[18 + d.pending_end_action] = 1.0f;
    if (d.announcement >= 0 && d.announcement <= 4) f[23 + d.announcement] = 1.0f;
    f[28] = (d.current_player == me) ? 1.0f : 0.0f;
    f[29] = (d.turn_player == me) ? 1.0f : 0.0f;
    f[30] = (d.caller == me) ? 1.0f : ((d.caller == opp) ? -1.0f : 0.0f);
    f[31] = normf(static_cast<float>(d.ply), static_cast<float>(kMaxPlies));
    f[32] = normf(static_cast<float>(d.round), 12.0f);
    f[33] = normf(static_cast<float>(d.deck_size), total_cards_f);
    f[34] = has_pepper ? normf(static_cast<float>(d.event_deck_size), 12.0f) : 0.0f;
    f[35] = normf(static_cast<float>(d.scores[at(me)] - d.scores[at(opp)]), 40.0f);
    f[36] = normf(static_cast<float>(pot_me.bd.total) - pot_opp.expected_total, 20.0f);
    f[37] = normf(static_cast<float>(pot_me.bd.total + pot_me.bd.color_bonus) - pot_opp.upper_threat, 20.0f);
    f[38] = (d.scores[at(me)] + pot_me.bd.total >= kTargetScore) ? 1.0f : 0.0f;
    f[39] = (d.scores[at(me)] + pot_me.bd.total + pot_me.bd.color_bonus >= kTargetScore) ? 1.0f : 0.0f;
    f[40] = (pot_me.mermaid_gap == 0) ? 1.0f : 0.0f;
    f[41] = (d.pending_pile == 0) ? 1.0f : 0.0f;
    f[42] = (d.pending_pile == 1) ? 1.0f : 0.0f;
    f[43] = normf(static_cast<float>(d.pending_drawn_count), 5.0f);
    f[44] = ((d.pending_piles_mask & 1) != 0) ? 1.0f : 0.0f;
    f[45] = ((d.pending_piles_mask & 2) != 0) ? 1.0f : 0.0f;
    f[46] = normf(static_cast<float>(d.scores[at(me)] + pot_me.bd.total) -
                      (static_cast<float>(d.scores[at(opp)]) + pot_opp.expected_total),
                  40.0f);
    f[47] = has_pepper
                ? ((stop_trophy_winner == me) ? 1.0f : ((stop_trophy_winner == opp) ? -1.0f : 0.0f))
                : 0.0f;
    f[48] = (has_pepper && d.table_event >= 1 && d.table_event <= kNumEvents)
                ? (v2_mode ? (kEvents[at(d.table_event)].award_high ? 1.0f : -1.0f)
                           : (kEvents[at(d.table_event)].award_high ? -1.0f : 1.0f))
                : 0.0f;
    f[49] = static_cast<float>(pot_me.bd.color_bonus) /
            std::max(1.0f, static_cast<float>(pot_me.bd.total + pot_me.bd.color_bonus));
    f[50] = (d.deck_size <= 2) ? 1.0f : ((d.deck_size <= 4) ? 0.5f : 0.0f);
    f[51] = (static_cast<float>(d.scores[at(opp)]) + pot_opp.expected_total >=
             static_cast<float>(kTargetScore))
                ? 1.0f
                : 0.0f;
    f[52] = me_holds_crab_tutor ? 1.0f : 0.0f;
    const int te_rel = (has_pepper && d.table_event >= 1 && d.table_event <= kNumEvents)
                           ? (kRelEventBase + d.table_event - 1)
                           : 0;
    set_rel(t, 0, {kRelPlayerBase, kRelPlayerBase + 1, kRelPileBase, kRelPileBase + 1, te_rel});
  }

  // 2. Player tokens (me = entity 67, opp = entity 68).
  for (int p_rel = 0; p_rel < 2; ++p_rel) {
    const int seat = (p_rel == 0) ? me : opp;
    const PlayerPotential& pot = (p_rel == 0) ? pot_me : pot_opp;
    float* t = push_token(*out, 67 + p_rel, -1, kTokPlayer);
    float* f = t + kHeaderDim;
    f[0] = (p_rel == 0) ? 1.0f : 0.0f;
    f[1] = normf(static_cast<float>(d.scores[at(seat)]), 40.0f);
    f[2] = normf(static_cast<float>(d.last_round_scores[at(seat)]), 25.0f);
    f[3] = normf(static_cast<float>(d.hand_size[at(seat)]), 16.0f);
    f[4] = d.has_shield[at(seat)] ? 1.0f : 0.0f;
    f[5] = d.stunned[at(seat)] ? 1.0f : 0.0f;
    f[6] = d.revealed[at(seat)] ? 1.0f : 0.0f;
    f[7] = is_protected(d, seat) ? 1.0f : 0.0f;
    f[8] = normf(static_cast<float>(pot.bd.total), 20.0f);
    f[9] = normf(static_cast<float>(pot.bd.color_bonus), 10.0f);
    f[10] = normf(static_cast<float>(pot.bd.pairs), 10.0f);
    f[11] = normf(static_cast<float>(pot.bd.collection), 15.0f);
    f[12] = normf(static_cast<float>(pot.bd.seahorse), 6.0f);
    f[13] = normf(static_cast<float>(pot.bd.multiplier), 12.0f);
    f[14] = normf(static_cast<float>(pot.bd.mermaid), 12.0f);
    f[15] = normf(static_cast<float>(pot.unplayed_duos), 6.0f);
    f[16] = normf(static_cast<float>(pot.unplayed_trio_bonus), 6.0f);
    f[17] = normf(static_cast<float>(pot.best_collector_jump), 5.0f);
    f[18] = normf(static_cast<float>(pot.mermaids_held), 4.0f);
    f[19] = normf(static_cast<float>(pot.mermaid_gap), 4.0f);
    f[20] = normf(static_cast<float>(pot.threshold_pts), 10.0f);
    f[21] = normf(static_cast<float>(pot.threshold_gap), 10.0f);
    f[22] = (pot.threshold_gap == 0) ? 1.0f : 0.0f;
    f[23] = normf(static_cast<float>(pot.match_gap_stop), 40.0f);
    f[24] = normf(static_cast<float>(pot.match_gap_lc), 40.0f);
    f[25] = normf(pot.expected_total, 20.0f);
    f[26] = normf(pot.upper_threat, 25.0f);
    f[27] = normf(static_cast<float>(pot.unknown_hand_cards), 16.0f);
    f[28] = normf(static_cast<float>(d.played_trio_count[at(seat)]), 3.0f);
    if (bt != nullptr) {
      int pass_tot = 0;
      for (int c = 0; c < kNumColors; ++c) {
        const int net_c = static_cast<int>(bt->memory().take_color_counts[at(seat)][at(c)]) -
                          static_cast<int>(bt->memory().discard_color_counts[at(seat)][at(c)]);
        f[29 + c] = normf(static_cast<float>(net_c), 4.0f);
        pass_tot += static_cast<int>(bt->memory().pass_top_color_counts[at(seat)][at(c)]);
      }
      f[52] = normf(static_cast<float>(pass_tot), 8.0f);
    }

    const auto& seat_known = (p_rel == 0) ? my_hand : opp_known_hand;
    SeaSaltData pub_only = d;
    pub_only.hand_counts[at(seat)].fill(0);
    const int public_table_only_pts = compute_score_breakdown(pub_only, seat).total;
    f[40] = normf(static_cast<float>(public_table_only_pts), 20.0f);
    f[41] = normf(static_cast<float>(pot.bd.total - public_table_only_pts), 15.0f);

    std::array<int, kNumColors> seat_colors{};
    int known_mults = 0;
    for (int a = 0; a < kNumArchetypes; ++a) {
      const int cnt = tbl[at(seat)][at(a)] + seat_known[at(a)];
      seat_colors[at(kArchetypes[at(a)].color)] += cnt;
      if (kArchetypes[at(a)].kind / 10 == 4) known_mults += cnt;
    }
    std::array<int, kNumColors> sorted_cols = seat_colors;
    std::sort(sorted_cols.begin(), sorted_cols.end(), std::greater<int>());
    f[42] = normf(static_cast<float>(sorted_cols[1]), 10.0f);
    f[43] = normf(static_cast<float>(sorted_cols[2]), 10.0f);
    f[44] = normf(static_cast<float>(sorted_cols[3]), 10.0f);

    int top1_alive = 0;
    if (budgets[at(seat)].max_acq_left > 0 && sorted_cols[0] > 0) {
      for (int c = 0; c < kNumColors; ++c) {
        if (seat_colors[at(c)] == sorted_cols[0]) {
          int alive_c = 0;
          for (int a = 0; a < kNumArchetypes; ++a) {
            if (kArchetypes[at(a)].color == c) alive_c += unseen_pool[at(a)];
          }
          top1_alive = std::max(top1_alive, alive_c);
        }
      }
    }
    f[45] = normf(static_cast<float>(top1_alive), 10.0f);

    int acc_disc_merm = 0;
    for (int pile = 0; pile < 2; ++pile) {
      if (d.discard_size[at(pile)] > 0 && d.discard_top[at(pile)] == kMermaidArch) ++acc_disc_merm;
      if (buried_vis[at(pile)]) {
        acc_disc_merm +=
            std::max(0, static_cast<int>(d.discard_buried_counts[at(pile)][kMermaidArch]));
      }
    }
    const int drawn_merm = (seat == me && d.drawn_counts[at(me)][kMermaidArch] > 0) ? 1 : 0;
    const int max_reach_merm =
        std::min(4, pot.mermaids_held + unseen_pool[kMermaidArch] + acc_disc_merm + drawn_merm);
    f[46] = normf(static_cast<float>(max_reach_merm), 4.0f);
    f[47] = (max_reach_merm >= mermaids_to_win(d, seat)) ? 1.0f : 0.0f;

    const int other = 1 - seat;
    const auto& other_known = (other == me) ? my_hand : opp_known_hand;
    int live_swim = 0;
    int live_pred = 0;
    for (int a = 0; a < kNumArchetypes; ++a) {
      if (!has_salt && is_extra_salt_arch(a)) continue;
      const int k = kArchetypes[at(a)].kind;
      if (k != kKindSwimmer && k != kKindShark && !(has_salt && k == kKindJellyfish)) continue;
      int avail = other_known[at(a)] + unseen_pool[at(a)];
      if (other == me) avail += std::max(0, static_cast<int>(d.drawn_counts[at(me)][at(a)]));
      for (int pile = 0; pile < 2; ++pile) {
        if (d.discard_size[at(pile)] > 0 && d.discard_top[at(pile)] == a) ++avail;
        if (buried_vis[at(pile)]) {
          avail += std::max(0, static_cast<int>(d.discard_buried_counts[at(pile)][at(a)]));
        }
      }
      if (k == kKindSwimmer) live_swim += avail;
      else live_pred += avail;
    }
    const bool live_attack =
        (budgets[at(other)].max_plays_left > 0) &&
        ((live_swim >= 1 && live_pred >= 1) ||
         (has_pepper && player_has_event(d, other, kEventWaterRodeo) && live_swim >= 2));
    f[48] = (!is_protected(d, seat) && d.hand_size[at(seat)] > 0 && live_attack) ? 1.0f : 0.0f;
    f[49] = normf(static_cast<float>(total_played_duos(d, seat)), 6.0f);
    f[50] = normf(static_cast<float>(known_mults), 5.0f);
    f[51] = (has_salt && (tbl[at(seat)][kSeahorseArch] + seat_known[kSeahorseArch]) > 0) ? 1.0f : 0.0f;
    const int pev = has_pepper ? d.player_event[at(seat)] : 0;
    const int pev_rel = (pev >= 1 && pev <= kNumEvents) ? (kRelEventBase + pev - 1) : 0;
    const int tev_rel = (has_pepper && d.table_event >= 1 && d.table_event <= kNumEvents)
                            ? (kRelEventBase + d.table_event - 1)
                            : 0;
    set_rel(t, kRelPlayerBase + p_rel, {pev_rel, tev_rel});
  }

  // 3. DiscardPile tokens (pile 0, 1 -> entity 69..70, anchor kAnchorPileBase + pile).
  const bool same_top_color = (d.discard_size[0] > 0 && d.discard_size[1] > 0 &&
                               d.discard_top[0] >= 0 && d.discard_top[1] >= 0 &&
                               kArchetypes[at(d.discard_top[0])].color ==
                                   kArchetypes[at(d.discard_top[1])].color);
  for (int pile = 0; pile < 2; ++pile) {
    float* t = push_token(*out, 69 + pile, kAnchorPileBase + pile, kTokDiscardPile);
    float* f = t + kHeaderDim;
    const int top_a = (d.discard_size[at(pile)] > 0) ? d.discard_top[at(pile)] : -1;
    f[0] = static_cast<float>(pile);
    f[1] = normf(static_cast<float>(d.discard_size[at(pile)]), 0.5f * total_cards_f);
    f[2] = (d.discard_size[at(pile)] == 0) ? 1.0f : 0.0f;
    f[3] = same_top_color ? 1.0f : 0.0f;
    f[4] = (d.pending_pile == pile) ? 1.0f : 0.0f;
    f[5] = ((d.pending_piles_mask & (1 << pile)) != 0) ? 1.0f : 0.0f;
    f[6] = buried_vis[at(pile)] ? 1.0f : 0.0f;
    int top_kind_rel = 0;
    if (top_a >= 0 && top_a < kNumArchetypes) {
      top_kind_rel = kind_to_rel_id(kArchetypes[at(top_a)].kind);
      if (top_kind_rel >= 1 && top_kind_rel <= 19) f[6 + top_kind_rel] = 1.0f;
      f[26 + kArchetypes[at(top_a)].color] = 1.0f;
      if (budgets[at(me)].max_acq_left > 0) {
        f[37] = normf(static_cast<float>(my_delta_pts[at(top_a)]), 6.0f);
        f[38] = normf(static_cast<float>(my_delta_cb[at(top_a)]), 2.0f);
      }
      if (budgets[at(opp)].max_acq_left > 0) {
        f[39] = normf(static_cast<float>(opp_delta_pts[at(top_a)]), 6.0f);
        f[40] = normf(static_cast<float>(opp_delta_cb[at(top_a)]), 2.0f);
      }
    }
    const int other_pile = 1 - pile;
    const int pend_a = d.private_pending_arch[at(me)];
    if (d.current_player == me && d.phase == kPhaseDiscardDrawn &&
        pend_a >= 0 && pend_a < kNumArchetypes) {
      if (d.discard_size[at(other_pile)] > 0 && d.discard_top[at(other_pile)] >= 0 &&
          kArchetypes[at(pend_a)].color == kArchetypes[at(d.discard_top[at(other_pile)])].color) {
        f[41] = 1.0f;
      }
      if (has_pepper && player_has_event(d, me, kEventDolphins) &&
          is_collector_for_dolphins(pend_a) && d.deck_size > 0) {
        f[42] = 1.0f;
      }
    }
    int buried_tot = 0;
    int best_b_me = 0;
    int best_b_opp = 0;
    for (int a = 0; a < kNumArchetypes; ++a) {
      if (!has_salt && is_extra_salt_arch(a)) continue;
      const int be = buried_est[at(pile)][at(a)];
      if (be > 0) {
        buried_tot += be;
        best_b_me = std::max(best_b_me, my_delta_pts[at(a)]);
        best_b_opp = std::max(best_b_opp, opp_delta_pts[at(a)]);
      }
    }
    f[43] = normf(static_cast<float>(buried_tot), 10.0f);
    f[44] = (budgets[at(me)].max_acq_left > 0) ? normf(static_cast<float>(best_b_me), 6.0f) : 0.0f;
    f[45] = (budgets[at(opp)].max_acq_left > 0) ? normf(static_cast<float>(best_b_opp), 6.0f) : 0.0f;
    f[46] = normf(static_cast<float>(buried_est[at(pile)][kMermaidArch]), 4.0f);
    f[47] = has_salt ? 1.0f : 0.0f;
    f[48] = has_pepper ? 1.0f : 0.0f;
    if (v2_mode) {
      const int second_a =
          (mem != nullptr && d.discard_size[at(pile)] >= 2) ? mem->second_from_top(pile) : -1;
      if (second_a >= 0 && second_a < kNumArchetypes) {
        f[49] = 1.0f;
        f[50] = (budgets[at(opp)].max_acq_left > 0)
                    ? normf(static_cast<float>(opp_delta_pts[at(second_a)]), 6.0f)
                    : 0.0f;
        f[51] = (budgets[at(me)].max_acq_left > 0)
                    ? normf(static_cast<float>(my_delta_pts[at(second_a)]), 6.0f)
                    : 0.0f;
      }
      if (d.current_player == me && d.phase == kPhaseDiscardDrawn &&
          pend_a >= 0 && pend_a < kNumArchetypes) {
        const int top_opp = (top_a >= 0) ? opp_delta_pts[at(top_a)] : 0;
        f[52] = normf(static_cast<float>(top_opp - opp_delta_pts[at(pend_a)]), 6.0f);
      }
    }
    set_rel(t, kRelPileBase + pile,
            {top_kind_rel, same_top_color ? (kRelPileBase + (1 - pile)) : 0});
  }

  // 4. Event tokens (ev 1..12 -> entity 55..66, anchor kAnchorEventBase + ev - 1).
  for (int ev = 1; ev <= kNumEvents; ++ev) {
    float* t = push_token(*out, 54 + ev, kAnchorEventBase + (ev - 1), kTokEvent);
    float* f = t + kHeaderDim;
    const int rel_key = kRelEventBase + (ev - 1);
    f[23] = has_pepper ? 1.0f : 0.0f;
    f[24] = has_salt ? 1.0f : 0.0f;
    f[25] = (d.bga_rules != 0) ? 1.0f : 0.0f;
    if (!has_pepper) {
      set_rel(t, rel_key, {});
      continue;
    }
    const bool is_table = (d.table_event == ev);
    const bool my_ev = (d.player_event[at(me)] == ev);
    const bool opp_ev = (d.player_event[at(opp)] == ev);
    const bool active_me = is_table || my_ev;
    const bool active_opp = is_table || opp_ev;
    f[ev - 1] = 1.0f;
    f[12] = is_table ? 1.0f : 0.0f;
    f[13] = my_ev ? 1.0f : 0.0f;
    f[14] = opp_ev ? 1.0f : 0.0f;
    f[15] = active_me ? 1.0f : 0.0f;
    f[16] = active_opp ? 1.0f : 0.0f;
    f[17] = ((d.event_discard_mask & (1 << (ev - 1))) != 0) ? 1.0f : 0.0f;
    f[18] = kEvents[at(ev)].award_high ? 1.0f : -1.0f;
    f[19] = (d.phase == kPhaseKeepEvent && (is_table || my_ev)) ? 1.0f : 0.0f;
    f[20] = (is_table && stop_trophy_winner == me) ? 1.0f : 0.0f;
    f[21] = (is_table && stop_trophy_winner == opp) ? 1.0f : 0.0f;
    f[22] = (is_table && stop_trophy_burned) ? 1.0f : 0.0f;

    if (active_me || active_opp) {
      const int p0 = active_me ? kRelPlayerBase : 0;
      const int p1 = active_opp ? (kRelPlayerBase + 1) : 0;
      switch (ev) {
        case kEventHermitCrab: set_rel(t, rel_key, {2, kRelPileBase, kRelPileBase + 1, p0, p1}); break;
        case kEventSunfish: set_rel(t, rel_key, {4, p0, p1}); break;
        case kEventWaterRodeo: set_rel(t, rel_key, {5, 6, p0, p1}); break;
        case kEventDanceShells: set_rel(t, rel_key, {9, has_salt ? 19 : 0, p0, p1}); break;
        case kEventKraken: set_rel(t, rel_key, {10, has_salt ? 19 : 0, p0, p1}); break;
        case kEventTornado:
        case kEventDanceMermaids: set_rel(t, rel_key, {1, p0, p1}); break;
        case kEventTreasureChest:
        case kEventDiodonFish: set_rel(t, rel_key, {p0, p1}); break;
        case kEventAngelfish: set_rel(t, rel_key, {kRelPileBase, kRelPileBase + 1, p0, p1}); break;
        case kEventDolphins: set_rel(t, rel_key, {9, 10, 11, 12, has_salt ? 19 : 0, p0 ? p0 : p1}); break;
        case kEventCoralReef: set_rel(t, rel_key, {9, p0, p1}); break;
        default: set_rel(t, rel_key, {p0, p1}); break;
      }
    } else {
      set_rel(t, rel_key, {});
    }
  }

  // 5. CardArchetype tokens (arch 0..53 -> entity 1..54, anchor kAnchorArchBase + arch).
  const bool any_water_rodeo =
      has_pepper && (player_has_event(d, me, kEventWaterRodeo) || player_has_event(d, opp, kEventWaterRodeo));
  const bool me_water_rodeo = has_pepper && player_has_event(d, me, kEventWaterRodeo);
  auto has_duo_partner_in_hand = [&](int a, int min_self_cnt) {
    for (int b = 0; b < kNumArchetypes; ++b) {
      if (!has_salt && is_extra_salt_arch(b)) continue;
      if (my_hand[at(b)] < (b == a ? min_self_cnt : 1)) continue;
      const int did = find_duo_id(a, b);
      if (did >= 0 && (!duos[at(did)].requires_water_rodeo || me_water_rodeo)) return true;
    }
    return false;
  };
  bool my_hand_has_legal_duo = false;
  if (v2_mode) {
    for (int a = 0; a < kNumArchetypes && !my_hand_has_legal_duo; ++a) {
      if ((has_salt || !is_extra_salt_arch(a)) && my_hand[at(a)] > 0 && has_duo_partner_in_hand(a, 2)) {
        my_hand_has_legal_duo = true;
      }
    }
  }
  std::array<bool, kNumArchetypes> in_play_plan{};
  std::array<int, kNumStarfishArchs> sf_unscored_cnt{};
  std::array<float, kNumArchetypes> tier2_acq_me{}, tier2_acq_opp{};
  if (v2_mode) {
    if (budgets[at(me)].max_plays_left > 0) {
      for (int a = 0; a < kNumArchetypes; ++a) {
        if (duos_me.used_arch_count[at(a)] > 0) in_play_plan[at(a)] = true;
      }
      int skip_sf = 0;
      if (d.bga_rules != 0) {
        int hand_non_rodeo_duos = 0;
        for (int a = 0; a < kNumArchetypes; ++a) hand_non_rodeo_duos += duos_me.used_arch_count[at(a)];
        hand_non_rodeo_duos = (hand_non_rodeo_duos / 2) - duos_me.rodeo;
        skip_sf = std::min(pot_me.eff_starfish_trios, hand_non_rodeo_duos);
      }
      for (int s = 0; s < kNumStarfishArchs; ++s) {
        const int cnt = pot_me.starfish_arch_realizable[at(s)];
        if (cnt <= 0) continue;
        in_play_plan[at(kFirstStarfishArch + s)] = true;
        const int sub = std::min(cnt, skip_sf);
        sf_unscored_cnt[at(s)] = cnt - sub;
        skip_sf -= sub;
      }
      if (has_pepper && !d.has_shield[at(me)] && player_has_event(d, me, kEventCoralReef)) {
        for (int s = 0; s < kNumShellArchs; ++s) {
          if (my_hand[at(kFirstShellArch + s)] > 0) {
            in_play_plan[at(kFirstShellArch + s)] = true;
            break;
          }
        }
      }
    }
    tier2_acq_me = compute_tier2_acq_plan(
        d, me, me, budgets[at(me)], duos_me, unseen_pool_f, buried_est,
        my_delta_pts, my_delta_cb, best_drawn_arch, best_crab_buried_arch);
    tier2_acq_opp = compute_tier2_acq_plan(
        d, opp, me, budgets[at(opp)], duos_opp, unseen_pool_f, buried_est,
        opp_delta_pts, opp_delta_cb, best_drawn_arch, best_crab_buried_arch);
  }

  for (int a = 0; a < kNumArchetypes; ++a) {
    float* t = push_token(*out, 1 + a, kAnchorArchBase + a, kTokArchetype);
    if (!has_salt && is_extra_salt_arch(a)) {
      set_rel(t, 0, {});
      continue;
    }
    float* f = t + kHeaderDim;
    const auto& info = kArchetypes[at(a)];
    const int k_rel = kind_to_rel_id(info.kind);
    const int k_idx = k_rel - 1;
    if (k_rel >= 1 && k_rel <= 19) f[k_idx] = 1.0f;
    f[19 + info.color] = 1.0f;
    f[30] = normf(static_cast<float>(active_arch_copies(a, has_salt)), 4.0f);
    f[31] = normf(static_cast<float>(my_hand[at(a)]), 4.0f);
    f[32] = normf(static_cast<float>(std::max(0, static_cast<int>(d.drawn_counts[at(me)][at(a)]))), 4.0f);
    f[33] = normf(static_cast<float>(opp_known_hand[at(a)]), 4.0f);
    if (!v2_mode) {
      f[34] = opp_vis ? 1.0f : 0.0f;
    } else {
      bool can_now = false;
      if (d.current_player == me && !d.terminal) {
        if (d.phase == kPhaseDraw || d.phase == kPhaseAngelfish) {
          can_now = (d.discard_size[0] > 0 && d.discard_top[0] == a) ||
                    (d.discard_size[1] > 0 && d.discard_top[1] == a);
        } else if (d.phase == kPhaseKeepDrawn) {
          can_now = (d.drawn_counts[at(me)][at(a)] > 0);
        } else if (d.phase == kPhaseDiscardDrawn) {
          can_now = (d.private_pending_arch[at(me)] == a);
        } else if (d.phase == kPhasePlay) {
          can_now = (my_hand[at(a)] > 0) &&
                    (has_duo_partner_in_hand(a, 2) ||
                     (has_salt && info.kind == kKindStarfish && my_hand_has_legal_duo) ||
                     (has_pepper && info.kind == kKindShell &&
                      player_has_event(d, me, kEventCoralReef) && !d.has_shield[at(me)]));
        } else if (d.phase == kPhaseTrioDuo) {
          can_now = (my_hand[at(a)] > 0) && has_duo_partner_in_hand(a, 2);
        } else if (d.phase == kPhaseCrabCard && d.pending_pile >= 0 && d.pending_pile < 2) {
          can_now = (buried_vis[at(d.pending_pile)] &&
                     d.discard_buried_counts[at(d.pending_pile)][at(a)] > 0) ||
                    (d.discard_size[at(d.pending_pile)] > 0 &&
                     d.discard_top[at(d.pending_pile)] == a);
        } else if (d.phase == kPhaseSwapTake) {
          can_now = opp_vis && (d.hand_counts[at(opp)][at(a)] > 0);
        } else if (d.phase == kPhaseSwapGive) {
          can_now = (my_hand[at(a)] > 0);
        }
      }
      f[34] = can_now ? 1.0f : 0.0f;
    }
    f[35] = normf(static_cast<float>(duo_tbl[at(me)][at(a)]), 4.0f);
    f[36] = normf(static_cast<float>(duo_tbl[at(opp)][at(a)]), 4.0f);
    f[37] = normf(v2_mode ? unseen_pool_f[at(a)] : static_cast<float>(unseen_pool[at(a)]), 4.0f);
    f[38] = (d.discard_size[0] > 0 && d.discard_top[0] == a) ? 1.0f : 0.0f;
    f[39] = (d.discard_size[1] > 0 && d.discard_top[1] == a) ? 1.0f : 0.0f;
    f[40] = normf(static_cast<float>(buried_est[0][at(a)]), 4.0f);
    f[41] = normf(static_cast<float>(buried_est[1][at(a)]), 4.0f);
    f[42] = (d.private_pending_arch[at(me)] == a) ? 1.0f : 0.0f;
    f[43] = (d.has_shield[at(me)] && d.shield_arch[at(me)] == a) ? 1.0f : 0.0f;
    f[44] = !v2_mode ? ((has_pepper && is_collector_for_dolphins(a)) ? 1.0f : 0.0f)
                     : ((my_delta_pts[at(a)] > 0 || my_delta_cb[at(a)] > 0 ||
                         has_duo_partner_in_hand(a, 1) ||
                         (has_salt && info.kind == kKindStarfish && my_hand_has_legal_duo) ||
                         (has_pepper && is_collector_for_dolphins(a) &&
                          player_has_event(d, me, kEventDolphins)))
                            ? 1.0f
                            : 0.0f);
    f[47] = normf(static_cast<float>(trio_tbl[at(me)][at(a)]), 4.0f);
    f[48] = normf(static_cast<float>(trio_tbl[at(opp)][at(a)]), 4.0f);
    if (!v2_mode) {
      const bool dead_starfish =
          (a >= kFirstStarfishArch && a < kFirstStarfishArch + kNumStarfishArchs) &&
          (my_hand[at(a)] > 0 || d.private_pending_arch[at(me)] == a) &&
          (pot_me.starfish_arch_realizable[at(a - kFirstStarfishArch)] == 0);
      const float w_me = dead_starfish ? 0.0f : w_acq_me[at(a)];
      const float w_opp = w_acq_opp[at(a)];
      f[45] = w_me * normf(static_cast<float>(my_delta_pts[at(a)]), 6.0f);
      f[46] = w_me * normf(static_cast<float>(my_delta_cb[at(a)]), 2.0f);
      f[49] = w_opp * normf(static_cast<float>(opp_delta_pts[at(a)]), 6.0f);
      f[50] = w_opp * normf(static_cast<float>(opp_delta_cb[at(a)]), 2.0f);
      if (bt != nullptr && k_idx >= 0 && k_idx < kNumCardKinds) {
        f[51] = normf(static_cast<float>(bt->memory().discard_kind_counts[at(opp)][at(k_idx)]), 3.0f);
        f[52] = normf(static_cast<float>(bt->memory().pass_top_kind_counts[at(opp)][at(k_idx)]), 4.0f);
      }
    } else {
      const bool in_acq_me = (tier2_acq_me[at(a)] > 0.0f);
      const bool in_plan = in_play_plan[at(a)] || in_acq_me;
      f[51] = in_plan ? 1.0f : 0.0f;
      if (in_acq_me) {
        f[45] = normf(tier2_acq_me[at(a)] * static_cast<float>(my_delta_pts[at(a)]), 5.0f);
        f[46] = normf(tier2_acq_me[at(a)] * static_cast<float>(my_delta_cb[at(a)]), 2.0f);
      } else if (in_play_plan[at(a)]) {
        float play_pts = 0.0f;
        if (has_salt && a >= kFirstStarfishArch && a < kFirstStarfishArch + kNumStarfishArchs) {
          play_pts += 2.0f * static_cast<float>(sf_unscored_cnt[at(a - kFirstStarfishArch)]);
        }
        if (d.bga_rules != 0 && duos_me.rodeo_arch_count[at(a)] > 0) {
          play_pts += 0.5f * static_cast<float>(duos_me.rodeo_arch_count[at(a)]);
        }
        f[45] = normf(play_pts, 5.0f);
        f[46] = 0.0f;
      } else {
        f[45] = 0.0f;
        f[46] = 0.0f;
      }
      if (tier2_acq_opp[at(a)] > 0.0f) {
        f[49] = normf(tier2_acq_opp[at(a)] * static_cast<float>(opp_delta_pts[at(a)]), 5.0f);
        f[50] = normf(tier2_acq_opp[at(a)] * static_cast<float>(opp_delta_cb[at(a)]), 2.0f);
      } else {
        f[49] = 0.0f;
        f[50] = 0.0f;
      }
      if (bt != nullptr && k_idx >= 0 && k_idx < kNumCardKinds) {
        f[52] = normf(static_cast<float>(bt->memory().pass_top_kind_counts[at(opp)][at(k_idx)]), 4.0f);
      }
    }

    const int col_rel = v2_mode ? (E::kRelColorBase + info.color) : 0;
    switch (info.kind) {
      case kKindMermaid: set_rel(t, k_rel, {col_rel}); break;
      case kKindCrab: set_rel(t, k_rel, {2, has_salt ? 8 : 0, has_salt ? 17 : 0, col_rel}); break;
      case kKindBoat: set_rel(t, k_rel, {3, 13, col_rel}); break;
      case kKindFish: set_rel(t, k_rel, {4, 14, col_rel}); break;
      case kKindSwimmer: set_rel(t, k_rel, {6, has_salt ? 7 : 0, any_water_rodeo ? 5 : 0, col_rel}); break;
      case kKindShark: set_rel(t, k_rel, {5, any_water_rodeo ? 6 : 0, col_rel}); break;
      case kKindJellyfish: set_rel(t, k_rel, {5, col_rel}); break;
      case kKindLobster: set_rel(t, k_rel, {2, 17, col_rel}); break;
      case kKindShell: set_rel(t, k_rel, {has_salt ? 19 : 0, col_rel}); break;
      case kKindOctopus: set_rel(t, k_rel, {has_salt ? 19 : 0, col_rel}); break;
      case kKindPenguin: set_rel(t, k_rel, {15, has_salt ? 19 : 0, col_rel}); break;
      case kKindSailor: set_rel(t, k_rel, {16, has_salt ? 19 : 0, col_rel}); break;
      case kKindLighthouse: set_rel(t, k_rel, {3, col_rel}); break;
      case kKindShoalFish: set_rel(t, k_rel, {4, col_rel}); break;
      case kKindPenguinColony: set_rel(t, k_rel, {11, col_rel}); break;
      case kKindCaptain: set_rel(t, k_rel, {12, col_rel}); break;
      case kKindCastCrabs: set_rel(t, k_rel, {2, 8, col_rel}); break;
      case kKindStarfish: set_rel(t, k_rel, {2, 3, 4, 5, 6, 7}); break;
      case kKindSeahorse: set_rel(t, k_rel, {9, 10, 11, 12, col_rel}); break;
      default: set_rel(t, k_rel, {col_rel}); break;
    }
  }

  if (!v2_mode) return;

  // 6. Color tokens (colors 0..10 -> entity 71..81, rel_key 36..46).
  std::array<int, kNumColors> col_active{}, col_my_hand{}, col_my_tot{}, col_opp_known{};
  std::array<float, kNumColors> col_unseen{}, col_deck_exp{}, col_buried{};
  for (int a = 0; a < kNumArchetypes; ++a) {
    if (!has_salt && is_extra_salt_arch(a)) continue;
    const int c = kArchetypes[at(a)].color;
    col_active[at(c)] += active_arch_copies(a, has_salt);
    col_my_hand[at(c)] += my_hand[at(a)];
    col_my_tot[at(c)] += my_hand[at(a)] + tbl[at(me)][at(a)];
    col_opp_known[at(c)] += opp_known_hand[at(a)] + tbl[at(opp)][at(a)];
    col_unseen[at(c)] += unseen_pool_f[at(a)];
    col_deck_exp[at(c)] += belief.deck_expected_arch[at(a)];
    col_buried[at(c)] += static_cast<float>(buried_est[0][at(a)] + buried_est[1][at(a)]);
  }
  auto my_sorted_col = col_my_tot;
  auto opp_sorted_col = col_opp_known;
  std::sort(my_sorted_col.begin(), my_sorted_col.end(), std::greater<int>());
  std::sort(opp_sorted_col.begin(), opp_sorted_col.end(), std::greater<int>());
  const int top0_col = (d.discard_size[0] > 0 && d.discard_top[0] >= 0) ? kArchetypes[at(d.discard_top[0])].color : -1;
  const int top1_col = (d.discard_size[1] > 0 && d.discard_top[1] >= 0) ? kArchetypes[at(d.discard_top[1])].color : -1;
  const int sec0_a = (mem != nullptr && d.discard_size[0] >= 2) ? mem->second_from_top(0) : -1;
  const int sec1_a = (mem != nullptr && d.discard_size[1] >= 2) ? mem->second_from_top(1) : -1;
  const int sec0_col = (sec0_a >= 0 && sec0_a < kNumArchetypes) ? kArchetypes[at(sec0_a)].color : -1;
  const int sec1_col = (sec1_a >= 0 && sec1_a < kNumArchetypes) ? kArchetypes[at(sec1_a)].color : -1;
  const bool me_no_tornado = !has_pepper || !player_has_event(d, me, kEventTornado);
  const int my_merms = std::min(kNumColors, pot_me.mermaids_held);
  const int pend_col = (d.current_player == me && d.phase == kPhaseDiscardDrawn &&
                        d.private_pending_arch[at(me)] >= 0 && d.private_pending_arch[at(me)] < kNumArchetypes)
                           ? kArchetypes[at(d.private_pending_arch[at(me)])].color
                           : -1;
  std::array<float, kNumColors> col_reachable{};
  if (budgets[at(me)].max_acq_left > 0) {
    if (d.phase == kPhaseKeepDrawn && d.current_player == me && budgets[at(me)].max_acq_left == 1) {
      if (best_drawn_arch >= 0 && best_drawn_arch < kNumArchetypes) {
        col_reachable[at(kArchetypes[at(best_drawn_arch)].color)] = 1.0f;
      }
    } else if (d.phase == kPhaseCrabCard && d.current_player == me &&
               budgets[at(me)].max_acq_left == 1) {
      if (best_crab_buried_arch >= 0 && best_crab_buried_arch < kNumArchetypes) {
        col_reachable[at(kArchetypes[at(best_crab_buried_arch)].color)] = 1.0f;
      }
    } else {
      for (int c = 0; c < kNumColors; ++c) {
        col_reachable[at(c)] = col_unseen[at(c)] + (top0_col == c ? 1.0f : 0.0f) +
                               (top1_col == c ? 1.0f : 0.0f) +
                               (duos_me.eff_crab > 0 ? col_buried[at(c)] : 0.0f);
      }
      if (d.phase == kPhaseKeepDrawn && d.current_player == me &&
          best_drawn_arch >= 0 && best_drawn_arch < kNumArchetypes) {
        col_reachable[at(kArchetypes[at(best_drawn_arch)].color)] += 1.0f;
      }
    }
  }
  std::array<bool, kNumColors> adv_cb{}, adv_merm{}, in_color_plan{};
  for (int c = 0; c < kNumColors; ++c) {
    const float pool_avail =
        col_unseen[at(c)] + (top0_col == c ? 1.0f : 0.0f) + (top1_col == c ? 1.0f : 0.0f);
    if (pool_avail > 1e-6f) {
      if (col_my_tot[at(c)] == my_sorted_col[0]) {
        adv_cb[at(c)] = true;
      }
      if (me_no_tornado && my_merms > 0) {
        auto tmp_col = col_my_tot;
        ++tmp_col[at(c)];
        std::sort(tmp_col.begin(), tmp_col.end(), std::greater<int>());
        int new_merm = 0;
        for (int i = 0; i < my_merms; ++i) new_merm += tmp_col[at(i)];
        if (new_merm > pot_me.bd.mermaid) {
          adv_merm[at(c)] = true;
        }
      }
    }
  }
  if (budgets[at(me)].max_acq_left > 0) {
    int best_c = -1;
    float best_c_sc = -1e9f;
    for (int c = 0; c < kNumColors; ++c) {
      if (!(adv_cb[at(c)] || adv_merm[at(c)]) || col_reachable[at(c)] <= 1e-6f) continue;
      const float sc = 2.0f * ((adv_cb[at(c)] ? 1.0f : 0.0f) + (adv_merm[at(c)] ? 1.0f : 0.0f)) +
                       col_reachable[at(c)];
      if (sc > best_c_sc) {
        best_c_sc = sc;
        best_c = c;
      }
    }
    if (best_c >= 0) in_color_plan[at(best_c)] = true;
  }

  for (int c = 0; c < kNumColors; ++c) {
    float* t = push_token(*out, 71 + c, -1, E::kTokColor);
    float* f = t + kHeaderDim;
    f[c] = 1.0f;
    f[11] = normf(static_cast<float>(col_active[at(c)]), 14.0f);
    f[12] = normf(static_cast<float>(col_my_tot[at(c)]), 12.0f);
    f[13] = normf(static_cast<float>(col_my_hand[at(c)]), 10.0f);
    f[14] = normf(static_cast<float>(col_opp_known[at(c)]), 12.0f);
    f[15] = normf(belief.opp_expected_color[at(c)], 12.0f);
    f[16] = normf(col_unseen[at(c)], 12.0f);
    f[17] = normf(col_deck_exp[at(c)], 12.0f);
    f[18] = normf(col_buried[at(c)], 8.0f);
    f[19] = (top0_col == c) ? 1.0f : 0.0f;
    f[20] = (top1_col == c) ? 1.0f : 0.0f;
    f[21] = (sec0_col == c) ? 1.0f : 0.0f;
    f[22] = (sec1_col == c) ? 1.0f : 0.0f;
    for (int r = 0; r < 4; ++r) {
      f[23 + r] = (col_my_tot[at(c)] > 0 && col_my_tot[at(c)] == my_sorted_col[at(r)]) ? 1.0f : 0.0f;
      f[27 + r] = (col_opp_known[at(c)] > 0 && col_opp_known[at(c)] == opp_sorted_col[at(r)]) ? 1.0f : 0.0f;
    }
    f[31] = (in_color_plan[at(c)] && adv_cb[at(c)]) ? 1.0f : 0.0f;
    f[32] = (in_color_plan[at(c)] && adv_merm[at(c)]) ? 1.0f : 0.0f;
    if (mem != nullptr) {
      f[33] = normf(static_cast<float>(mem->take_color_counts[at(opp)][at(c)]), 4.0f);
      f[34] = normf(static_cast<float>(mem->discard_color_counts[at(opp)][at(c)]), 4.0f);
      f[35] = normf(static_cast<float>(mem->pass_top_color_counts[at(opp)][at(c)]), 4.0f);
      f[36] = normf(static_cast<float>(mem->take_color_counts[at(me)][at(c)]), 4.0f);
      f[37] = normf(static_cast<float>(mem->discard_color_counts[at(me)][at(c)]), 4.0f);
      f[38] = normf(static_cast<float>(mem->pass_top_color_counts[at(me)][at(c)]), 4.0f);
    }
    f[39] = has_salt ? 1.0f : 0.0f;
    f[40] = has_pepper ? 1.0f : 0.0f;
    f[41] = (pend_col == c) ? 1.0f : 0.0f;
    int drawn_c = 0;
    for (int a = 0; a < kNumArchetypes; ++a) {
      if (kArchetypes[at(a)].color == c) drawn_c += std::max(0, static_cast<int>(d.drawn_counts[at(me)][at(a)]));
    }
    f[42] = normf(static_cast<float>(drawn_c), 4.0f);
    f[43] = adv_cb[at(c)] ? 1.0f : 0.0f;
    f[44] = adv_merm[at(c)] ? 1.0f : 0.0f;
    f[45] = in_color_plan[at(c)] ? 1.0f : 0.0f;
    set_rel(t, E::kRelColorBase + c,
            {(top0_col == c) ? kRelPileBase : 0,
             (top1_col == c) ? (kRelPileBase + 1) : 0,
             (col_my_tot[at(c)] > 0 && col_my_tot[at(c)] == my_sorted_col[0]) ? kRelPlayerBase : 0,
             (col_opp_known[at(c)] > 0 && col_opp_known[at(c)] == opp_sorted_col[0]) ? (kRelPlayerBase + 1) : 0});
  }

  // 7. Belief / Tactical summary tokens (belief 0..4 -> entity 82..86).
  std::array<float, kNumCardKinds> opp_exp_kind{}, opp_known_kind{}, deck_exp_kind{};
  for (int a = 0; a < kNumArchetypes; ++a) {
    if (!has_salt && is_extra_salt_arch(a)) continue;
    const int k_idx = kind_to_rel_id(kArchetypes[at(a)].kind) - 1;
    if (k_idx < 0 || k_idx >= kNumCardKinds) continue;
    opp_exp_kind[at(k_idx)] += belief.opp_expected_arch[at(a)];
    opp_known_kind[at(k_idx)] += static_cast<float>(opp_known_hand[at(a)]);
    deck_exp_kind[at(k_idx)] += belief.deck_expected_arch[at(a)];
  }
  {
    float* t = push_token(*out, 82, -1, E::kTokBelief);
    float* f = t + kHeaderDim;
    f[0] = 1.0f;
    for (int k = 0; k < kNumCardKinds; ++k) {
      f[5 + k] = normf(opp_exp_kind[at(k)], 6.0f);
      f[24 + k] = normf(opp_known_kind[at(k)], 6.0f);
    }
    f[43] = opp_vis ? 1.0f : 0.0f;
    f[44] = normf(static_cast<float>(pot_opp.unknown_hand_cards), 16.0f);
    f[45] = normf(static_cast<float>(d.hand_size[at(opp)]), 16.0f);
    set_rel(t, 0, {kRelPlayerBase + 1});
  }
  {
    float* t = push_token(*out, 83, -1, E::kTokBelief);
    float* f = t + kHeaderDim;
    f[1] = 1.0f;
    if (mem != nullptr) {
      for (int k = 0; k < kNumCardKinds; ++k) {
        f[5 + k] = normf(static_cast<float>(mem->take_kind_counts[at(opp)][at(k)]), 4.0f);
        f[24 + k] = normf(static_cast<float>(mem->discard_kind_counts[at(opp)][at(k)]), 4.0f);
      }
      auto pt = [&](int kind) {
        const int idx = kind_to_rel_id(kind) - 1;
        return (idx >= 0 && idx < kNumCardKinds) ? static_cast<int>(mem->pass_top_kind_counts[at(opp)][at(idx)]) : 0;
      };
      f[43] = normf(static_cast<float>(pt(kKindMermaid)), 4.0f);
      f[44] = normf(static_cast<float>(pt(kKindCrab) + pt(kKindLobster)), 4.0f);
      f[45] = normf(static_cast<float>(pt(kKindBoat)), 4.0f);
      f[46] = normf(static_cast<float>(pt(kKindFish)), 4.0f);
      f[47] = normf(static_cast<float>(pt(kKindSwimmer)), 4.0f);
      f[48] = normf(static_cast<float>(pt(kKindShark) + pt(kKindJellyfish)), 4.0f);
      f[49] = normf(static_cast<float>(pt(kKindShell) + pt(kKindOctopus)), 4.0f);
      f[50] = normf(static_cast<float>(pt(kKindPenguin) + pt(kKindSailor)), 4.0f);
      f[51] = normf(static_cast<float>(pt(kKindLighthouse) + pt(kKindShoalFish) + pt(kKindPenguinColony) +
                                       pt(kKindCaptain) + pt(kKindCastCrabs)), 4.0f);
      f[52] = normf(static_cast<float>(pt(kKindStarfish) + pt(kKindSeahorse)), 4.0f);
    }
    set_rel(t, 0, {kRelPlayerBase + 1, kRelPileBase, kRelPileBase + 1});
  }
  {
    float* t = push_token(*out, 84, -1, E::kTokBelief);
    float* f = t + kHeaderDim;
    f[2] = 1.0f;
    for (int k = 0; k < kNumCardKinds; ++k) f[5 + k] = normf(deck_exp_kind[at(k)], 6.0f);
    int my_st = 0;
    for (int a = kFirstStarfishArch; a < kFirstStarfishArch + kNumStarfishArchs; ++a) {
      if (has_salt) my_st += my_hand[at(a)];
    }
    const bool can_play_me = (budgets[at(me)].max_plays_left > 0);
    f[24] = can_play_me ? normf(static_cast<float>(duos_me.boat_boat), 4.0f) : 0.0f;
    f[25] = can_play_me ? normf(static_cast<float>(duos_me.eff_crab), 4.0f) : 0.0f;
    f[26] = can_play_me ? normf(static_cast<float>(duos_me.fish_fish), 4.0f) : 0.0f;
    f[27] = can_play_me ? normf(static_cast<float>(duos_me.eff_shark), 4.0f) : 0.0f;
    f[28] = can_play_me ? normf(static_cast<float>(duos_me.swim_jelly), 4.0f) : 0.0f;
    f[29] = can_play_me ? normf(static_cast<float>(duos_me.crab_lobster), 4.0f) : 0.0f;
    f[30] = can_play_me ? normf(static_cast<float>(duos_me.rodeo), 4.0f) : 0.0f;
    f[31] = normf(static_cast<float>(pot_me.unplayed_duos), 6.0f);
    f[32] = has_salt ? normf(static_cast<float>(pot_me.eff_starfish_trios), 3.0f) : 0.0f;
    f[33] = normf(static_cast<float>(pot_me.unplayed_trio_bonus), 6.0f);
    f[34] = has_salt ? normf(static_cast<float>(std::max(0, my_st - pot_me.eff_starfish_trios)), 3.0f) : 0.0f;
    f[35] = normf(static_cast<float>(pot_me.bd.seahorse), 6.0f);
    f[36] = (has_salt && (my_hand[kSeahorseArch] + tbl[at(me)][kSeahorseArch]) > 0)
                ? normf(static_cast<float>(pot_me.best_collector_jump), 5.0f)
                : 0.0f;
    f[37] = (has_salt && (my_hand[kSeahorseArch] + tbl[at(me)][kSeahorseArch]) > 0) ? 1.0f : 0.0f;
    f[38] = (has_pepper && player_has_event(d, me, kEventDiodonFish)) ? 1.0f : 0.0f;
    f[39] = (has_pepper && player_has_event(d, opp, kEventDiodonFish)) ? 1.0f : 0.0f;
    f[40] = normf(static_cast<float>(d.deck_size), total_cards_f);
    f[41] = normf(unseen_pool_f[kMermaidArch], 4.0f);
    set_rel(t, 0, {kRelPlayerBase});
  }
  {
    float* t = push_token(*out, 85, -1, E::kTokBelief);
    float* f = t + kHeaderDim;
    f[3] = 1.0f;
    const int top0_a = (d.discard_size[0] > 0) ? d.discard_top[0] : -1;
    const int top1_a = (d.discard_size[1] > 0) ? d.discard_top[1] : -1;
    const bool opp_can_acq = (budgets[at(opp)].max_acq_left > 0);
    const bool opp_can_act = (budgets[at(opp)].max_plays_left > 0 || opp_can_acq);
    const int opp_top_gain =
        opp_can_acq ? std::max(0, std::max((top0_a >= 0 && top0_a < kNumArchetypes) ? opp_delta_pts[at(top0_a)] : 0,
                                           (top1_a >= 0 && top1_a < kNumArchetypes) ? opp_delta_pts[at(top1_a)] : 0))
                    : 0;
    const float opp_1turn_expected_gain =
        opp_can_act ? std::max(1.5f, 0.7f * static_cast<float>(opp_top_gain)) : 0.0f;
    const float opp_1turn_burst_upper =
        opp_can_act ? static_cast<float>(std::max(3, opp_top_gain + pot_opp.best_collector_jump)) : 0.0f;
    const float opp_1turn_exp = pot_opp.expected_total + opp_1turn_expected_gain;
    const float opp_1turn_upper = pot_opp.upper_threat + opp_1turn_burst_upper;
    f[5] = (d.scores[at(me)] + pot_me.bd.total >= kTargetScore) ? 1.0f : 0.0f;
    f[6] = (d.scores[at(me)] + pot_me.bd.total + pot_me.bd.color_bonus >= kTargetScore) ? 1.0f : 0.0f;
    f[7] = (d.scores[at(me)] + pot_me.bd.total + pot_me.unplayed_trio_bonus >= kTargetScore) ? 1.0f : 0.0f;
    f[8] = (d.scores[at(me)] + pot_me.bd.total + pot_me.unplayed_trio_bonus + pot_me.bd.color_bonus >= kTargetScore) ? 1.0f : 0.0f;
    f[9] = (d.scores[at(opp)] + pot_opp.bd.total >= kTargetScore) ? 1.0f : 0.0f;
    f[10] = (static_cast<float>(d.scores[at(opp)]) + pot_opp.expected_total >= static_cast<float>(kTargetScore)) ? 1.0f : 0.0f;
    f[11] = (static_cast<float>(d.scores[at(opp)]) + pot_opp.expected_total + static_cast<float>(pot_opp.bd.color_bonus) >= static_cast<float>(kTargetScore)) ? 1.0f : 0.0f;
    f[12] = normf(static_cast<float>(pot_me.bd.total) - opp_1turn_exp, 20.0f);
    f[13] = normf(static_cast<float>(pot_me.bd.total) - opp_1turn_upper, 20.0f);
    f[14] = normf(static_cast<float>(pot_me.bd.total + pot_me.unplayed_trio_bonus) - opp_1turn_exp, 20.0f);
    f[15] = normf(static_cast<float>(pot_me.bd.total + pot_me.unplayed_trio_bonus) - opp_1turn_upper, 20.0f);
    f[16] = normf(static_cast<float>(opp_top_gain), 6.0f);
    f[17] = normf(static_cast<float>(pot_me.bd.total) - pot_opp.expected_total, 20.0f);
    f[18] = normf(static_cast<float>(pot_me.mermaid_gap), 4.0f);
    f[19] = normf(static_cast<float>(pot_opp.mermaid_gap), 4.0f);
    f[20] = normf(static_cast<float>(mermaids_to_win(d, opp)) - belief.opp_expected_arch[kMermaidArch], 4.0f);
    f[21] = normf(belief.opp_expected_arch[kMermaidArch], 4.0f);
    f[22] = normf(belief.deck_expected_arch[kMermaidArch], 4.0f);
    f[23] = (pot_me.mermaid_gap <= 1 && (top0_a == kMermaidArch || top1_a == kMermaidArch)) ? 1.0f : 0.0f;
    f[24] = (has_pepper && player_has_event(d, me, kEventDanceMermaids)) ? 1.0f : 0.0f;
    f[25] = (has_pepper && player_has_event(d, opp, kEventDanceMermaids)) ? 1.0f : 0.0f;
    f[26] = normf(static_cast<float>(pot_me.match_gap_stop), 40.0f);
    f[27] = normf(static_cast<float>(pot_me.match_gap_lc), 40.0f);
    f[28] = normf(static_cast<float>(pot_opp.match_gap_stop), 40.0f);
    f[29] = normf(static_cast<float>(pot_opp.match_gap_lc), 40.0f);
    set_rel(t, 0, {kRelPlayerBase, kRelPlayerBase + 1});
  }
  {
    float* t = push_token(*out, 86, -1, E::kTokBelief);
    float* f = t + kHeaderDim;
    f[4] = 1.0f;
    const std::array<int, 2> sec_a{sec0_a, sec1_a};
    for (int pile = 0; pile < 2; ++pile) {
      const int base = 5 + pile * 8;
      const int sa = sec_a[at(pile)];
      if (sa >= 0 && sa < kNumArchetypes) {
        f[base] = 1.0f;
        f[base + 1] = (budgets[at(me)].max_acq_left > 0) ? normf(static_cast<float>(my_delta_pts[at(sa)]), 6.0f) : 0.0f;
        f[base + 2] = (budgets[at(me)].max_acq_left > 0) ? normf(static_cast<float>(my_delta_cb[at(sa)]), 2.0f) : 0.0f;
        f[base + 3] = (budgets[at(opp)].max_acq_left > 0) ? normf(static_cast<float>(opp_delta_pts[at(sa)]), 6.0f) : 0.0f;
        f[base + 4] = (sa == kMermaidArch) ? 1.0f : 0.0f;
        f[base + 5] = (kArchetypes[at(sa)].kind / 10 == 3) ? 1.0f : 0.0f;
        f[base + 6] = (kArchetypes[at(sa)].kind / 10 == 4) ? 1.0f : 0.0f;
      }
      if (mem != nullptr) f[base + 7] = normf(static_cast<float>(mem->crab_missing_count[at(pile)]), 4.0f);
    }
    if (mem != nullptr) {
      f[21] = (mem->crab_last_actor[0] == opp && mem->crab_actor_clean[0]) ? 1.0f : 0.0f;
      f[22] = (mem->crab_last_actor[1] == opp && mem->crab_actor_clean[1]) ? 1.0f : 0.0f;
      f[23] = (mem->crab_last_actor[0] == me) ? 1.0f : 0.0f;
      f[24] = (mem->crab_last_actor[1] == me) ? 1.0f : 0.0f;
    }
    const bool me_wins_lc = (pot_me.bd.total >= static_cast<int>(std::lround(pot_opp.expected_total)));
    const int proj_lc_me = d.scores[at(me)] + pot_me.bd.color_bonus + (me_wins_lc ? pot_me.bd.total : 0);
    const int proj_lc_opp = d.scores[at(opp)] + (me_wins_lc ? pot_opp.bd.color_bonus
                                                            : static_cast<int>(std::lround(pot_opp.expected_total)));
    int lc_winner = -1;
    bool lc_burned = false;
    if (has_pepper && d.table_event >= 1 && d.table_event <= kNumEvents) {
      if (proj_lc_me == proj_lc_opp) lc_burned = true;
      else if (kEvents[at(d.table_event)].award_high) lc_winner = (proj_lc_me > proj_lc_opp) ? me : opp;
      else lc_winner = (proj_lc_me < proj_lc_opp) ? me : opp;
    }
    f[25] = has_pepper ? ((stop_trophy_winner == me) ? 1.0f : ((stop_trophy_winner == opp) ? -1.0f : 0.0f)) : 0.0f;
    f[26] = (has_pepper && stop_trophy_burned) ? 1.0f : 0.0f;
    f[27] = has_pepper ? ((lc_winner == me) ? 1.0f : ((lc_winner == opp) ? -1.0f : 0.0f)) : 0.0f;
    f[28] = (has_pepper && lc_burned) ? 1.0f : 0.0f;
    f[29] = (has_pepper && d.table_event >= 1) ? normf(static_cast<float>(proj_stop_me - proj_stop_opp), 40.0f) : 0.0f;
    f[30] = (has_pepper && d.table_event >= 1) ? normf(static_cast<float>(proj_lc_me - proj_lc_opp), 40.0f) : 0.0f;
    f[31] = (d.phase == kPhaseKeepEvent) ? 1.0f : 0.0f;
    f[32] = (d.phase == kPhaseKeepEvent && d.player_event[at(me)] >= 1 && d.table_event >= 1 &&
             d.player_event[at(me)] != d.table_event) ? 1.0f : 0.0f;
    f[33] = (d.phase == kPhaseKeepEvent && d.player_event[at(opp)] >= 1 &&
             d.player_event[at(opp)] == d.table_event) ? 1.0f : 0.0f;
    f[34] = (d.phase == kPhaseKeepEvent && has_pepper) ? normf(static_cast<float>(d.event_deck_size), 12.0f) : 0.0f;
    f[35] = (d.bga_rules != 0) ? 1.0f : 0.0f;
    const int te_rel = (has_pepper && d.table_event >= 1 && d.table_event <= kNumEvents)
                           ? (kRelEventBase + d.table_event - 1) : 0;
    set_rel(t, 0, {kRelPileBase, kRelPileBase + 1, te_rel});
  }
}

void SeaSaltV1FeatureEncoder::encode_features(const IGameState& masked_state,
                                              int perspective_player,
                                              const IBeliefTracker* tracker,
                                              std::vector<float>* out) const {
  encode_seasalt_tokens(masked_state, perspective_player, tracker, out, false);
}

SeaSaltFeatureEncoder::SeaSaltFeatureEncoder() {
  init_seasalt_token_layout(layout_, kNumTokenTypes, kNumEntityIds, kRelMaxId);
}

std::string SeaSaltFeatureEncoder::layout_json() {
  return "{\"token_dim\":64,\"header\":4,"
         "\"header_fields\":[\"valid\",\"entity\",\"anchor\",\"type\"],"
         "\"num_heads\":6,\"relation_key_column\":57,\"relation_link_column\":58,"
         "\"relation_link_count\":6,\"relation_max_id\":46,"
         "\"token_positions\":false,\"graph_sparse_mask\":false,"
         "\"types\":[\"global\",\"player\",\"discard_pile\",\"event\",\"archetype\",\"color\",\"belief\"]}";
}

void SeaSaltFeatureEncoder::encode_features(const IGameState& masked_state,
                                            int perspective_player,
                                            const IBeliefTracker* tracker,
                                            std::vector<float>* out) const {
  encode_seasalt_tokens(masked_state, perspective_player, tracker, out, true);
}

}  // namespace board_ai::seasalt
