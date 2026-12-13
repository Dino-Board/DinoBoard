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

struct PlayerPotential {
  SeaSaltScoreBreakdown bd{};
  int known_hand_total = 0;
  int unknown_hand_cards = 0;
  int unplayed_duos = 0;
  int unplayed_trio_bonus = 0;
  int best_collector_jump = 0;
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
                                  bool exact_hand) {
  PlayerPotential p;
  SeaSaltData sim = d;
  for (int a = 0; a < kNumArchetypes; ++a) {
    sim.hand_counts[at(seat)][at(a)] = static_cast<std::int8_t>(std::max(0, known_hand[at(a)]));
    p.known_hand_total += std::max(0, known_hand[at(a)]);
  }
  p.unknown_hand_cards = exact_hand ? 0 : std::max(0, static_cast<int>(d.hand_size[at(seat)]) - p.known_hand_total);
  p.bd = compute_score_breakdown(sim, seat);

  // Count unplayed duo pairs and Starfish trio jump (+2 per trio played).
  int crabs_lob = 0, boats = 0, fish = 0, swim = 0, shark = 0, jelly = 0, starfish = 0;
  int shells = 0, octo = 0, peng = 0, sailor = 0;
  for (int a = 0; a < kNumArchetypes; ++a) {
    const int h = std::max(0, known_hand[at(a)]);
    if (h == 0) continue;
    const int k = kArchetypes[at(a)].kind;
    if (k == kKindCrab || k == kKindLobster) crabs_lob += h;
    else if (k == kKindBoat) boats += h;
    else if (k == kKindFish) fish += h;
    else if (k == kKindSwimmer) swim += h;
    else if (k == kKindShark) shark += h;
    else if (k == kKindJellyfish) jelly += h;
    else if (k == kKindStarfish) starfish += h;
    else if (k == kKindShell) shells += h;
    else if (k == kKindOctopus) octo += h;
    else if (k == kKindPenguin) peng += h;
    else if (k == kKindSailor) sailor += h;
  }
  const bool rodeo = player_has_event(d, seat, kEventWaterRodeo);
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
  p.unplayed_trio_bonus = 2 * std::min(starfish, p.unplayed_duos);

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
  if (shells + tbl_sh >= 1 && shells + tbl_sh < 6) p.best_collector_jump = std::max(p.best_collector_jump, 2);
  if (!player_has_event(d, seat, kEventKraken) && octo + tbl_oc >= 1 && octo + tbl_oc < 5) {
    p.best_collector_jump = std::max(p.best_collector_jump, 3);
  }
  if (peng + tbl_pe == 1 || peng + tbl_pe == 2) p.best_collector_jump = std::max(p.best_collector_jump, 2);
  if (sailor + tbl_sa == 1) p.best_collector_jump = std::max(p.best_collector_jump, 5);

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

}  // namespace

SeaSaltFeatureEncoder::SeaSaltFeatureEncoder() {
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

  auto bind = [&](int anchor_idx, int head, int action) {
    layout_.anchor_action[at(anchor_idx * kNumPointerHeads + head)] = action;
  };

  bind(kAnchorGlobal, 0, kActDrawDeck);
  bind(kAnchorGlobal, 1, kActEndTurn);
  bind(kAnchorGlobal, 2, kActCallStop);
  bind(kAnchorGlobal, 3, kActCallLastChance);
  bind(kAnchorGlobal, 4, kActWinMermaids);
  bind(kAnchorGlobal, 5, kActSwapPass);

  for (int p = 0; p < 2; ++p) {
    bind(kAnchorPileBase + p, 0, kActTakeDiscard0 + p);
    bind(kAnchorPileBase + p, 1, kActDiscardPile0 + p);
    bind(kAnchorPileBase + p, 2, kActCrabPile0 + p);
    bind(kAnchorPileBase + p, 3, kActAngelfishPile0 + p);
  }
  for (int ev = 0; ev < kNumEvents; ++ev) {
    bind(kAnchorEventBase + ev, 0, kActKeepEventBase + ev);
  }
  for (int a = 0; a < kNumArchetypes; ++a) {
    bind(kAnchorArchBase + a, 0, kActKeepDrawnBase + a);
    bind(kAnchorArchBase + a, 1, kActCrabTakeArchBase + a);
    bind(kAnchorArchBase + a, 2, kActSwapTakeArchBase + a);
    bind(kAnchorArchBase + a, 3, kActSwapGiveArchBase + a);
    if (a >= kFirstShellArch && a < kFirstShellArch + kNumShellArchs) {
      bind(kAnchorArchBase + a, 4, kActPlaceShieldBase + (a - kFirstShellArch));
    } else if (a >= kFirstStarfishArch && a < kFirstStarfishArch + kNumStarfishArchs) {
      bind(kAnchorArchBase + a, 4, kActStartTrioBase + (a - kFirstStarfishArch));
    }
  }
}

std::string SeaSaltFeatureEncoder::layout_json() {
  return "{\"token_dim\":64,\"header\":4,"
         "\"header_fields\":[\"valid\",\"entity\",\"anchor\",\"type\"],"
         "\"num_heads\":6,\"relation_key_column\":57,\"relation_link_column\":58,"
         "\"relation_link_count\":6,\"relation_max_id\":35,"
         "\"token_positions\":false,\"graph_sparse_mask\":false,"
         "\"types\":[\"global\",\"player\",\"discard_pile\",\"event\",\"archetype\"]}";
}

void SeaSaltFeatureEncoder::encode_features(const IGameState& masked_state,
                                            int perspective_player,
                                            const IBeliefTracker* tracker,
                                            std::vector<float>* out) const {
  out->clear();
  if (perspective_player < 0 || perspective_player >= kNumPlayers) return;
  out->reserve(at(kExpectedTokens * kTokenDim));

  const auto& st = checked_cast<SeaSaltState>(masked_state);
  const auto& d = st.data;
  const int me = perspective_player;
  const int opp = 1 - me;
  const auto* bt = dynamic_cast<const SeaSaltBeliefTracker*>(tracker);

  // Build viz-safe known hand arrays and public table counts (duo_tbl vs trio_tbl) per archetype.
  const auto& hv = viz::viz_get(st, "hand_counts");
  const bool opp_vis = (hv.data[at((opp * kNumArchetypes + 0) * kNumPlayers + me)] != 0) &&
                       (d.hand_counts[at(opp)][0] >= 0);
  const auto& bv = viz::viz_get(st, "discard_buried_counts");
  const std::array<bool, 2> buried_vis{
      (bv.data[at((0 * kNumArchetypes + 0) * kNumPlayers + me)] != 0) &&
          (d.discard_buried_counts[0][0] >= 0),
      (bv.data[at((1 * kNumArchetypes + 0) * kNumPlayers + me)] != 0) &&
          (d.discard_buried_counts[1][0] >= 0),
  };

  std::array<int, kNumArchetypes> my_hand{}, opp_known_hand{}, unseen_pool{};
  for (int a = 0; a < kNumArchetypes; ++a) {
    unseen_pool[at(a)] = kArchetypes[at(a)].copies;
    my_hand[at(a)] = std::max(0, static_cast<int>(d.hand_counts[at(me)][at(a)]));
    if (opp_vis) {
      opp_known_hand[at(a)] = std::max(0, static_cast<int>(d.hand_counts[at(opp)][at(a)]));
    } else if (bt != nullptr) {
      opp_known_hand[at(a)] =
          std::max(0, static_cast<int>(bt->memory().min_known_hand[at(opp)][at(a)]));
    }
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

  const PlayerPotential pot_me = analyze_potential(d, me, my_hand, true);
  const PlayerPotential pot_opp = analyze_potential(d, opp, opp_known_hand, opp_vis);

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
    ++sim_me.hand_counts[at(me)][at(a)];
    const auto me_plus_bd = compute_score_breakdown(sim_me, me);
    --sim_me.hand_counts[at(me)][at(a)];
    my_delta_pts[at(a)] = me_plus_bd.total - pot_me.bd.total;
    my_delta_cb[at(a)] = me_plus_bd.color_bonus - pot_me.bd.color_bonus;

    ++sim_opp.hand_counts[at(opp)][at(a)];
    const auto opp_plus_bd = compute_score_breakdown(sim_opp, opp);
    --sim_opp.hand_counts[at(opp)][at(a)];
    opp_delta_pts[at(a)] = opp_plus_bd.total - pot_opp.bd.total;
    opp_delta_cb[at(a)] = opp_plus_bd.color_bonus - pot_opp.bd.color_bonus;
  }

  const int proj_stop_me = d.scores[at(me)] + pot_me.bd.total;
  const int proj_stop_opp =
      d.scores[at(opp)] + static_cast<int>(std::lround(pot_opp.expected_total));
  int stop_trophy_winner = -1;
  bool stop_trophy_burned = false;
  if (d.table_event >= 1 && d.table_event <= kNumEvents) {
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
    if (kArchetypes[at(a)].kind == kKindCrab) me_hand_crabs += my_hand[at(a)];
    else if (kArchetypes[at(a)].kind == kKindLobster) me_hand_lobsters += my_hand[at(a)];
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
    f[33] = normf(static_cast<float>(d.deck_size), 66.0f);
    f[34] = normf(static_cast<float>(d.event_deck_size), 12.0f);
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
    f[47] = (stop_trophy_winner == me) ? 1.0f : ((stop_trophy_winner == opp) ? -1.0f : 0.0f);
    f[48] = (d.table_event >= 1 && d.table_event <= kNumEvents)
                ? (kEvents[at(d.table_event)].award_high ? -1.0f : 1.0f)
                : 0.0f;
    f[49] = static_cast<float>(pot_me.bd.color_bonus) /
            std::max(1.0f, static_cast<float>(pot_me.bd.total + pot_me.bd.color_bonus));
    f[50] = (d.deck_size <= 2) ? 1.0f : ((d.deck_size <= 4) ? 0.5f : 0.0f);
    f[51] = (static_cast<float>(d.scores[at(opp)]) + pot_opp.expected_total >=
             static_cast<float>(kTargetScore))
                ? 1.0f
                : 0.0f;
    f[52] = me_holds_crab_tutor ? 1.0f : 0.0f;
    const int te_rel = (d.table_event >= 1 && d.table_event <= kNumEvents) ? (kRelEventBase + d.table_event - 1) : 0;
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
    if (sorted_cols[0] > 0) {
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
      const int k = kArchetypes[at(a)].kind;
      if (k != kKindSwimmer && k != kKindShark && k != kKindJellyfish) continue;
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
        (live_swim >= 1 && live_pred >= 1) ||
        (player_has_event(d, other, kEventWaterRodeo) && live_swim >= 2);
    f[48] = (!is_protected(d, seat) && d.hand_size[at(seat)] > 0 && live_attack) ? 1.0f : 0.0f;
    f[49] = normf(static_cast<float>(total_played_duos(d, seat)), 6.0f);
    f[50] = normf(static_cast<float>(known_mults), 5.0f);
    f[51] = ((tbl[at(seat)][kSeahorseArch] + seat_known[kSeahorseArch]) > 0) ? 1.0f : 0.0f;
    const int pev = d.player_event[at(seat)];
    const int pev_rel = (pev >= 1 && pev <= kNumEvents) ? (kRelEventBase + pev - 1) : 0;
    const int tev_rel = (d.table_event >= 1 && d.table_event <= kNumEvents) ? (kRelEventBase + d.table_event - 1) : 0;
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
    f[1] = normf(static_cast<float>(d.discard_size[at(pile)]), 33.0f);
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
      f[37] = normf(static_cast<float>(my_delta_pts[at(top_a)]), 6.0f);
      f[38] = normf(static_cast<float>(my_delta_cb[at(top_a)]), 2.0f);
      f[39] = normf(static_cast<float>(opp_delta_pts[at(top_a)]), 6.0f);
      f[40] = normf(static_cast<float>(opp_delta_cb[at(top_a)]), 2.0f);
    }
    const int other_pile = 1 - pile;
    const int pend_a = d.private_pending_arch[at(me)];
    if (d.current_player == me && d.phase == kPhaseDiscardDrawn &&
        pend_a >= 0 && pend_a < kNumArchetypes) {
      if (d.discard_size[at(other_pile)] > 0 && d.discard_top[at(other_pile)] >= 0 &&
          kArchetypes[at(pend_a)].color == kArchetypes[at(d.discard_top[at(other_pile)])].color) {
        f[41] = 1.0f;
      }
      if (player_has_event(d, me, kEventDolphins) && is_collector_for_dolphins(pend_a) &&
          d.deck_size > 0) {
        f[42] = 1.0f;
      }
    }
    int buried_tot = 0;
    int best_b_me = 0;
    int best_b_opp = 0;
    for (int a = 0; a < kNumArchetypes; ++a) {
      const int be = buried_est[at(pile)][at(a)];
      if (be > 0) {
        buried_tot += be;
        best_b_me = std::max(best_b_me, my_delta_pts[at(a)]);
        best_b_opp = std::max(best_b_opp, opp_delta_pts[at(a)]);
      }
    }
    f[43] = normf(static_cast<float>(buried_tot), 10.0f);
    f[44] = normf(static_cast<float>(best_b_me), 6.0f);
    f[45] = normf(static_cast<float>(best_b_opp), 6.0f);
    f[46] = normf(static_cast<float>(buried_est[at(pile)][kMermaidArch]), 4.0f);
    set_rel(t, kRelPileBase + pile,
            {top_kind_rel, same_top_color ? (kRelPileBase + (1 - pile)) : 0});
  }

  // 4. Event tokens (ev 1..12 -> entity 55..66, anchor kAnchorEventBase + ev - 1).
  for (int ev = 1; ev <= kNumEvents; ++ev) {
    float* t = push_token(*out, 54 + ev, kAnchorEventBase + (ev - 1), kTokEvent);
    float* f = t + kHeaderDim;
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

    const int rel_key = kRelEventBase + (ev - 1);
    if (active_me || active_opp) {
      const int p0 = active_me ? kRelPlayerBase : 0;
      const int p1 = active_opp ? (kRelPlayerBase + 1) : 0;
      switch (ev) {
        case kEventHermitCrab: set_rel(t, rel_key, {2, kRelPileBase, kRelPileBase + 1, p0, p1}); break;
        case kEventSunfish: set_rel(t, rel_key, {4, p0, p1}); break;
        case kEventWaterRodeo: set_rel(t, rel_key, {5, 6, p0, p1}); break;
        case kEventDanceShells: set_rel(t, rel_key, {9, 19, p0, p1}); break;
        case kEventKraken: set_rel(t, rel_key, {10, 19, p0, p1}); break;
        case kEventTornado:
        case kEventDanceMermaids: set_rel(t, rel_key, {1, p0, p1}); break;
        case kEventTreasureChest:
        case kEventDiodonFish: set_rel(t, rel_key, {p0, p1}); break;
        case kEventAngelfish: set_rel(t, rel_key, {kRelPileBase, kRelPileBase + 1, p0, p1}); break;
        case kEventDolphins: set_rel(t, rel_key, {9, 10, 11, 12, 19, p0 ? p0 : p1}); break;
        case kEventCoralReef: set_rel(t, rel_key, {9, p0, p1}); break;
        default: set_rel(t, rel_key, {p0, p1}); break;
      }
    } else {
      set_rel(t, rel_key, {});
    }
  }

  // 5. CardArchetype tokens (arch 0..53 -> entity 1..54, anchor kAnchorArchBase + arch).
  const bool any_water_rodeo =
      player_has_event(d, me, kEventWaterRodeo) || player_has_event(d, opp, kEventWaterRodeo);

  for (int a = 0; a < kNumArchetypes; ++a) {
    float* t = push_token(*out, 1 + a, kAnchorArchBase + a, kTokArchetype);
    float* f = t + kHeaderDim;
    const auto& info = kArchetypes[at(a)];
    const int k_rel = kind_to_rel_id(info.kind);
    const int k_idx = k_rel - 1;
    if (k_rel >= 1 && k_rel <= 19) f[k_idx] = 1.0f;
    f[19 + info.color] = 1.0f;
    f[30] = normf(static_cast<float>(info.copies), 4.0f);
    f[31] = normf(static_cast<float>(my_hand[at(a)]), 4.0f);
    f[32] = normf(static_cast<float>(std::max(0, static_cast<int>(d.drawn_counts[at(me)][at(a)]))), 4.0f);
    f[33] = normf(static_cast<float>(opp_known_hand[at(a)]), 4.0f);
    f[34] = opp_vis ? 1.0f : 0.0f;
    f[35] = normf(static_cast<float>(duo_tbl[at(me)][at(a)]), 4.0f);
    f[36] = normf(static_cast<float>(duo_tbl[at(opp)][at(a)]), 4.0f);
    f[37] = normf(static_cast<float>(unseen_pool[at(a)]), 4.0f);
    f[38] = (d.discard_size[0] > 0 && d.discard_top[0] == a) ? 1.0f : 0.0f;
    f[39] = (d.discard_size[1] > 0 && d.discard_top[1] == a) ? 1.0f : 0.0f;
    f[40] = normf(static_cast<float>(buried_est[0][at(a)]), 4.0f);
    f[41] = normf(static_cast<float>(buried_est[1][at(a)]), 4.0f);
    f[42] = (d.private_pending_arch[at(me)] == a) ? 1.0f : 0.0f;
    f[43] = (d.has_shield[at(me)] && d.shield_arch[at(me)] == a) ? 1.0f : 0.0f;
    f[44] = is_collector_for_dolphins(a) ? 1.0f : 0.0f;
    f[45] = normf(static_cast<float>(my_delta_pts[at(a)]), 6.0f);
    f[46] = normf(static_cast<float>(my_delta_cb[at(a)]), 2.0f);
    f[47] = normf(static_cast<float>(trio_tbl[at(me)][at(a)]), 4.0f);
    f[48] = normf(static_cast<float>(trio_tbl[at(opp)][at(a)]), 4.0f);
    f[49] = normf(static_cast<float>(opp_delta_pts[at(a)]), 6.0f);
    f[50] = normf(static_cast<float>(opp_delta_cb[at(a)]), 2.0f);
    if (bt != nullptr && k_idx >= 0 && k_idx < kNumCardKinds) {
      f[51] = normf(static_cast<float>(bt->memory().discard_kind_counts[at(opp)][at(k_idx)]), 3.0f);
      f[52] = normf(static_cast<float>(bt->memory().pass_top_kind_counts[at(opp)][at(k_idx)]), 4.0f);
    }

    switch (info.kind) {
      case kKindMermaid: set_rel(t, k_rel, {}); break;
      case kKindCrab: set_rel(t, k_rel, {2, 8, 17}); break;
      case kKindBoat: set_rel(t, k_rel, {3, 13}); break;
      case kKindFish: set_rel(t, k_rel, {4, 14}); break;
      case kKindSwimmer: set_rel(t, k_rel, {6, 7, any_water_rodeo ? 5 : 0}); break;
      case kKindShark: set_rel(t, k_rel, {5, any_water_rodeo ? 6 : 0}); break;
      case kKindJellyfish: set_rel(t, k_rel, {5}); break;
      case kKindLobster: set_rel(t, k_rel, {2, 17}); break;
      case kKindShell: set_rel(t, k_rel, {19}); break;
      case kKindOctopus: set_rel(t, k_rel, {19}); break;
      case kKindPenguin: set_rel(t, k_rel, {15, 19}); break;
      case kKindSailor: set_rel(t, k_rel, {16, 19}); break;
      case kKindLighthouse: set_rel(t, k_rel, {3}); break;
      case kKindShoalFish: set_rel(t, k_rel, {4}); break;
      case kKindPenguinColony: set_rel(t, k_rel, {11}); break;
      case kKindCaptain: set_rel(t, k_rel, {12}); break;
      case kKindCastCrabs: set_rel(t, k_rel, {2, 8}); break;
      case kKindStarfish: set_rel(t, k_rel, {2, 3, 4, 5, 6, 7}); break;
      case kKindSeahorse: set_rel(t, k_rel, {9, 10, 11, 12}); break;
      default: set_rel(t, k_rel, {}); break;
    }
  }
}

}  // namespace board_ai::seasalt
