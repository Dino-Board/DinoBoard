#include "seasalt_rules.h"

#include <algorithm>
#include <cstddef>
#include <stdexcept>

#include "../../engine/core/viz_runtime.h"

namespace board_ai::seasalt {

namespace {

inline std::size_t at(int i) { return static_cast<std::size_t>(i); }

inline void dec_peeked(SeaSaltData& d, int viewer, int arch) {
  d.peeked_opp_hand[at(viewer)][at(arch)] = static_cast<std::int8_t>(
      std::max<int>(0, static_cast<int>(d.peeked_opp_hand[at(viewer)][at(arch)]) - 1));
}

bool can_play_duo(const SeaSaltData& d, int p, int duo_id) {
  const auto& duo = all_duos()[at(duo_id)];
  if (d.extra_salt == 0 &&
      (is_extra_salt_arch(duo.arch1) || is_extra_salt_arch(duo.arch2))) {
    return false;
  }
  if (duo.requires_water_rodeo && !player_has_event(d, p, kEventWaterRodeo)) return false;
  const int c1 = d.hand_counts[at(p)][at(duo.arch1)];
  if (duo.arch1 == duo.arch2) return c1 >= 2;
  const int c2 = d.hand_counts[at(p)][at(duo.arch2)];
  return c1 >= 1 && c2 >= 1;
}

int trophy_recipient(const std::array<int, kNumPlayers>& scores, int event_id) {
  if (event_id <= 0 || event_id > kNumEvents) return -1;
  if (scores[0] == scores[1]) return -1;
  if (kEvents[at(event_id)].award_high) {
    return scores[0] > scores[1] ? 0 : 1;
  }
  return scores[0] < scores[1] ? 0 : 1;
}

void reveal_hand_to_all(SeaSaltState& st, int p) {
  st.data.revealed[at(p)] = 1;
  st.data.peeked_opp_hand[at(1 - p)] = st.data.hand_counts[at(p)];
  for (int a = 0; a < kNumArchetypes; ++a) {
    viz::reveal_slot(st, "hand_counts", {p, a});
  }
}

void reveal_hand_to_viewer(SeaSaltState& st, int target, int viewer) {
  for (int a = 0; a < kNumArchetypes; ++a) {
    viz::reveal_slot_to(st, "hand_counts", {target, a}, viewer);
  }
}

void reset_hand_viz(SeaSaltState& st, int p) {
  for (int a = 0; a < kNumArchetypes; ++a) {
    viz::reset_to_base(st, "hand_counts", SeaSaltState::schema(), {p, a});
  }
}

void reveal_buried_to_viewer(SeaSaltState& st, int pile, int viewer) {
  for (int a = 0; a < kNumArchetypes; ++a) {
    viz::reveal_slot_to(st, "discard_buried_counts", {pile, a}, viewer);
  }
}

void reset_buried_viz(SeaSaltState& st, int pile) {
  for (int a = 0; a < kNumArchetypes; ++a) {
    viz::reset_to_base(st, "discard_buried_counts", SeaSaltState::schema(), {pile, a});
  }
}

void begin_next_round(SeaSaltState& st, int next_starter, std::mt19937_64& rng) {
  ++st.data.round;
  st.start_new_round(next_starter, rng);
  for (int p = 0; p < kNumPlayers; ++p) reset_hand_viz(st, p);
  for (int pile = 0; pile < 2; ++pile) reset_buried_viz(st, pile);
}

void finish_round(SeaSaltState& st, Announcement ann, std::mt19937_64* rng) {
  auto& d = st.data;
  d.announcement = ann;
  d.pending_effect = kEffNone;
  d.pending_end_action = kEndTurn;
  d.pending_pile = -1;
  d.pending_piles_mask = 0;
  d.pending_drawn_count = 0;

  if (ann == kAnnMermaids) {
    d.last_round_scores = {0, 0};
    reveal_hand_to_all(st, 0);
    reveal_hand_to_all(st, 1);
    d.terminal = 1;
    d.winner = d.turn_player;
    return;
  }

  const auto bd0 = compute_score_breakdown(d, 0);
  const auto bd1 = compute_score_breakdown(d, 1);
  const int pts0 = bd0.total;
  const int pts1 = bd1.total;
  const int cb0 = bd0.color_bonus;
  const int cb1 = bd1.color_bonus;

  std::array<bool, kNumPlayers> full_pts{false, false};
  if (ann == kAnnEmpty) {
    d.last_round_scores = {0, 0};
  } else if (ann == kAnnStop) {
    d.last_round_scores = {pts0, pts1};
    full_pts = {true, true};
  } else {
    const int c = d.caller;
    const int c_pts = (c == 0) ? pts0 : pts1;
    const bool bet_won = c_pts >= std::max(pts0, pts1);
    d.last_round_scores[0] = (c == 0) ? (bet_won ? pts0 + cb0 : cb0) : (bet_won ? cb0 : pts0);
    d.last_round_scores[1] = (c == 1) ? (bet_won ? pts1 + cb1 : cb1) : (bet_won ? cb1 : pts1);
    full_pts[0] = (c == 0) ? bet_won : !bet_won;
    full_pts[1] = (c == 1) ? bet_won : !bet_won;
  }

  const std::array<SeaSaltScoreBreakdown, kNumPlayers> bds = {bd0, bd1};
  for (int p = 0; p < kNumPlayers; ++p) {
    const int old_score = d.scores[at(p)];
    d.scores[at(p)] += d.last_round_scores[at(p)];
    const int delta = d.scores[at(p)] - old_score;
    if (delta == 0) continue;
    if (full_pts[at(p)]) {
      const auto& bd = bds[at(p)];
      d.cum_score_breakdown[at(p)][0] += bd.pairs;
      d.cum_score_breakdown[at(p)][1] += bd.collection;
      d.cum_score_breakdown[at(p)][2] += bd.seahorse;
      d.cum_score_breakdown[at(p)][3] += bd.multiplier;
      d.cum_score_breakdown[at(p)][4] += bd.mermaid;
      const int card_sum = bd.pairs + bd.collection + bd.seahorse + bd.multiplier + bd.mermaid;
      d.cum_score_breakdown[at(p)][5] += delta - card_sum;
    } else {
      d.cum_score_breakdown[at(p)][5] += delta;
    }
  }

  if (d.scores[0] >= kTargetScore || d.scores[1] >= kTargetScore) {
    reveal_hand_to_all(st, 0);
    reveal_hand_to_all(st, 1);
    d.terminal = 1;
    if (d.scores[0] != d.scores[1]) {
      d.winner = d.scores[0] > d.scores[1] ? 0 : 1;
    } else if (d.last_round_scores[0] != d.last_round_scores[1]) {
      d.winner = d.last_round_scores[0] > d.last_round_scores[1] ? 0 : 1;
    } else {
      d.winner = -1;
    }
    return;
  }

  if (d.extra_pepper == 0) {
    d.table_event = 0;
    d.player_event = {0, 0};
    d.event_deck_size = 0;
    d.event_discard_mask = 0;
  } else {
    for (int p = 0; p < kNumPlayers; ++p) {
      const int pev = d.player_event[at(p)];
      if (pev > 0 && trophy_recipient(d.scores, pev) != p) {
        d.event_discard_mask |= (1 << (pev - 1));
        d.player_event[at(p)] = 0;
      }
    }

    const int owner = trophy_recipient(d.scores, d.table_event);
    if (owner < 0) {
      if (d.table_event > 0) d.event_discard_mask |= (1 << (d.table_event - 1));
    } else if (d.player_event[at(owner)] > 0) {
      reveal_hand_to_all(st, 0);
      reveal_hand_to_all(st, 1);
      d.phase = kPhaseKeepEvent;
      d.current_player = owner;
      return;
    } else {
      d.player_event[at(owner)] = d.table_event;
    }
  }

  const int next_starter = ((d.caller >= 0 ? d.caller : d.turn_player) + 1) % kNumPlayers;
  if (rng != nullptr) {
    begin_next_round(st, next_starter, *rng);
  }
}

}  // namespace

namespace {

void resolve_end_action(SeaSaltState& st, EndAction end_act, std::mt19937_64* rng) {
  auto& d = st.data;
  d.pending_end_action = kEndTurn;

  if (end_act == kEndBgaResumePlay) {
    d.phase = kPhasePlay;
    d.current_player = d.turn_player;
    return;
  }

  if (end_act == kEndStop) {
    d.caller = d.turn_player;
    finish_round(st, kAnnStop, rng);
    return;
  }

  if (end_act == kEndLastChance) {
    d.caller = d.turn_player;
    d.announcement = kAnnLastChance;
    reveal_hand_to_all(st, d.turn_player);
  }

  if (d.deck_size > 0) {
    if (end_act == kEndBoat) {
      d.phase = kPhaseDraw;
      d.current_player = d.turn_player;
      return;
    }
    const int nxt = (d.turn_player + 1) % kNumPlayers;
    if (d.announcement == kAnnLastChance) {
      reveal_hand_to_all(st, d.turn_player);
      if (nxt == d.caller) {
        finish_round(st, kAnnLastChance, rng);
        return;
      }
    }
    d.turn_player = static_cast<std::int8_t>(nxt);
    d.current_player = nxt;
    d.phase = kPhaseDraw;
    return;
  }

  finish_round(st, kAnnEmpty, rng);
}

bool maybe_trigger_bga_post_draw_angelfish(SeaSaltState& st) {
  auto& d = st.data;
  const int me = d.turn_player;
  if (d.bga_rules != 0 && player_has_event(d, me, kEventAngelfish) &&
      d.discard_size[0] > 0 && d.discard_size[1] > 0 &&
      kArchetypes[at(d.discard_top[0])].color == kArchetypes[at(d.discard_top[1])].color) {
    d.phase = kPhaseAngelfish;
    d.current_player = me;
    d.pending_end_action = kEndBgaResumePlay;
    return true;
  }
  return false;
}

void trigger_end_step(SeaSaltState& st, EndAction end_act, std::mt19937_64* rng) {
  auto& d = st.data;
  d.pending_effect = kEffNone;
  d.pending_pile = -1;
  d.pending_piles_mask = 0;
  d.pending_drawn_count = 0;
  d.pending_end_action = end_act;

  const int tp = d.turn_player;
  if (d.bga_rules == 0 && player_has_event(d, tp, kEventAngelfish) &&
      d.discard_size[0] > 0 && d.discard_size[1] > 0 &&
      kArchetypes[at(d.discard_top[0])].color == kArchetypes[at(d.discard_top[1])].color) {
    d.phase = kPhaseAngelfish;
    d.current_player = tp;
    return;
  }
  resolve_end_action(st, end_act, rng);
}

}  // namespace

std::vector<ActionId> SeaSaltRules::legal_actions(const IGameState& state) const {
  const auto& d = checked_cast<SeaSaltState>(state).data;
  std::vector<ActionId> out;
  if (d.terminal) return out;
  const int me = d.current_player;
  const int opp = 1 - me;

  switch (static_cast<SeaSaltPhase>(d.phase)) {
    case kPhaseDraw: {
      if (d.deck_size > 0) out.push_back(kActDrawDeck);
      if (!d.stunned[at(me)]) {
        if (d.discard_size[0] > 0) out.push_back(kActTakeDiscard0);
        if (d.discard_size[1] > 0) out.push_back(kActTakeDiscard1);
      }
      return out;
    }
    case kPhaseKeepDrawn: {
      for (int a = 0; a < kNumArchetypes; ++a) {
        if (d.drawn_counts[at(me)][at(a)] > 0) out.push_back(kActKeepDrawnBase + a);
      }
      return out;
    }
    case kPhaseDiscardDrawn: {
      if (d.discard_size[0] == 0 || d.discard_size[1] > 0) out.push_back(kActDiscardPile0);
      if (d.discard_size[1] == 0 || d.discard_size[0] > 0) out.push_back(kActDiscardPile1);
      return out;
    }
    case kPhasePlay: {
      bool any_duo = false;
      for (int i = 0; i < kNumDuos; ++i) {
        if (can_play_duo(d, me, i)) {
          out.push_back(kActPlayDuoBase + i);
          any_duo = true;
        }
      }
      if (d.extra_salt != 0 && any_duo) {
        for (int sf = 0; sf < kNumStarfishArchs; ++sf) {
          if (d.hand_counts[at(me)][at(kFirstStarfishArch + sf)] > 0) {
            out.push_back(kActStartTrioBase + sf);
          }
        }
      }
      if (player_has_event(d, me, kEventCoralReef) && !d.has_shield[at(me)]) {
        for (int sh = 0; sh < kNumShellArchs; ++sh) {
          if (d.hand_counts[at(me)][at(kFirstShellArch + sh)] > 0) {
            out.push_back(kActPlaceShieldBase + sh);
          }
        }
      }
      out.push_back(kActEndTurn);
      if (d.caller < 0) {
        const int pts = compute_card_points(d, me);
        if (pts >= points_to_end_round(d, me)) {
          if (!player_has_event(d, me, kEventDiodonFish)) out.push_back(kActCallStop);
          out.push_back(kActCallLastChance);
        }
      }
      if (d.hand_counts[at(me)][at(kMermaidArch)] >= mermaids_to_win(d, me)) {
        out.push_back(kActWinMermaids);
      }
      return out;
    }
    case kPhaseTrioDuo: {
      if (d.extra_salt != 0) {
        for (int i = 0; i < kNumDuos; ++i) {
          if (can_play_duo(d, me, i)) out.push_back(kActPlayTrioDuoBase + i);
        }
      }
      return out;
    }
    case kPhaseCrabPile: {
      if (d.pending_piles_mask & 1) out.push_back(kActCrabPile0);
      if (d.pending_piles_mask & 2) out.push_back(kActCrabPile1);
      return out;
    }
    case kPhaseCrabCard: {
      const int pile = d.pending_pile;
      const int top = (pile >= 0 && pile < 2) ? d.discard_top[at(pile)] : -1;
      for (int a = 0; a < kNumArchetypes; ++a) {
        if (a == top || (pile >= 0 && d.discard_buried_counts[at(pile)][at(a)] > 0)) {
          out.push_back(kActCrabTakeArchBase + a);
        }
      }
      return out;
    }
    case kPhaseSwapTake: {
      out.push_back(kActSwapPass);
      if (d.hand_size[at(me)] > 0) {
        for (int a = 0; a < kNumArchetypes; ++a) {
          if (d.hand_counts[at(opp)][at(a)] > 0) out.push_back(kActSwapTakeArchBase + a);
        }
      }
      return out;
    }
    case kPhaseSwapGive: {
      for (int a = 0; a < kNumArchetypes; ++a) {
        if (d.hand_counts[at(me)][at(a)] > 0) out.push_back(kActSwapGiveArchBase + a);
      }
      return out;
    }
    case kPhaseStealPair: {
      for (int i = 0; i < kNumDuos; ++i) {
        if (d.played_duo_counts[at(opp)][at(i)] > 0) out.push_back(kActStealDuoBase + i);
      }
      return out;
    }
    case kPhaseAngelfish: {
      if (d.extra_pepper != 0) {
        if (d.discard_size[0] > 0) out.push_back(kActAngelfishPile0);
        if (d.discard_size[1] > 0) out.push_back(kActAngelfishPile1);
      }
      return out;
    }
    case kPhaseMermaids: {
      out.push_back(kActWinMermaids);
      return out;
    }
    case kPhaseKeepEvent: {
      if (d.extra_pepper != 0) {
        int e1 = d.player_event[at(me)];
        int e2 = d.table_event;
        if (e1 > e2) std::swap(e1, e2);
        if (e1 > 0) out.push_back(kActKeepEventBase + e1 - 1);
        if (e2 > 0 && e2 != e1) out.push_back(kActKeepEventBase + e2 - 1);
      }
      return out;
    }
  }
  return out;
}

bool SeaSaltRules::validate_action(const IGameState& state, ActionId action) const {
  const auto legals = legal_actions(state);
  return std::binary_search(legals.begin(), legals.end(), action);
}

namespace {

void apply_action_common(SeaSaltState& st, ActionId action, std::mt19937_64* rng) {
  auto& d = st.data;
  if (d.terminal) return;
  ++d.ply;
  const int me = d.current_player;
  const int opp = 1 - me;

  switch (static_cast<SeaSaltPhase>(d.phase)) {
    case kPhaseDraw: {
      if (action == kActDrawDeck) {
        if (d.stunned[at(me)]) {
          d.stunned[at(me)] = 0;
          if (rng != nullptr && d.deck_size > 0) {
            const int c = draw_top_card(d);
            ++d.hand_counts[at(me)][at(c)];
            ++d.hand_size[at(me)];
          }
          trigger_end_step(st, kEndTurn, rng);
          return;
        }
        if (d.deck_size == 1) {
          if (rng != nullptr) {
            const int c = draw_top_card(d);
            ++d.hand_counts[at(me)][at(c)];
            ++d.hand_size[at(me)];
          }
          d.phase = kPhasePlay;
          return;
        }
        d.drawn_counts[at(me)].fill(0);
        if (rng != nullptr) {
          const int c0 = draw_top_card(d);
          const int c1 = draw_top_card(d);
          ++d.drawn_counts[at(me)][at(c0)];
          ++d.drawn_counts[at(me)][at(c1)];
        }
        d.pending_effect = kEffDraw;
        d.pending_drawn_count = 2;
        d.phase = kPhaseKeepDrawn;
        return;
      }
      const int pile = action - kActTakeDiscard0;
      const int c = pop_discard_top(d, pile);
      ++d.hand_counts[at(me)][at(c)];
      ++d.hand_size[at(me)];
      ++d.peeked_opp_hand[at(opp)][at(c)];
      if (!maybe_trigger_bga_post_draw_angelfish(st)) d.phase = kPhasePlay;
      return;
    }
    case kPhaseKeepDrawn: {
      const int keep_arch = action - kActKeepDrawnBase;
      --d.drawn_counts[at(me)][at(keep_arch)];
      ++d.hand_counts[at(me)][at(keep_arch)];
      ++d.hand_size[at(me)];
      if (d.pending_effect == kEffLobster) {
        for (int a = 0; a < kNumArchetypes; ++a) {
          while (d.drawn_counts[at(me)][at(a)] > 0) {
            d.deck[at(d.deck_size++)] = static_cast<std::int8_t>(a);
            --d.drawn_counts[at(me)][at(a)];
          }
        }
        if (rng != nullptr && d.deck_size > 1) {
          for (int i = d.deck_size - 1; i > 0; --i) {
            const int j = static_cast<int>((*rng)() % static_cast<std::uint64_t>(i + 1));
            std::swap(d.deck[at(i)], d.deck[at(j)]);
          }
        }
        d.pending_effect = kEffNone;
        d.pending_drawn_count = 0;
        d.phase = kPhasePlay;
        return;
      }
      int rem = -1;
      for (int a = 0; a < kNumArchetypes; ++a) {
        if (d.drawn_counts[at(me)][at(a)] > 0) {
          rem = a;
          d.drawn_counts[at(me)][at(a)] = 0;
          break;
        }
      }
      d.private_pending_arch[at(me)] = static_cast<std::int8_t>(rem);
      d.pending_drawn_count = 0;
      d.phase = kPhaseDiscardDrawn;
      return;
    }
    case kPhaseDiscardDrawn: {
      const int pile = action - kActDiscardPile0;
      const int disc_arch = d.private_pending_arch[at(me)];
      const bool from_normal_draw = (d.pending_effect == kEffDraw);
      d.private_pending_arch[at(me)] = -1;
      d.pending_effect = kEffNone;
      if (disc_arch >= 0) push_discard(d, pile, disc_arch);
      if (is_collector_for_dolphins(disc_arch) && player_has_event(d, me, kEventDolphins) &&
          d.deck_size > 0 && rng != nullptr) {
        const int bonus = draw_top_card(d);
        ++d.hand_counts[at(me)][at(bonus)];
        ++d.hand_size[at(me)];
      }
      if (!from_normal_draw || !maybe_trigger_bga_post_draw_angelfish(st)) {
        d.phase = kPhasePlay;
      }
      return;
    }
    case kPhasePlay: {
      if (action >= kActPlayDuoBase && action < kActPlayDuoBase + kNumDuos) {
        const int duo_id = action - kActPlayDuoBase;
        const auto& duo = all_duos()[at(duo_id)];
        --d.hand_counts[at(me)][at(duo.arch1)];
        --d.hand_counts[at(me)][at(duo.arch2)];
        d.hand_size[at(me)] -= 2;
        ++d.played_duo_counts[at(me)][at(duo_id)];
        dec_peeked(d, opp, duo.arch1);
        dec_peeked(d, opp, duo.arch2);

        int k1 = kArchetypes[at(duo.arch1)].kind;
        int k2 = kArchetypes[at(duo.arch2)].kind;
        if (k1 > k2) std::swap(k1, k2);

        if (k1 == kKindBoat && k2 == kKindBoat) {
          trigger_end_step(st, kEndBoat, rng);
        } else if (k1 == kKindFish && k2 == kKindFish) {
          const int cnt = player_has_event(d, me, kEventSunfish) ? 2 : 1;
          if (rng != nullptr) {
            for (int t = 0; t < cnt && d.deck_size > 0; ++t) {
              const int c = draw_top_card(d);
              ++d.hand_counts[at(me)][at(c)];
              ++d.hand_size[at(me)];
            }
          }
        } else if (k1 == kKindSwimmer && k2 == kKindJellyfish) {
          if (!is_protected(d, opp)) d.stunned[at(opp)] = 1;
        } else if (k1 == kKindCrab && k2 == kKindLobster) {
          const int cnt = std::min<int>(5, d.deck_size);
          if (cnt > 0 && rng != nullptr) {
            d.drawn_counts[at(me)].fill(0);
            for (int t = 0; t < cnt; ++t) {
              ++d.drawn_counts[at(me)][at(draw_top_card(d))];
            }
            d.pending_effect = kEffLobster;
            d.pending_drawn_count = static_cast<std::int8_t>(cnt);
            d.phase = kPhaseKeepDrawn;
          }
        } else if (k1 == kKindCrab && k2 == kKindCrab) {
          const int mask = (d.discard_size[0] > 0 ? 1 : 0) | (d.discard_size[1] > 0 ? 2 : 0);
          if (mask != 0) {
            const bool hermit = player_has_event(d, me, kEventHermitCrab);
            d.pending_effect = hermit ? kEffHermit : kEffCrab;
            if (d.bga_rules != 0 && hermit && mask == 3) {
              d.pending_pile = 0;
              d.pending_piles_mask = 2;
              reveal_buried_to_viewer(st, 0, me);
              d.phase = kPhaseCrabCard;
            } else {
              d.pending_piles_mask = static_cast<std::int8_t>(mask);
              d.phase = kPhaseCrabPile;
            }
          }
        } else if (k1 == kKindSwimmer && k2 == kKindShark) {
          if (!is_protected(d, opp) && d.hand_size[at(opp)] > 0 && rng != nullptr) {
            int pick = static_cast<int>((*rng)() % static_cast<std::uint64_t>(d.hand_size[at(opp)]));
            for (int a = 0; a < kNumArchetypes; ++a) {
              if (pick < d.hand_counts[at(opp)][at(a)]) {
                --d.hand_counts[at(opp)][at(a)];
                --d.hand_size[at(opp)];
                ++d.hand_counts[at(me)][at(a)];
                ++d.hand_size[at(me)];
                dec_peeked(d, me, a);
                ++d.peeked_opp_hand[at(opp)][at(a)];
                break;
              }
              pick -= d.hand_counts[at(opp)][at(a)];
            }
          }
        } else if (k1 == kKindSwimmer && k2 == kKindSwimmer) {
          if (!is_protected(d, opp) && d.hand_size[at(opp)] > 0) {
            reveal_hand_to_viewer(st, opp, me);
            d.peeked_opp_hand[at(me)] = d.hand_counts[at(opp)];
            d.phase = kPhaseSwapTake;
          }
        } else if (k1 == kKindShark && k2 == kKindShark) {
          if (!is_protected(d, opp) && total_played_duos(d, opp) > 0) {
            d.phase = kPhaseStealPair;
          }
        }
        return;
      }
      if (action >= kActStartTrioBase && action < kActStartTrioBase + kNumStarfishArchs) {
        d.private_pending_arch[at(me)] =
            static_cast<std::int8_t>(kFirstStarfishArch + (action - kActStartTrioBase));
        d.phase = kPhaseTrioDuo;
        return;
      }
      if (action >= kActPlaceShieldBase && action < kActPlaceShieldBase + kNumShellArchs) {
        const int sh_arch = kFirstShellArch + (action - kActPlaceShieldBase);
        --d.hand_counts[at(me)][at(sh_arch)];
        --d.hand_size[at(me)];
        d.shield_arch[at(me)] = static_cast<std::int8_t>(sh_arch);
        d.has_shield[at(me)] = 1;
        for (int s = kFirstShellArch; s < kFirstShellArch + kNumShellArchs; ++s) {
          dec_peeked(d, opp, s);
        }
        return;
      }
      if (action == kActEndTurn) {
        trigger_end_step(st, kEndTurn, rng);
        return;
      }
      if (action == kActCallStop) {
        trigger_end_step(st, kEndStop, rng);
        return;
      }
      if (action == kActCallLastChance) {
        trigger_end_step(st, kEndLastChance, rng);
        return;
      }
      if (action == kActWinMermaids) {
        finish_round(st, kAnnMermaids, rng);
        return;
      }
      return;
    }
    case kPhaseTrioDuo: {
      const int duo_id = action - kActPlayTrioDuoBase;
      const auto& duo = all_duos()[at(duo_id)];
      const int sf_arch = d.private_pending_arch[at(me)];
      d.private_pending_arch[at(me)] = -1;
      --d.hand_counts[at(me)][at(duo.arch1)];
      --d.hand_counts[at(me)][at(duo.arch2)];
      if (sf_arch >= 0) --d.hand_counts[at(me)][at(sf_arch)];
      d.hand_size[at(me)] -= 3;
      dec_peeked(d, opp, duo.arch1);
      dec_peeked(d, opp, duo.arch2);
      if (sf_arch >= 0) dec_peeked(d, opp, sf_arch);
      ++d.played_trio_card_counts[at(me)][at(duo.arch1)];
      ++d.played_trio_card_counts[at(me)][at(duo.arch2)];
      if (sf_arch >= 0) ++d.played_trio_card_counts[at(me)][at(sf_arch)];
      ++d.played_trio_count[at(me)];
      d.phase = kPhasePlay;
      return;
    }
    case kPhaseCrabPile: {
      const int pile = action - kActCrabPile0;
      d.pending_pile = static_cast<std::int8_t>(pile);
      d.pending_piles_mask = static_cast<std::int8_t>(
          (d.pending_effect == kEffHermit) ? (d.pending_piles_mask & ~(1 << pile)) : 0);
      reveal_buried_to_viewer(st, pile, me);
      d.phase = kPhaseCrabCard;
      return;
    }
    case kPhaseCrabCard: {
      const int arch = action - kActCrabTakeArchBase;
      const int pile = d.pending_pile;
      const int old_top = d.discard_top[at(pile)];
      remove_discard_arch(d, pile, arch);
      const int new_top = d.discard_top[at(pile)];
      if (old_top >= 0 && new_top != old_top) {
        ++d.peeked_opp_hand[at(opp)][at(old_top)];
      }
      reset_buried_viz(st, pile);
      ++d.hand_counts[at(me)][at(arch)];
      ++d.hand_size[at(me)];
      if (d.pending_piles_mask != 0) {
        const int next_pile = (d.pending_piles_mask & 1) ? 0 : 1;
        d.pending_pile = static_cast<std::int8_t>(next_pile);
        d.pending_piles_mask = 0;
        reveal_buried_to_viewer(st, next_pile, me);
      } else {
        d.pending_pile = -1;
        d.pending_effect = kEffNone;
        d.phase = kPhasePlay;
      }
      return;
    }
    case kPhaseSwapTake: {
      if (action == kActSwapPass) {
        if (!d.revealed[at(opp)]) reset_hand_viz(st, opp);
        d.phase = kPhasePlay;
        return;
      }
      d.private_pending_arch[at(me)] = static_cast<std::int8_t>(action - kActSwapTakeArchBase);
      d.phase = kPhaseSwapGive;
      return;
    }
    case kPhaseSwapGive: {
      const int give_arch = action - kActSwapGiveArchBase;
      const int take_arch = d.private_pending_arch[at(me)];
      d.private_pending_arch[at(me)] = -1;
      --d.hand_counts[at(me)][at(give_arch)];
      if (take_arch >= 0) {
        ++d.hand_counts[at(me)][at(take_arch)];
        --d.hand_counts[at(opp)][at(take_arch)];
      }
      ++d.hand_counts[at(opp)][at(give_arch)];
      d.peeked_opp_hand[at(me)] = d.hand_counts[at(opp)];
      for (int a = 0; a < kNumArchetypes; ++a) {
        dec_peeked(d, opp, a);
      }
      if (take_arch >= 0) {
        ++d.peeked_opp_hand[at(opp)][at(take_arch)];
      }
      if (!d.revealed[at(opp)]) reset_hand_viz(st, opp);
      d.phase = kPhasePlay;
      return;
    }
    case kPhaseStealPair: {
      const int duo_id = action - kActStealDuoBase;
      --d.played_duo_counts[at(opp)][at(duo_id)];
      ++d.played_duo_counts[at(me)][at(duo_id)];
      d.phase = kPhasePlay;
      return;
    }
    case kPhaseAngelfish: {
      const int pile = action - kActAngelfishPile0;
      const bool had_m = d.hand_counts[at(me)][at(kMermaidArch)] >= mermaids_to_win(d, me);
      const int c = pop_discard_top(d, pile);
      ++d.hand_counts[at(me)][at(c)];
      ++d.hand_size[at(me)];
      ++d.peeked_opp_hand[at(opp)][at(c)];
      const bool has_m_now = d.hand_counts[at(me)][at(kMermaidArch)] >= mermaids_to_win(d, me);
      if (!had_m && has_m_now) {
        d.phase = kPhaseMermaids;
      } else {
        resolve_end_action(st, static_cast<EndAction>(d.pending_end_action), rng);
      }
      return;
    }
    case kPhaseMermaids: {
      finish_round(st, kAnnMermaids, rng);
      return;
    }
    case kPhaseKeepEvent: {
      const int chosen_ev = (action - kActKeepEventBase) + 1;
      const int other_ev =
          (chosen_ev == d.player_event[at(me)]) ? d.table_event : d.player_event[at(me)];
      if (other_ev > 0) d.event_discard_mask |= (1 << (other_ev - 1));
      d.player_event[at(me)] = static_cast<std::int8_t>(chosen_ev);
      const int next_starter = ((d.caller >= 0 ? d.caller : d.turn_player) + 1) % kNumPlayers;
      if (rng != nullptr) {
        begin_next_round(st, next_starter, *rng);
      }
      return;
    }
  }
}

}  // namespace

void SeaSaltRules::do_action_fast_impl(IGameState& state, ActionId action,
                                       std::mt19937_64& rng) const {
  auto& st = checked_cast<SeaSaltState>(state);
  apply_action_common(st, action, &rng);
}

UndoToken SeaSaltRules::do_action_deterministic_impl(IGameState& state, ActionId action) const {
  auto& st = checked_cast<SeaSaltState>(state);
  st.undo_stack.push_back(SeaSaltState::UndoSnapshot{st.data, st.viz_});
  apply_action_common(st, action, nullptr);
  return UndoToken{};
}

void SeaSaltRules::undo_action_impl(IGameState& state, const UndoToken& /*token*/) const {
  auto& st = checked_cast<SeaSaltState>(state);
  if (st.undo_stack.empty()) return;
  auto snap = std::move(st.undo_stack.back());
  st.undo_stack.pop_back();
  st.data = snap.data;
  st.viz_ = std::move(snap.viz);
}

}  // namespace board_ai::seasalt
