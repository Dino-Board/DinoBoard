#include "castlecombo_heuristic.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

#include "../games/castlecombo/castlecombo_data.h"
#include "../games/castlecombo/castlecombo_rules.h"

namespace board_ai::castlecombo {

namespace {

inline std::size_t uz(int i) noexcept { return static_cast<std::size_t>(i); }

// Estimates immediate VP payoff of card `cell` effects (used for armed Padlocks
// and adjacent Art Forger / Fortune Teller targets).
double eval_cell_effects_vp(const CastleComboState& st, int player, int cell,
                            double gold_val, double key_val, int rem_turns,
                            bool allow_adj) {
  const int cid = st.face_up_card(player, cell);
  if (cid < 0) return 0.0;
  const CardDef& def = card_def(cid);

  auto eval_eff = [&](const ImmediateEffect& ef) -> double {
    switch (ef.type) {
      case EffectType::kEffNone:
        return 0.0;
      case EffectType::kEffGain: {
        const double unit =
            (ef.resource == ResourceType::kResGold) ? gold_val : key_val;
        if (ef.recipient == RecipientType::kRecipOpponents) {
          return -unit * ef.amount;
        }
        const double opp_tax =
            (ef.recipient == RecipientType::kRecipEveryone) ? 0.55 : 0.0;
        return unit * ef.amount * (1.0 - opp_tax);
      }
      case EffectType::kEffGainPer: {
        const double unit =
            (ef.resource == ResourceType::kResGold) ? gold_val : key_val;
        const int cur_cnt = eval_condition(st, player, cell, ef.cond);
        const double future_cnt =
            cur_cnt + 0.30 * static_cast<double>(rem_turns);
        return unit * ef.amount * future_cnt;
      }
      case EffectType::kEffDiscardMarketCard: {
        const double unit =
            (ef.resource == ResourceType::kResGold) ? gold_val : key_val;
        int best_c = 0;
        const int rlen = st.river_len(ef.target_deck);
        for (int s = 0; s < rlen; ++s) {
          const int rcid = st.river_card(ef.target_deck, s);
          if (rcid >= 0) best_c = std::max(best_c, static_cast<int>(card_def(rcid).cost));
        }
        return unit * (best_c > 0 ? static_cast<double>(best_c) : 4.5);
      }
      case EffectType::kEffAddGoldToEachPurse: {
        int total_add = 0;
        for (int c = 0; c < kGridCells; ++c) {
          const int pcid = st.face_up_card(player, c);
          if (pcid >= 0 && card_def(pcid).is_purse()) {
            const int room = std::max(
                0, static_cast<int>(card_def(pcid).purse_capacity) -
                       static_cast<int>(st.grid_purse_gold[uz(player)][uz(c)]));
            total_add += std::min<int>(ef.amount, room);
          }
        }
        return 2.0 * static_cast<double>(total_add) +
               (rem_turns >= 3 ? 0.65 * static_cast<double>(ef.amount) : 0.0);
      }
      case EffectType::kEffFillTwoPurses: {
        int top1 = 0;
        int top2 = 0;
        for (int c = 0; c < kGridCells; ++c) {
          const int pcid = st.face_up_card(player, c);
          if (pcid >= 0 && card_def(pcid).is_purse()) {
            const int room = std::max(
                0, static_cast<int>(card_def(pcid).purse_capacity) -
                       static_cast<int>(st.grid_purse_gold[uz(player)][uz(c)]));
            if (room >= top1) {
              top2 = top1;
              top1 = room;
            } else if (room > top2) {
              top2 = room;
            }
          }
        }
        return 2.0 * static_cast<double>(top1 + top2);
      }
      case EffectType::kEffRefreshMarketRow: {
        int best_k = 0;
        if (ef.amount > 0 && ef.resource == ResourceType::kResKeys) {
          for (int loc = 0; loc < 2; ++loc) {
            const DeckType dk = static_cast<DeckType>(loc);
            const int rlen = st.river_len(dk);
            int k = 0;
            for (int i = 0; i < rlen; ++i) {
              k += ef.amount *
                   count_refresh_bonus_on_card(st.river_card(dk, i), ef.cond);
            }
            best_k = std::max(best_k, k);
          }
        }
        return 0.60 + static_cast<double>(best_k) * key_val;
      }
      case EffectType::kEffActivateAdjacent: {
        if (!allow_adj) return 0.0;
        constexpr int kDr[4] = {-1, 1, 0, 0};
        constexpr int kDc[4] = {0, 0, -1, 1};
        const int r = cell / kGridCols;
        const int c = cell % kGridCols;
        double best_nb = 0.0;
        for (int di = 0; di < 4; ++di) {
          const int nr = r + kDr[di];
          const int nc = c + kDc[di];
          if (nr < 0 || nr >= kGridRows || nc < 0 || nc >= kGridCols) continue;
          const int nb = nr * kGridCols + nc;
          const int ncid = st.face_up_card(player, nb);
          if (ncid < 0) continue;
          const CardDef& nd = card_def(ncid);
          if (nd.ability_kind == AbilityKind::kDiscount || nd.num_effects <= 0) {
            continue;
          }
          bool has_adj = false;
          for (int ei = 0; ei < nd.num_effects; ++ei) {
            if (nd.immediate_effects[uz(ei)].type ==
                EffectType::kEffActivateAdjacent) {
              has_adj = true;
              break;
            }
          }
          if (has_adj) continue;
          best_nb = std::max(
              best_nb,
              eval_cell_effects_vp(st, player, nb, gold_val, key_val, rem_turns,
                                   false));
        }
        return best_nb;
      }
    }
    return 0.0;
  };

  if (def.resolve_mode == ResolveMode::kResolveChooseOne &&
      def.num_effects >= 2) {
    return std::max(eval_eff(def.immediate_effects[0]),
                    eval_eff(def.immediate_effects[1]));
  }
  double trig = 0.0;
  for (int i = 0; i < def.num_effects; ++i) {
    trig += eval_eff(def.immediate_effects[uz(i)]);
  }
  return trig;
}

// Estimates the immediate VP-equivalent payoff of unlocking an armed Padlock
// at `cell` in future turns (compared against its effective endgame Key floor).
double estimate_armed_lock_option_value(const CastleComboState& st, int player,
                                        int cell, double gold_val,
                                        double key_val, int key_vp_multipliers,
                                        int rem_turns) {
  const int cid = st.face_up_card(player, cell);
  if (cid < 0) return 0.0;
  const CardDef& def = card_def(cid);
  if (!def.is_lock() || st.grid_lock_key[uz(player)][uz(cell)] <= 0) {
    return 0.0;
  }
  const double trig = eval_cell_effects_vp(st, player, cell, gold_val, key_val,
                                           rem_turns, true);
  // Unspent padlock key already scores (1 + key_vp_multipliers) VP in compute_score_breakdown.
  const double key_loss_floor =
      1.0 + static_cast<double>(key_vp_multipliers) + 0.15;
  return std::max(0.0, trig - key_loss_floor) * 0.72;
}

double evaluate_single_player(const CastleComboState& st, int player) {
  const auto pu = uz(player);
  if (st.is_terminal()) {
    return static_cast<double>(st.final_vp[pu]) +
           0.01 * static_cast<double>(st.leftover_gold[pu]);
  }

  const int tab_cnt = st.tableau_count[pu];
  const int rem_turns = std::max(0, kGridCells - tab_cnt);
  const double rem_frac = static_cast<double>(rem_turns) / 9.0;

  const ScoreBreakdown bd = st.compute_score_breakdown(player);
  double score = 0.0;
  for (int v : bd) score += static_cast<double>(v);

  int open_purse_room = 0;
  int facedown_cnt = 0;
  int key_vp_multipliers = 0;
  bool has_facedown_scorer = false;
  for (int cell = 0; cell < kGridCells; ++cell) {
    const CellState cs = st.cell_state_enum(player, cell);
    if (cs == CellState::kCellFaceDown) {
      ++facedown_cnt;
      continue;
    }
    if (cs != CellState::kCellFaceUp) continue;
    const int cid = st.face_up_card(player, cell);
    if (cid < 0) continue;
    const CardDef& def = card_def(cid);
    if (def.is_purse()) {
      open_purse_room += std::max(
          0, static_cast<int>(def.purse_capacity) -
                 static_cast<int>(st.grid_purse_gold[pu][uz(cell)]));
    }
    if (def.scoring_rule.type == ScoringType::kScorePer &&
        def.scoring_rule.cond.kind == ConditionKind::kCondKeys) {
      key_vp_multipliers += def.scoring_rule.points;
    }
    if (def.scoring_rule.cond.kind == ConditionKind::kCondFaceDownCards &&
        def.scoring_rule.type != ScoringType::kScoreIfMissing) {
      has_facedown_scorer = true;
    }
  }

  // Gold & purse headroom:
  // compute_score_breakdown already credits min(open_purse_room, gold) * >=2 VP.
  // Taper early wallet-in-purse credit to ~1.2 VP so gold remains spendable early,
  // and value unallocated gold from 0.95 VP early down to 0.15 VP tiebreaker on Round 9.
  const double gold_val = 0.15 + 0.80 * rem_frac;
  const int wallet_gold = st.gold[pu];
  const int alloc_purse_gold = std::min(open_purse_room, wallet_gold);
  const int unalloc_gold = std::max(0, wallet_gold - open_purse_room);
  const int unfilled_room = std::max(0, open_purse_room - alloc_purse_gold);

  score -= 0.80 * rem_frac * static_cast<double>(alloc_purse_gold);
  score += static_cast<double>(unalloc_gold) * gold_val;
  score += 0.42 * rem_frac * static_cast<double>(unfilled_room);

  // Key flexibility bonus above the effective endgame key score.
  const double key_val = 1.0 + static_cast<double>(key_vp_multipliers) + 0.30 * rem_frac;
  score += 0.30 * rem_frac * static_cast<double>(st.keys[pu]);

  // Passive recruitment discount tempo bonus: (9 - tableau_count) * 0.9 scaled by banner coverage.
  const int disc_c = st.recruitment_discount(player, DeckType::kCastle);
  const int disc_v = st.recruitment_discount(player, DeckType::kVillage);
  const double eff_disc =
      0.72 * std::max(disc_c, disc_v) + 0.28 * std::min(disc_c, disc_v);
  score += eff_disc * static_cast<double>(rem_turns) * 0.90;

  std::array<int, kGridCells> per_cell_pos_best{};
  std::array<int, kGridCells> per_cell_pos_shifts{};
  if (rem_turns > 0) {
    compute_best_joint_pos_vp(st, player, &per_cell_pos_best,
                              &per_cell_pos_shifts);
  }

  // Per-card unrealized synergy, joint shifting-grid pos_mask reachability & armed Padlock value.
  for (int cell = 0; cell < kGridCells; ++cell) {
    const int cid = st.face_up_card(player, cell);
    if (cid < 0) continue;
    const CardDef& def = card_def(cid);
    const ScoringRule& sr = def.scoring_rule;

    if (def.is_lock() && st.grid_lock_key[pu][uz(cell)] > 0) {
      score += estimate_armed_lock_option_value(
          st, player, cell, gold_val, key_val, key_vp_multipliers, rem_turns);
    }

    switch (sr.type) {
      case ScoringType::kScorePosition: {
        if (rem_turns > 0 && sr.points > 0) {
          const int cur_vp =
              (((sr.pos_mask >> static_cast<unsigned>(cell)) & 1u) != 0u)
                  ? sr.points
                  : 0;
          const int best_vp = per_cell_pos_best[uz(cell)];
          if (best_vp > cur_vp) {
            const int msh = per_cell_pos_shifts[uz(cell)];
            const double discount = std::max(0.45, 0.82 - 0.10 * msh);
            score += discount * static_cast<double>(best_vp - cur_vp);
          } else if (best_vp < cur_vp) {
            score -= static_cast<double>(cur_vp - best_vp);
          } else if (cur_vp == 0) {
            score -= 0.35 * static_cast<double>(sr.points);
          }
        }
        break;
      }
      case ScoringType::kScorePer:
        if (rem_turns > 0 && sr.points > 0 &&
            sr.cond.kind != ConditionKind::kCondEmptySpaces &&
            sr.cond.kind != ConditionKind::kCondMissingShieldTypes) {
          const double area_scale =
              (sr.cond.area == AreaScope::kAreaTableau) ? 0.32 : 0.16;
          score += rem_frac * area_scale * std::min<int>(sr.points, 5) * 2.2;
        }
        break;
      case ScoringType::kScoreIfPresent:
        if (rem_turns > 0 &&
            eval_condition(st, player, cell, sr.cond) == 0) {
          score += 0.40 * rem_frac * static_cast<double>(sr.points);
        }
        break;
      case ScoringType::kScoreSumPrintedCosts:
        if (rem_turns > 0) {
          score += 1.45 * rem_frac * static_cast<double>(sr.points);
        }
        break;
      case ScoringType::kScorePurse:
      case ScoringType::kScoreIfMissing:
        break;
    }
  }

  // Face-down cards sacrifice a 3x3 slot permanently (no shields, banner, or scroll).
  if (!has_facedown_scorer && facedown_cnt > 0) {
    score -= 1.40 * static_cast<double>(facedown_cnt);
  }

  return score;
}

}  // namespace

double evaluate_castlecombo_position(const CastleComboState& st, int seat) {
  const int n = st.num_players();
  if (st.is_terminal()) {
    const auto winners = st.winners();
    const bool won =
        std::find(winners.begin(), winners.end(), seat) != winners.end();
    double best_opp = -1e9;
    for (int p = 0; p < n; ++p) {
      if (p != seat) {
        best_opp = std::max(
            best_opp, static_cast<double>(st.final_vp[uz(p)]) +
                          0.01 * static_cast<double>(st.leftover_gold[uz(p)]));
      }
    }
    const double my_v = static_cast<double>(st.final_vp[uz(seat)]) +
                        0.01 * static_cast<double>(st.leftover_gold[uz(seat)]);
    const double margin = my_v - best_opp;
    if (won && winners.size() == 1u) return 500.0 + margin;
    if (won) return margin;
    return -500.0 + margin;
  }

  const double my_v = evaluate_single_player(st, seat);
  double best_opp = -std::numeric_limits<double>::infinity();
  for (int p = 0; p < n; ++p) {
    if (p != seat) {
      best_opp = std::max(best_opp, evaluate_single_player(st, p));
    }
  }
  return my_v - 0.88 * best_opp;
}

namespace {

int intact_if_missing_points(const CastleComboState& st, int player) {
  int pts = 0;
  for (int cell = 0; cell < kGridCells; ++cell) {
    const int cid = st.face_up_card(player, cell);
    if (cid < 0) continue;
    const ScoringRule& sr = card_def(cid).scoring_rule;
    if (sr.type == ScoringType::kScoreIfMissing &&
        eval_condition(st, player, cell, sr.cond) == 0) {
      pts += sr.points;
    }
  }
  return pts;
}

double estimate_card_vp_delta_for_player(const CastleComboState& st, int player,
                                         int cid, bool require_affordable) {
  if (cid < 0 || cid >= kNumTotalCards || player < 0 ||
      player >= st.num_players() || st.tableau_count[uz(player)] >= kGridCells) {
    return 0.0;
  }
  const int net_cost = st.discounted_cost(player, cid);
  const bool affordable = st.gold[uz(player)] >= net_cost;
  if (require_affordable && !affordable) return 0.0;

  const double base = evaluate_single_player(st, player);
  const CardDef& def = card_def(cid);
  double best_delta = -std::numeric_limits<double>::infinity();
  for (int pos = 0; pos < kNumPosSlots; ++pos) {
    if (!st.is_pos_slot_legal(player, pos)) continue;
    CastleComboState tmp = st;
    tmp.undo_stack.clear();
    tmp.gold[uz(player)] = std::max(0, tmp.gold[uz(player)] - net_cost);
    const int placed =
        tmp.place_card_on_grid(player, pos, cid, CellState::kCellFaceUp);
    if (def.is_lock()) {
      tmp.grid_lock_key[uz(player)][uz(placed)] = 1;
    }
    const double delta = evaluate_single_player(tmp, player) - base;
    if (delta > best_delta) best_delta = delta;
  }
  if (best_delta == -std::numeric_limits<double>::infinity()) return 0.0;
  if (!affordable) return std::max(0.0, best_delta) * 0.35;
  return best_delta;
}

double estimate_best_affordable_row_vp(const CastleComboState& st, int player,
                                       DeckType row) {
  if (st.tableau_count[uz(player)] >= kGridCells) return 0.0;
  double best = 0.0;
  // Face-down fallback (+6 Gold, 0 keys)
  for (int pos = 0; pos < kNumPosSlots; ++pos) {
    if (!st.is_pos_slot_legal(player, pos)) continue;
    CastleComboState tmp = st;
    tmp.undo_stack.clear();
    const double base = evaluate_single_player(tmp, player);
    tmp.gold[uz(player)] += kFaceDownGold;
    tmp.place_card_on_grid(player, pos, kFaceDownUnknownDeck,
                           CellState::kCellFaceDown);
    best = std::max(best, evaluate_single_player(tmp, player) - base);
    break;
  }
  const int rlen = st.river_len(row);
  for (int s = 0; s < rlen; ++s) {
    const int cid = st.river_card(row, s);
    if (cid >= 0) {
      best = std::max(
          best, estimate_card_vp_delta_for_player(st, player, cid, true));
    }
  }
  return best;
}

double eval_continuation(CastleComboState& sim, const IGameRules& rules,
                         int root_seat, int sub_depth,
                         bool allow_turn_recruit) {
  if (sim.is_terminal() || sub_depth <= 0 ||
      sim.current_player() != root_seat) {
    double v = evaluate_castlecombo_position(sim, root_seat);
    if (!sim.is_terminal() && sim.num_players() == 2 &&
        sim.current_player() != root_seat && sim.phase == Phase::kPhaseTurn) {
      const int opp = 1 - root_seat;
      if (sim.keys[uz(opp)] == 0) {
        const double opp_best_post =
            estimate_best_affordable_row_vp(sim, opp, sim.messenger);
        const double opp_best_alt = estimate_best_affordable_row_vp(
            sim, opp, opposite_deck(sim.messenger));
        const double opp_forced_bad_row_delta = opp_best_post - opp_best_alt;
        v += -0.55 * opp_forced_bad_row_delta;
      }
    }
    return v;
  }
  if (sim.phase == Phase::kPhaseTurn && !allow_turn_recruit) {
    return evaluate_castlecombo_position(sim, root_seat);
  }

  const auto legals = rules.legal_actions(sim);
  if (legals.empty()) return evaluate_castlecombo_position(sim, root_seat);

  double best = -std::numeric_limits<double>::infinity();
  const bool in_turn = (sim.phase == Phase::kPhaseTurn);
  for (ActionId a : legals) {
    if (in_turn && a >= kActMoveMessenger) continue;
    const UndoToken tok = rules.do_action_deterministic(sim, a);
    const double v = eval_continuation(sim, rules, root_seat, sub_depth - 1,
                                       in_turn ? false : allow_turn_recruit);
    rules.undo_action(sim, tok);
    if (v > best) best = v;
  }
  if (best == -std::numeric_limits<double>::infinity()) {
    return evaluate_castlecombo_position(sim, root_seat);
  }
  return best;
}

// Public-only expected value of spending 1 Key on kActRefreshRow.
// Never reads hidden castle_deck / village_deck arrays.
double evaluate_refresh_row_action(const CastleComboState& st,
                                   const IGameRules& rules, int me) {
  const DeckType loc = st.messenger;
  std::array<bool, kNumTotalCards> seen{};
  auto mark = [&](int cid) {
    if (cid >= 0 && cid < kNumTotalCards) seen[uz(cid)] = true;
  };
  for (int i = 0; i < st.castle_river_len; ++i) mark(st.castle_river[uz(i)]);
  for (int i = 0; i < st.village_river_len; ++i) mark(st.village_river[uz(i)]);
  for (int i = 0; i < st.castle_discard_len; ++i) mark(st.castle_discard[uz(i)]);
  for (int i = 0; i < st.village_discard_len; ++i) mark(st.village_discard[uz(i)]);
  for (int p = 0; p < st.num_players(); ++p) {
    for (int c = 0; c < kGridCells; ++c) {
      if (st.cell_state_enum(p, c) != CellState::kCellEmpty) {
        mark(st.grid_card[uz(p)][uz(c)]);
      }
    }
  }
  const int blen =
      std::clamp(st.known_buried_len, 0, CastleComboState::kMaxFaceDownCards);
  for (int i = 0; i < blen; ++i) {
    mark(st.known_buried_cards[uz(i)]);
  }

  std::vector<int> pool;
  pool.reserve(kMaxDeckSize);
  if (st.deck_len(loc) > 0) {
    const int base_lo =
        (loc == DeckType::kCastle) ? kBaseCastleFirst : kBaseVillageFirst;
    const int base_hi =
        (loc == DeckType::kCastle) ? kBaseCastleLast : kBaseVillageLast;
    for (int cid = base_lo; cid <= base_hi; ++cid) {
      if (!seen[uz(cid)]) pool.push_back(cid);
    }
    if (st.is_expansion()) {
      const int exp_lo =
          (loc == DeckType::kCastle) ? kExpCastleFirst : kExpVillageFirst;
      const int exp_hi =
          (loc == DeckType::kCastle) ? kExpCastleLast : kExpVillageLast;
      for (int cid = exp_lo; cid <= exp_hi; ++cid) {
        if (!seen[uz(cid)]) pool.push_back(cid);
      }
    }
  } else {
    const auto& disc =
        (loc == DeckType::kCastle) ? st.castle_discard : st.village_discard;
    const int dlen = st.discard_len(loc);
    for (int i = 0; i < dlen; ++i) {
      if (disc[uz(i)] >= 0) pool.push_back(disc[uz(i)]);
    }
  }
  if (pool.empty()) return -1e6;

  std::vector<int> legal_pos;
  for (int pos = 0; pos < kNumPosSlots; ++pos) {
    if (st.is_pos_slot_legal(me, pos)) legal_pos.push_back(pos);
  }
  if (legal_pos.empty()) return -1e6;

  // Baseline after spending 1 Key and discarding current river: face-down fallback.
  CastleComboState base = st;
  base.undo_stack.clear();
  --base.keys[uz(me)];
  base.key_spent_this_turn = 1;
  base.discard_entire_river(loc);

  const int k = std::min<int>(10, static_cast<int>(pool.size()));
  std::vector<double> card_vals;
  card_vals.reserve(uz(k));
  for (int idx = 0; idx < k; ++idx) {
    const int cid =
        pool[uz((idx * static_cast<int>(pool.size())) / k)];
    CastleComboState scratch = base;
    auto& r_arr =
        (loc == DeckType::kCastle) ? scratch.castle_river : scratch.village_river;
    int& r_len = (loc == DeckType::kCastle) ? scratch.castle_river_len
                                            : scratch.village_river_len;
    r_arr.fill(kEmptyCard);
    r_arr[0] = static_cast<std::int8_t>(cid);
    r_len = 1;

    double best_card_v = -std::numeric_limits<double>::infinity();
    const bool affordable =
        scratch.gold[uz(me)] >= scratch.discounted_cost(me, cid);
    for (int pos : legal_pos) {
      const ActionId act =
          (affordable ? kActRecruitFaceUpBase : kActRecruitFaceDownBase) + pos;
      const UndoToken tok = rules.do_action_deterministic(scratch, act);
      const double v = eval_continuation(scratch, rules, me, /*sub_depth=*/3,
                                         /*allow_turn_recruit=*/false);
      rules.undo_action(scratch, tok);
      if (v > best_card_v) best_card_v = v;
    }
    card_vals.push_back(best_card_v);
  }

  std::sort(card_vals.begin(), card_vals.end());
  double expected_best_of_3 = 0.0;
  const double denom = static_cast<double>(k * k * k);
  for (int i = 0; i < k; ++i) {
    const double w =
        static_cast<double>((i + 1) * (i + 1) * (i + 1) - i * i * i) / denom;
    expected_best_of_3 += w * card_vals[uz(i)];
  }
  return expected_best_of_3 - 0.55;
}

}  // namespace

HeuristicResult CastleComboRuleHeuristic::pick(
    IGameState& masked_state, const IBeliefTracker* /*tracker*/,
    const IGameRules& rules, std::uint64_t /*rng_seed*/) const {
  const auto& st = checked_cast<CastleComboState>(masked_state);
  const std::vector<ActionId> legals = rules.legal_actions(masked_state);
  HeuristicResult res;
  if (legals.empty()) return res;
  if (legals.size() == 1u) {
    res.actions = legals;
    res.scores = {1.0};
    return res;
  }

  const int me = st.current_player();
  const int before_if_missing = intact_if_missing_points(st, me);

  res.actions = legals;
  res.scores.resize(legals.size(), 0.0);

  CastleComboState sim = st;
  sim.undo_stack.clear();

  for (std::size_t i = 0; i < legals.size(); ++i) {
    const ActionId a = legals[i];
    if (st.phase == Phase::kPhaseTurn && a == kActRefreshRow) {
      res.scores[i] = evaluate_refresh_row_action(st, rules, me);
      continue;
    }

    const bool returns_to_turn =
        (st.phase == Phase::kPhaseTurn) &&
        (a == kActMoveMessenger ||
         (a >= kActUnlockBase && a < kActUnlockBase + kActUnlockCount));

    const UndoToken tok = rules.do_action_deterministic(sim, a);
    const int after_if_missing = intact_if_missing_points(sim, me);
    double val = eval_continuation(sim, rules, me, /*sub_depth=*/4,
                                   /*allow_turn_recruit=*/returns_to_turn);
    rules.undo_action(sim, tok);

    if (after_if_missing < before_if_missing) {
      // Extra margin against breaking an intact ifMissing scroll on near-ties.
      val -= 0.45;
    }
    if (st.phase == Phase::kPhaseTurn) {
      if (a == kActMoveMessenger) {
        val -= 0.35;
      } else if (a >= kActUnlockBase && a < kActUnlockBase + kActUnlockCount) {
        val -= 0.18;
      } else if (a >= kActRecruitFaceDownBase &&
                 a < kActRecruitFaceDownBase + kActRecruitFaceDownCount) {
        const int slot = (a - kActRecruitFaceDownBase) / kNumPosSlots;
        if (slot >= 0 && slot < st.river_len(st.messenger)) {
          const int cid = st.river_card(st.messenger, slot);
          if (st.num_players() == 2) {
            const double opp_card_vp_delta = estimate_card_vp_delta_for_player(
                st, 1 - me, cid, /*require_affordable=*/false);
            val += 0.18 * std::max(0.0, opp_card_vp_delta);
          } else {
            // When recruiting face-down, slightly prefer denying higher-cost cards.
            val += 0.04 * static_cast<double>(card_def(cid).cost);
          }
        }
      }
    }

    res.scores[i] = val;
  }

  return res;
}

}  // namespace board_ai::castlecombo
