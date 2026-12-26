#include "forestshuffle_rules.h"

#include <algorithm>
#include <any>
#include <cmath>
#include <stdexcept>
#include <string>

#include "../../engine/core/viz_runtime.h"

namespace board_ai::forestshuffle {

namespace {

inline std::size_t at(int i) { return static_cast<std::size_t>(i); }

inline int tag_bit_index(std::uint16_t tag_mask) {
  for (int i = 0; i < kNumTags; ++i) {
    if (tag_mask & (1u << i)) return i;
  }
  return -1;
}

inline int played_species(int cid, int side) {
  const int k = kPhysicalCards[at(cid)].kind;
  return kCardKindSpecs[at(k)].species[side];
}

inline int played_tree_sym(int cid, int side) {
  const int k = kPhysicalCards[at(cid)].kind;
  return kCardKindSpecs[at(k)].tree_sym[side];
}

inline bool species_matches_free_arg(int sp, int free_arg) {
  if (free_arg < 0) return false;
  if (free_arg == kFreeArgSqueaker) return is_squeaker_species(sp);
  if (free_arg == kFreeArgSapling) return false;
  if (free_arg < kNumTags) return species_has_tag(sp, static_cast<std::uint16_t>(1u << free_arg));
  return false;
}

void finish_game(ForestShuffleData& d) {
  recompute_scores(d);
  d.terminal = true;
  if (d.scores[0] > d.scores[1]) d.winner = 0;
  else if (d.scores[1] > d.scores[0]) d.winner = 1;
  else d.winner = -1;
}

void enqueue_pending(ForestShuffleData& d, PendingActionType type, int arg = -1) {
  if (d.pending_q_len >= kMaxPendingActions) return;
  d.pending_q_type[at(d.pending_q_len)] = static_cast<std::int8_t>(type);
  d.pending_q_arg[at(d.pending_q_len)] = static_cast<std::int16_t>(arg);
  d.pending_q_len++;
}

void remove_pending_at(ForestShuffleData& d, int idx) {
  for (int i = idx; i + 1 < d.pending_q_len; ++i) {
    d.pending_q_type[at(i)] = d.pending_q_type[at(i + 1)];
    d.pending_q_arg[at(i)] = d.pending_q_arg[at(i + 1)];
  }
  if (d.pending_q_len > 0) {
    d.pending_q_len--;
    d.pending_q_type[at(d.pending_q_len)] = kPendNone;
    d.pending_q_arg[at(d.pending_q_len)] = -1;
  }
}

void clear_clearing_to_discard(ForestShuffleData& d) {
  for (int c = 0; c < kNumCards; ++c) {
    if (d.clearing[at(c)] == 1) {
      d.clearing[at(c)] = 0;
      d.discard_public[at(c)] = 1;
    }
  }
  d.clearing_count = 0;
}

void clear_clearing_if_full(ForestShuffleData& d) {
  if (d.clearing_count >= kClearingLimit) clear_clearing_to_discard(d);
}

int pick_card_from_deck(ForestShuffleData& d) {
  while (d.deck_size > 0) {
    const int cid = d.deck[at(--d.deck_size)];
    d.deck[at(d.deck_size)] = -1;
    if (is_winter_card(cid)) {
      d.winter_revealed++;
      if (d.winter_revealed >= kNumWinterCards) {
        finish_game(d);
        return -1;
      }
      continue;
    }
    return cid;
  }
  finish_game(d);
  return -1;
}

bool draw_one_to_hand(ForestShuffleData& d, int p) {
  if (d.terminal) return false;
  if (d.hand_count[at(p)] >= kHandLimit) return false;
  const int cid = pick_card_from_deck(d);
  if (cid < 0) return false;
  d.hand_cards[at(p)][at(cid)] = 1;
  d.hand_count[at(p)]++;
  return true;
}

bool trigger_draw(ForestShuffleData& d, int p) {
  if (d.terminal) return false;
  if (d.pending_play_mode == kPlayMole) {
    if (d.pending_mole_draws < 100) d.pending_mole_draws++;
    return true;
  }
  return draw_one_to_hand(d, p);
}

bool flip_card_to_clearing(ForestShuffleData& d) {
  if (d.terminal) return false;
  const int cid = pick_card_from_deck(d);
  if (cid < 0) return false;
  d.clearing[at(cid)] = 1;
  d.clearing_count++;
  return true;
}

void sweep_clearing_to_cave(ForestShuffleData& d, int p) {
  for (int c = 0; c < kNumCards; ++c) {
    if (d.clearing[at(c)] == 1) {
      d.clearing[at(c)] = 0;
      d.cave_public[at(p)][at(c)] = 1;
      d.cave_count[at(p)]++;
    }
  }
  d.clearing_count = 0;
}

void mark_facedown_played(ForestShuffleData& d, int p) {
  for (int c = 0; c < kNumCards; ++c) {
    if (d.hand_known_public[at(p)][at(c)] == 1) {
      d.hand_known_public[at(p)][at(c)] = 0;
      d.hand_maybe_facedown[at(p)][at(c)] = 1;
    }
  }
}

void clear_pending_play(ForestShuffleData& d) {
  d.pending_card_id = -1;
  d.pending_card_kind = -1;
  d.pending_side = -1;
  d.pending_tree_idx = -1;
  d.pending_pay_left = 0;
  d.pending_pay_min_kind = 0;
  d.pending_bonus_ok = 1;
  d.pending_paid_count = 0;
}

bool can_play_any_free_arg(const ForestShuffleData& d, int p, int free_arg) {
  if (free_arg == kFreeArgSapling) {
    if (d.tree_count[at(p)] >= kMaxTreesPerPlayer) return false;
    for (int c = 0; c < kNumCards; ++c) {
      if (d.hand_cards[at(p)][at(c)] == 1 && d.vole_allowed[at(p)][at(c)] == 1) return true;
    }
    return false;
  }
  for (int c = 0; c < kNumCards; ++c) {
    if (d.hand_cards[at(p)][at(c)] != 1) continue;
    const int k = kPhysicalCards[at(c)].kind;
    if (k < 0) continue;
    const auto& ks = kCardKindSpecs[at(k)];
    if (ks.type == kCardTree) {
      if (species_matches_free_arg(ks.species[0], free_arg) && d.tree_count[at(p)] < kMaxTreesPerPlayer) return true;
    } else {
      for (int side = 0; side < 2; ++side) {
        const int sp = ks.species[side];
        if (!species_matches_free_arg(sp, free_arg)) continue;
        if (has_eligible_tree(d, p, sp, card_side_slot(ks.type, side))) return true;
      }
    }
  }
  return false;
}

bool can_play_any_paid(const ForestShuffleData& d, int p) {
  if (d.hand_count[at(p)] == 0) return false;
  if (d.tree_count[at(p)] < kMaxTreesPerPlayer) return true;
  for (int c = 0; c < kNumCards; ++c) {
    if (d.hand_cards[at(p)][at(c)] != 1) continue;
    const int k = kPhysicalCards[at(c)].kind;
    if (k < 0) continue;
    const auto& ks = kCardKindSpecs[at(k)];
    if (ks.type == kCardTree) continue;
    for (int side = 0; side < 2; ++side) {
      const int sp = ks.species[side];
      const int cost = kSpeciesSpecs[at(sp)].cost;
      if (d.hand_count[at(p)] - 1 < cost) continue;
      if (has_eligible_tree(d, p, sp, card_side_slot(ks.type, side))) return true;
    }
  }
  return false;
}

void dispatch_pending_or_end_turn(ForestShuffleData& d) {
  if (d.terminal) return;
  const int p = d.current_player;
  d.pending_play_mode = kPlayNormal;
  d.pending_free_arg = -1;
  d.pending_take_left = 0;
  d.pending_take_dest = 0;
  d.pending_take_filter = kTakeFilterAny;
  d.vole_allowed[at(p)].fill(0);

  while (d.pending_q_len > 0) {
    int chosen = -1;
    for (int i = 0; i < d.pending_q_len; ++i) {
      if (d.pending_q_type[at(i)] != kPendPlayAgain) {
        chosen = i;
        break;
      }
    }
    if (chosen < 0) {
      remove_pending_at(d, 0);
      clear_clearing_if_full(d);
      d.phase = kPhaseMain;
      d.turn_number++;
      return;
    }

    const auto ptype = static_cast<PendingActionType>(d.pending_q_type[at(chosen)]);
    const int parg = d.pending_q_arg[at(chosen)];
    remove_pending_at(d, chosen);

    if (ptype == kPendBear) {
      sweep_clearing_to_cave(d, p);
      recompute_scores(d);
      continue;
    }
    if (ptype == kPendDiscardClearing) {
      clear_clearing_to_discard(d);
      continue;
    }
    if (ptype == kPendTakeClearing) {
      const int count = parg & 0xF;
      const int dest_cave = (parg >> 4) & 1;
      const int filter_mode = (parg >> 5) & 0x7;

      // Count matching cards in clearing
      std::vector<int> matching;
      for (int c = 0; c < kNumCards; ++c) {
        if (d.clearing[at(c)] == 1 && card_matches_take_filter(c, filter_mode)) {
          matching.push_back(c);
        }
      }
      if (matching.empty()) continue;

      if (filter_mode != kTakeFilterAny && count == 0) {
        // Automatic sweep of all matching cards (Beehive -> cave, Mosquito -> hand capped by 10)
        if (dest_cave == 1) {
          for (int c : matching) {
            d.clearing[at(c)] = 0;
            d.clearing_count--;
            d.cave_public[at(p)][at(c)] = 1;
            d.cave_count[at(p)]++;
          }
          recompute_scores(d);
          continue;
        } else {
          const int room = kHandLimit - d.hand_count[at(p)];
          if (room <= 0) continue;
          if (static_cast<int>(matching.size()) <= room) {
            for (int c : matching) {
              d.clearing[at(c)] = 0;
              d.clearing_count--;
              d.hand_cards[at(p)][at(c)] = 1;
              d.hand_known_public[at(p)][at(c)] = 1;
              d.hand_count[at(p)]++;
            }
            continue;
          }
          // More matching bats than hand room -> let player choose up to `room` bats!
          d.phase = kPhaseTakeClearing;
          d.pending_take_left = static_cast<std::int8_t>(room);
          d.pending_take_dest = 0;
          d.pending_take_filter = static_cast<std::int8_t>(filter_mode);
          return;
        }
      }

      // Interactive selection of up to `limit` cards from clearing
      int limit = count;
      if (dest_cave == 0) limit = std::min(limit, kHandLimit - d.hand_count[at(p)]);
      if (limit <= 0) continue;
      d.phase = kPhaseTakeClearing;
      d.pending_take_left = static_cast<std::int8_t>(limit);
      d.pending_take_dest = static_cast<std::int8_t>(dest_cave);
      d.pending_take_filter = static_cast<std::int8_t>(filter_mode);
      return;
    }
    if (ptype == kPendRaccoon) {
      if (d.hand_count[at(p)] == 0) continue;
      d.phase = kPhaseRaccoon;
      d.pending_raccoon_placed = 0;
      d.raccoon_min_kind[at(p)] = 0;
      return;
    }
    if (ptype == kPendFreePlay) {
      if (!can_play_any_free_arg(d, p, parg)) continue;
      d.phase = kPhaseFreePlay;
      d.pending_play_mode = kPlayFreeOne;
      d.pending_free_arg = static_cast<std::int16_t>(parg);
      return;
    }
    if (ptype == kPendFreePlayAll) {
      if (parg == kFreeArgSapling) {
        // Snapshot hand cards at start of Water Vole effect (BGA infinite-loop guard)
        d.vole_allowed[at(p)] = d.hand_cards[at(p)];
      }
      if (!can_play_any_free_arg(d, p, parg)) {
        d.vole_allowed[at(p)].fill(0);
        continue;
      }
      d.phase = kPhaseFreePlayAll;
      d.pending_play_mode = kPlayFreeAll;
      d.pending_free_arg = static_cast<std::int16_t>(parg);
      return;
    }
    if (ptype == kPendMole) {
      if (!can_play_any_paid(d, p)) continue;
      d.phase = kPhaseMole;
      d.pending_play_mode = kPlayMole;
      d.pending_mole_draws = 0;
      return;
    }
  }

  clear_clearing_if_full(d);
  d.current_player = static_cast<std::int8_t>(1 - d.current_player);
  d.phase = kPhaseMain;
  d.turn_number++;
}

void finish_mole_phase(ForestShuffleData& d) {
  const int p = d.current_player;
  const int draws = d.pending_mole_draws;
  d.pending_mole_draws = 0;
  d.pending_play_mode = kPlayNormal;
  for (int i = 0; i < draws; ++i) {
    if (!draw_one_to_hand(d, p)) {
      if (d.terminal) return;
      break;
    }
  }
  dispatch_pending_or_end_turn(d);
}

// Trigger already-placed passive draw effects (Mushrooms + Woodland Edge Shrubs!)
void trigger_passives(ForestShuffleData& d, int p, int sp, SlotPos slot, int target_tree_idx) {
  const bool on_real_tree =
      (slot == kSlotTree || slot == kSlotSapling)
          ? is_real_tree_species(sp)
          : (target_tree_idx >= 0 && is_real_tree_species(d.tree_species[at(p)][at(target_tree_idx)]));

  const int ntrees = d.tree_count[at(p)];
  for (int t = 0; t < ntrees; ++t) {
    // 1. Shrub passives (Blackthorn -> Butterfly, Common Hazel -> Bat, Sambucus -> Plant)
    const int tsp = d.tree_species[at(p)][at(t)];
    if (tsp == kSpBlackthorn && species_has_tag(sp, kTagButterfly)) {
      trigger_draw(d, p);
    } else if (tsp == kSpCommonHazel && species_has_tag(sp, kTagBat)) {
      trigger_draw(d, p);
    } else if (tsp == kSpSambucus && species_has_tag(sp, kTagPlant)) {
      trigger_draw(d, p);
    }
    if (d.terminal) return;

    // 2. Mushroom passives on bottom slots
    const int bc = d.slot_bot_count[at(p)][at(t)];
    for (int i = 0; i < bc; ++i) {
      const int cid = d.slot_bot_cards[at(p)][at(t)][at(i)];
      const int msp = played_species(cid, 1);
      if (msp == kSpChanterelle && (species_has_tag(sp, kTagTree) || slot == kSlotSapling)) {
        trigger_draw(d, p);
      } else if (msp == kSpFlyAgaric && species_has_tag(sp, kTagPaw)) {
        trigger_draw(d, p);
      } else if (msp == kSpParasolMushroom && slot == kSlotBottom && on_real_tree) {
        trigger_draw(d, p);
      } else if (msp == kSpPennyBun && slot == kSlotTop && on_real_tree) {
        trigger_draw(d, p);
      } else if (msp == kSpCraterellusCornucopiodes && species_has_tag(sp, kTagMountain)) {
        trigger_draw(d, p);
      }
      if (d.terminal) return;
    }
  }
}

void place_pending_card_on_table(ForestShuffleData& d, int p) {
  const int cid = d.pending_card_id;
  const int k = d.pending_card_kind;
  const int side = d.pending_side;
  const auto& ks = kCardKindSpecs[at(k)];
  const SlotPos slot = card_side_slot(ks.type, side);
  if (slot == kSlotTree) {
    const int t = d.tree_count[at(p)]++;
    d.tree_species[at(p)][at(t)] = ks.species[0];
    d.tree_faceup_card[at(p)][at(t)] = static_cast<std::int16_t>(cid);
    d.tree_sapling_card[at(p)][at(t)] = -1;
  } else {
    const int t = d.pending_tree_idx;
    if (slot == kSlotTop) {
      const int c = d.slot_top_count[at(p)][at(t)]++;
      d.slot_top_cards[at(p)][at(t)][at(c)] = static_cast<std::int16_t>(cid);
    } else if (slot == kSlotBottom) {
      const int c = d.slot_bot_count[at(p)][at(t)]++;
      d.slot_bot_cards[at(p)][at(t)][at(c)] = static_cast<std::int16_t>(cid);
    } else if (slot == kSlotLeft) {
      const int c = d.slot_left_count[at(p)][at(t)]++;
      d.slot_left_cards[at(p)][at(t)][at(c)] = static_cast<std::int16_t>(cid);
    } else if (slot == kSlotRight) {
      const int c = d.slot_right_count[at(p)][at(t)]++;
      d.slot_right_cards[at(p)][at(t)][at(c)] = static_cast<std::int16_t>(cid);
    }
  }
}

void execute_species_effect(ForestShuffleData& d, int p, int sp) {
  switch (sp) {
    case kSpBeech:
    case kSpBirch:
    case kSpPinusCembra:
    case kSpBeechMarten:
    case kSpCorvusCorax:
    case kSpGreatSpottedWoodpecker:
    case kSpLeontopodiumNivale:
    case kSpPondTurtle:
    case kSpTawnyOwl:
    case kSpTreeFerns:
      trigger_draw(d, p);
      return;
    case kSpBrownBear:
      if (d.pending_play_mode == kPlayMole) enqueue_pending(d, kPendBear, 0);
      else sweep_clearing_to_cave(d, p);
      return;
    case kSpEurasianJay:
    case kSpCapraIbex:
    case kSpEuropeanBison:
      enqueue_pending(d, kPendPlayAgain, 0);
      return;
    case kSpBarnOwl: {
      const auto sum = summarize_player(d, p);
      if (sum.tag_counts[at(tag_bit_index(kTagBat))] > 0) enqueue_pending(d, kPendPlayAgain, 0);
      return;
    }
    case kSpGnat:
    case kSpMosquito:
      enqueue_pending(d, kPendFreePlayAll, tag_bit_index(kTagBat));
      return;
    case kSpEuropeanWaterVole:
      enqueue_pending(d, kPendFreePlayAll, kFreeArgSapling);
      return;
    case kSpGentiana:
      enqueue_pending(d, kPendFreePlay, tag_bit_index(kTagButterfly));
      return;
    case kSpGreatGreenBushCricket:
      enqueue_pending(d, kPendFreePlay, tag_bit_index(kTagBird));
      return;
    case kSpTetraoUrogallus:
      enqueue_pending(d, kPendFreePlay, tag_bit_index(kTagPlant));
      return;
    case kSpVacciniummyrtillus:
      enqueue_pending(d, kPendFreePlay, tag_bit_index(kTagAmphibian));
      return;
    case kSpGypaetusBarbatus:
      enqueue_pending(d, kPendTakeClearing, pack_take_clearing_arg(2, 1, kTakeFilterAny));
      return;
    case kSpEurasianMagpie:
    case kSpEuropeanWildcat:
      enqueue_pending(d, kPendTakeClearing, pack_take_clearing_arg(1, 0, kTakeFilterAny));
      return;
    case kSpBeehive:
      enqueue_pending(d, kPendTakeClearing, pack_take_clearing_arg(0, 1, kTakeFilterPlantShrubTree));
      return;
    case kSpWildBoarFemale:
      enqueue_pending(d, kPendDiscardClearing, 0);
      return;
    case kSpMole:
      enqueue_pending(d, kPendMole, 0);
      return;
    case kSpRaccoon:
      enqueue_pending(d, kPendRaccoon, 0);
      return;
    case kSpRedFox: {
      const auto sum = summarize_player(d, p);
      for (int i = 0; i < sum.hares_total; ++i) {
        if (!trigger_draw(d, p) || d.terminal) break;
      }
      return;
    }
    case kSpWolf: {
      const auto sum = summarize_player(d, p);
      const int n = sum.tag_counts[at(tag_bit_index(kTagDeer))];
      for (int i = 0; i < n; ++i) {
        if (!trigger_draw(d, p) || d.terminal) break;
      }
      return;
    }
    default:
      return;
  }
}

void execute_species_bonus(ForestShuffleData& d, int p, int sp) {
  switch (sp) {
    case kSpDouglasFir:
    case kSpOak:
    case kSpWolf:
    case kSpCommonNightingale:
    case kSpEuropeanPolecat:
    case kSpEuropeanWaterVole:
      enqueue_pending(d, kPendPlayAgain, 0);
      return;
    case kSpBrownBear:
      trigger_draw(d, p);
      if (!d.terminal) enqueue_pending(d, kPendPlayAgain, 0);
      return;
    case kSpSilverFir:
    case kSpEuropeanBadger:
    case kSpFireSalamander:
      enqueue_pending(d, kPendFreePlay, tag_bit_index(kTagPaw));
      return;
    case kSpLarixDecidua:
      enqueue_pending(d, kPendFreePlay, tag_bit_index(kTagMountain));
      return;
    case kSpBlackthorn:
      enqueue_pending(d, kPendFreePlay, tag_bit_index(kTagButterfly));
      return;
    case kSpCommonHazel:
      enqueue_pending(d, kPendFreePlay, tag_bit_index(kTagBat));
      return;
    case kSpSambucus:
      enqueue_pending(d, kPendFreePlay, tag_bit_index(kTagPlant));
      return;
    case kSpRedDeer:
      enqueue_pending(d, kPendFreePlay, tag_bit_index(kTagDeer));
      return;
    case kSpStagBeetle:
      enqueue_pending(d, kPendFreePlay, tag_bit_index(kTagBird));
      return;
    case kSpWildBoarFemale:
      enqueue_pending(d, kPendFreePlay, kFreeArgSqueaker);
      return;
    case kSpIchthyosauraAlpestris:
      enqueue_pending(d, kPendFreePlay, tag_bit_index(kTagMountain));
      enqueue_pending(d, kPendFreePlay, tag_bit_index(kTagInsect));
      return;
    case kSpEurasianMagpie:
      enqueue_pending(d, kPendTakeClearing, pack_take_clearing_arg(2, 1, kTakeFilterAny));
      return;
    case kSpMosquito:
      enqueue_pending(d, kPendTakeClearing, pack_take_clearing_arg(0, 0, kTakeFilterBat));
      return;
    case kSpFallowDeer:
    case kSpTawnyOwl:
      if (trigger_draw(d, p) && !d.terminal) trigger_draw(d, p);
      return;
    case kSpHedgehog:
    case kSpRoeDeer:
    case kSpPinusCembra:
    case kSpLeontopodiumNivale:
      trigger_draw(d, p);
      return;
    default:
      return;
  }
}

void complete_card_play(ForestShuffleData& d) {
  const int p = d.current_player;
  const int k = d.pending_card_kind;
  const int side = d.pending_side;
  const auto& ks = kCardKindSpecs[at(k)];
  const int sp = ks.species[side];
  const SlotPos slot = card_side_slot(ks.type, side);
  const auto mode = static_cast<PlayMode>(d.pending_play_mode);
  const bool is_free = (mode == kPlayFreeOne || mode == kPlayFreeAll);
  const bool bonus_ok = (!is_free && d.pending_paid_count > 0 && d.pending_bonus_ok == 1);

  // 1. Flip 1 card from deck to clearing ONLY for real trees (NOT shrubs! BGA exact rule).
  if (slot == kSlotTree && is_real_tree_species(sp)) {
    if (!flip_card_to_clearing(d)) {
      place_pending_card_on_table(d, p);
      clear_pending_play(d);
      finish_game(d);
      return;
    }
  }

  // 2. Trigger already-placed passives (mushrooms + shrubs) BEFORE placing card in forest.
  trigger_passives(d, p, sp, slot, d.pending_tree_idx);
  place_pending_card_on_table(d, p);
  if (d.terminal) {
    clear_pending_play(d);
    finish_game(d);
    return;
  }

  // 3. Execute Effect & Bonus (only if not FreePlay).
  if (!is_free) {
    execute_species_effect(d, p, sp);
    if (d.terminal) {
      clear_pending_play(d);
      finish_game(d);
      return;
    }
    if (bonus_ok) {
      execute_species_bonus(d, p, sp);
      if (d.terminal) {
        clear_pending_play(d);
        finish_game(d);
        return;
      }
    }
  }

  recompute_scores(d);
  const int saved_free_arg = d.pending_free_arg;
  clear_pending_play(d);

  // 4. Resume mode or dispatch pending queue.
  if (mode == kPlayFreeAll) {
    if (can_play_any_free_arg(d, p, saved_free_arg)) {
      d.phase = kPhaseFreePlayAll;
      d.pending_play_mode = kPlayFreeAll;
      d.pending_free_arg = static_cast<std::int16_t>(saved_free_arg);
      return;
    }
    dispatch_pending_or_end_turn(d);
    return;
  }
  if (mode == kPlayMole) {
    if (can_play_any_paid(d, p)) {
      d.phase = kPhaseMole;
      d.pending_play_mode = kPlayMole;
      return;
    }
    finish_mole_phase(d);
    return;
  }
  dispatch_pending_or_end_turn(d);
}

void enter_pay_or_complete(ForestShuffleData& d) {
  const int p = d.current_player;
  if (d.pending_pay_left <= 0) {
    complete_card_play(d);
    return;
  }
  if (d.hand_count[at(p)] == d.pending_pay_left) {
    const int target_sym = kCardKindSpecs[at(d.pending_card_kind)].tree_sym[d.pending_side];
    for (int c = 0; c < kNumCards; ++c) {
      if (d.hand_cards[at(p)][at(c)] != 1) continue;
      d.hand_cards[at(p)][at(c)] = 0;
      d.hand_known_public[at(p)][at(c)] = 0;
      d.hand_maybe_facedown[at(p)][at(c)] = 0;
      d.clearing[at(c)] = 1;
      d.clearing_count++;
      d.pending_paid_count++;
      if (!card_has_tree_sym(c, target_sym)) d.pending_bonus_ok = 0;
    }
    d.hand_count[at(p)] = 0;
    d.pending_pay_left = 0;
    complete_card_play(d);
    return;
  }
  d.phase = kPhasePay;
  d.pending_pay_min_kind = 0;
}

}  // namespace

bool card_matches_take_filter(int cid, int filter_mode) {
  if (filter_mode == kTakeFilterAny) return true;
  if (filter_mode == kTakeFilterPlantShrubTree) return card_has_any_tag(cid, kTagPlant | kTagShrub | kTagTree);
  if (filter_mode == kTakeFilterBat) return card_has_any_tag(cid, kTagBat);
  return true;
}

bool can_place_on_tree(const ForestShuffleData& d, int p, int t, int sp, SlotPos slot) {
  if (t < 0 || t >= d.tree_count[at(p)]) return false;
  if (slot == kSlotTop) {
    const int tc = d.slot_top_count[at(p)][at(t)];
    if (tc == 0) return true;
    // Urtica (Stinging Nettle) on bottom of this tree/shrub allows stacking any number of Butterflies on top!
    if (species_has_tag(sp, kTagButterfly) && tc < kMaxTopStack) {
      bool has_urtica = false;
      for (int i = 0; i < d.slot_bot_count[at(p)][at(t)]; ++i) {
        if (played_species(d.slot_bot_cards[at(p)][at(t)][at(i)], 1) == kSpUrtica) has_urtica = true;
      }
      if (has_urtica) {
        const int existing_sp = played_species(d.slot_top_cards[at(p)][at(t)][0], 0);
        return species_has_tag(existing_sp, kTagButterfly);
      }
    }
    return false;
  }
  if (slot == kSlotBottom) {
    const int bc = d.slot_bot_count[at(p)][at(t)];
    if (bc == 0) return true;
    if (bc == 1 && sp == kSpCommonToad) {
      return played_species(d.slot_bot_cards[at(p)][at(t)][0], 1) == kSpCommonToad;
    }
    return false;
  }
  if (slot == kSlotLeft) {
    const int lc = d.slot_left_count[at(p)][at(t)];
    if (lc == 0) return true;
    if (sp == kSpEuropeanHare && lc < kMaxHaresPerSlot) {
      return played_species(d.slot_left_cards[at(p)][at(t)][0], 0) == kSpEuropeanHare;
    }
    return false;
  }
  if (slot == kSlotRight) {
    const int rc = d.slot_right_count[at(p)][at(t)];
    if (rc == 0) return true;
    if (sp == kSpEuropeanHare && rc < kMaxHaresPerSlot) {
      return played_species(d.slot_right_cards[at(p)][at(t)][0], 1) == kSpEuropeanHare;
    }
    return false;
  }
  return false;
}

bool has_eligible_tree(const ForestShuffleData& d, int p, int sp, SlotPos slot) {
  for (int t = 0; t < d.tree_count[at(p)]; ++t) {
    if (can_place_on_tree(d, p, t, sp, slot)) return true;
  }
  return false;
}

int count_hand_kind(const ForestShuffleData& d, int p, int kind) {
  int cnt = 0;
  for (int c = 0; c < kNumCards; ++c) {
    if (d.hand_cards[at(p)][at(c)] == 1 && kPhysicalCards[at(c)].kind == kind) cnt++;
  }
  return cnt;
}

int find_lowest_hand_card_of_kind(const ForestShuffleData& d, int p, int kind) {
  for (int c = 0; c < kNumCards; ++c) {
    if (d.hand_cards[at(p)][at(c)] == 1 && kPhysicalCards[at(c)].kind == kind) return c;
  }
  return -1;
}

int find_lowest_clearing_card_of_kind(const ForestShuffleData& d, int kind) {
  for (int c = 0; c < kNumCards; ++c) {
    if (d.clearing[at(c)] == 1 && kPhysicalCards[at(c)].kind == kind) return c;
  }
  return -1;
}

PlayerSummary summarize_player(const ForestShuffleData& d, int p) {
  PlayerSummary s;
  auto add_tags = [&](int sp) {
    s.species_counts[at(sp)]++;
    const std::uint16_t tm = kSpeciesSpecs[at(sp)].tags;
    for (int i = 0; i < kNumTags; ++i) {
      if (tm & (1u << i)) s.tag_counts[at(i)]++;
    }
  };

  std::array<bool, kNumRealTrees> has_real_tree{};
  const int ntrees = d.tree_count[at(p)];

  for (int t = 0; t < ntrees; ++t) {
    const int tsp = d.tree_species[at(p)][at(t)];
    const bool real_tree = is_real_tree_species(tsp);
    add_tags(tsp);
    if (real_tree) {
      s.tree_total++;
      s.effective_trees++;
      if (tsp >= 0 && tsp < kNumRealTrees) {
        has_real_tree[at(tsp)] = true;
        s.tree_sym_counts[at(tsp)]++;
        s.eff_tree_species[at(tsp)]++;
      }
    } else {
      s.shrub_total++;
      // Shrub card also has a printed tree_symbol!
      const int cid = d.tree_faceup_card[at(p)][at(t)];
      if (cid >= 0) {
        const int sym = played_tree_sym(cid, 0);
        if (sym >= 0 && sym < kNumTreeSyms) s.tree_sym_counts[at(sym)]++;
      }
    }

    const int tc = d.slot_top_count[at(p)][at(t)];
    const int bc = d.slot_bot_count[at(p)][at(t)];
    const int lc = d.slot_left_count[at(p)][at(t)];
    const int rc = d.slot_right_count[at(p)][at(t)];
    const int attached = tc + bc + lc + rc;

    if (tc == 0) s.open_top++;
    if (bc == 0) s.open_bot++;
    if (lc == 0) s.open_left++;
    if (rc == 0) s.open_right++;
    if (attached == 0) s.empty_trees++;
    if (real_tree && tc > 0 && bc > 0 && lc > 0 && rc > 0) s.full_4side_real_trees++;

    bool has_urtica = false;
    bool top_is_bfly = false;
    bool has_bat = false;
    bool has_polecat = false;

    for (int i = 0; i < tc; ++i) {
      const int cid = d.slot_top_cards[at(p)][at(t)][at(i)];
      const int sp = played_species(cid, 0);
      const int sym = played_tree_sym(cid, 0);
      add_tags(sp);
      if (sym >= 0 && sym < kNumTreeSyms) s.tree_sym_counts[at(sym)]++;
      if (i == 0 && species_has_tag(sp, kTagButterfly)) top_is_bfly = true;
    }
    for (int i = 0; i < bc; ++i) {
      const int cid = d.slot_bot_cards[at(p)][at(t)][at(i)];
      const int sp = played_species(cid, 1);
      const int sym = played_tree_sym(cid, 1);
      add_tags(sp);
      if (sym >= 0 && sym < kNumTreeSyms) s.tree_sym_counts[at(sym)]++;
      if (real_tree) s.bottom_on_real_trees++;
      if (sp == kSpUrtica) has_urtica = true;
      if (bc == 1 && sp == kSpCommonToad) s.pairable_toad_slots++;
    }
    for (int i = 0; i < lc; ++i) {
      const int cid = d.slot_left_cards[at(p)][at(t)][at(i)];
      const int sp = played_species(cid, 0);
      const int sym = played_tree_sym(cid, 0);
      add_tags(sp);
      if (sym >= 0 && sym < kNumTreeSyms) s.tree_sym_counts[at(sym)]++;
      if (species_has_tag(sp, kTagBat)) has_bat = true;
      if (sp == kSpEuropeanPolecat) has_polecat = true;
      if (sp == kSpVioletCarpenterBee && real_tree) {
        s.effective_trees++;
        if (tsp >= 0 && tsp < kNumRealTrees) s.eff_tree_species[at(tsp)]++;
      }
    }
    for (int i = 0; i < rc; ++i) {
      const int cid = d.slot_right_cards[at(p)][at(t)][at(i)];
      const int sp = played_species(cid, 1);
      const int sym = played_tree_sym(cid, 1);
      add_tags(sp);
      if (sym >= 0 && sym < kNumTreeSyms) s.tree_sym_counts[at(sym)]++;
      if (species_has_tag(sp, kTagBat)) has_bat = true;
      if (sp == kSpEuropeanPolecat) has_polecat = true;
      if (sp == kSpVioletCarpenterBee && real_tree) {
        s.effective_trees++;
        if (tsp >= 0 && tsp < kNumRealTrees) s.eff_tree_species[at(tsp)]++;
      }
    }

    const bool solo_polecat = (has_polecat && attached == 1);
    if (solo_polecat) {
      s.polecat_solo_trees++;
    } else {
      if (tc == 0) s.safe_open_top++;
      if (bc == 0) s.safe_open_bot++;
      if (lc == 0) s.safe_open_left++;
      if (rc == 0) s.safe_open_right++;
    }
    if (real_tree && has_bat) {
      if (lc == 0) s.bat_real_trees_open_l++;
      if (rc == 0) s.bat_real_trees_open_r++;
    }
    if (has_urtica && tc > 0 && tc < kMaxTopStack && top_is_bfly) s.urtica_bfly_top_trees++;
  }

  for (int i = 0; i < kNumRealTrees; ++i) {
    if (has_real_tree[at(i)]) {
      s.distinct_real_trees++;
      s.real_tree_mask |= static_cast<std::uint16_t>(1u << i);
    }
  }
  for (int sp = 0; sp < kNumSpecies; ++sp) {
    if (s.species_counts[at(sp)] == 0) continue;
    if (species_has_tag(sp, kTagPlant)) s.distinct_plants++;
    if (species_has_tag(sp, kTagBird)) s.distinct_birds++;
    if (species_has_tag(sp, kTagBat)) s.distinct_bats++;
    if (species_has_tag(sp, kTagButterfly)) s.distinct_butterflies++;
  }
  s.hares_total = s.species_counts[at(kSpEuropeanHare)] + s.species_counts[at(kSpLepusTimidus)];
  s.squeakers_total = s.species_counts[at(kSpSqueaker)] + s.species_counts[at(kSpSqueakerEdge)];
  s.active_mushrooms = s.tag_counts[at(kTagIdxMushroom)];
  s.safe_open_tb = s.safe_open_top + s.safe_open_bot;
  s.safe_open_lr = s.safe_open_left + s.safe_open_right;
  s.draw_engines = {
      s.species_counts[at(kSpChanterelle)],
      s.species_counts[at(kSpPennyBun)],
      s.species_counts[at(kSpFlyAgaric)],
      s.species_counts[at(kSpParasolMushroom)],
      s.species_counts[at(kSpCraterellusCornucopiodes)],
      s.species_counts[at(kSpSambucus)],
      s.species_counts[at(kSpCommonHazel)],
      s.species_counts[at(kSpBlackthorn)],
  };
  s.active_draw_engines = s.active_mushrooms + s.shrub_total;
  return s;
}

void recompute_scores(ForestShuffleData& d) {
  std::array<PlayerSummary, kNumPlayers> sum = {summarize_player(d, 0), summarize_player(d, 1)};

  const int idx_tree = tag_bit_index(kTagTree);
  const int idx_bird = tag_bit_index(kTagBird);
  const int idx_bfly = tag_bit_index(kTagButterfly);
  const int idx_insect = tag_bit_index(kTagInsect);
  const int idx_plant = tag_bit_index(kTagPlant);
  const int idx_amph = tag_bit_index(kTagAmphibian);
  const int idx_paw = tag_bit_index(kTagPaw);
  const int idx_bat = tag_bit_index(kTagBat);
  const int idx_cloven = tag_bit_index(kTagCloven);
  const int idx_deer = tag_bit_index(kTagDeer);
  const int idx_mtn = tag_bit_index(kTagMountain);
  const int idx_wood = tag_bit_index(kTagWoodland);

  for (int p = 0; p < kNumPlayers; ++p) {
    const int opp = 1 - p;
    const auto& sp_p = sum[at(p)];
    const auto& sp_o = sum[at(opp)];

    int sc_tree = 0;
    int sc_tb = 0;
    int sc_lr = 0;
    const int sc_cave = d.cave_count[at(p)];

    const int ntrees = d.tree_count[at(p)];
    const bool has_most_linden = sp_p.eff_tree_species[at(kSpLinden)] >= sp_o.eff_tree_species[at(kSpLinden)];
    const bool has_most_trees = sp_p.effective_trees >= sp_o.effective_trees;

    // Horse Chestnut set scored ONCE
    if (sp_p.species_counts[at(kSpHorseChestnut)] > 0) {
      const int hc = std::min(7, sp_p.eff_tree_species[at(kSpHorseChestnut)]);
      sc_tree += hc * hc;
    }

    for (int t = 0; t < ntrees; ++t) {
      const int tsp = d.tree_species[at(p)][at(t)];
      const bool real_tree = is_real_tree_species(tsp);
      const int tc = d.slot_top_count[at(p)][at(t)];
      const int bc = d.slot_bot_count[at(p)][at(t)];
      const int lc = d.slot_left_count[at(p)][at(t)];
      const int rc = d.slot_right_count[at(p)][at(t)];
      const int attached = tc + bc + lc + rc;

      switch (tsp) {
        case kSpBeech:
          if (sp_p.eff_tree_species[at(kSpBeech)] >= 4) sc_tree += 5;
          break;
        case kSpBirch:       sc_tree += 1; break;
        case kSpDouglasFir:  sc_tree += 5; break;
        case kSpLinden:      sc_tree += has_most_linden ? 3 : 1; break;
        case kSpOak:
          if (sp_p.distinct_real_trees >= 8) sc_tree += 10;
          break;
        case kSpSilverFir:   sc_tree += attached * 2; break;
        case kSpSycamore:    sc_tree += sp_p.tag_counts[at(idx_tree)]; break;
        case kSpLarixDecidua: sc_tree += 3; break;
        case kSpPinusCembra: sc_tree += sp_p.tag_counts[at(idx_mtn)]; break;
        default: break;
      }

      bool tree_has_bat = false;
      for (int i = 0; i < lc; ++i) {
        if (species_has_tag(played_species(d.slot_left_cards[at(p)][at(t)][at(i)], 0), kTagBat)) tree_has_bat = true;
      }
      for (int i = 0; i < rc; ++i) {
        if (species_has_tag(played_species(d.slot_right_cards[at(p)][at(t)][at(i)], 1), kTagBat)) tree_has_bat = true;
      }

      // --- TOP cards ---
      for (int i = 0; i < tc; ++i) {
        const int sp = played_species(d.slot_top_cards[at(p)][at(t)][at(i)], 0);
        switch (sp) {
          case kSpAquilaChrysaetos:       sc_tb += sp_p.tag_counts[at(idx_paw)] + sp_p.tag_counts[at(idx_amph)]; break;
          case kSpBarnOwl:                sc_tb += 3 * sp_p.tag_counts[at(idx_bat)]; break;
          case kSpBullfinch:              sc_tb += 2 * sp_p.tag_counts[at(idx_insect)]; break;
          case kSpChaffinch:              if (tsp == kSpBeech) sc_tb += 5; break;
          case kSpCommonNightingale:      if (is_shrub_species(tsp)) sc_tb += 5; break;
          case kSpCorvusCorax:            sc_tb += 5; break;
          case kSpEurasianJay:            sc_tb += 3; break;
          case kSpEurasianMagpie:         sc_tb += 3; break;
          case kSpGoshawk:                sc_tb += 3 * sp_p.tag_counts[at(idx_bird)]; break;
          case kSpGreatSpottedWoodpecker: if (has_most_trees) sc_tb += 10; break;
          case kSpGypaetusBarbatus:       sc_tb += d.cave_count[at(p)]; break;
          case kSpRedSquirrel:            if (tsp == kSpOak) sc_tb += 5; break;
          case kSpTawnyOwl:               sc_tb += 5; break;
          default: break;
        }
      }

      // --- BOTTOM cards ---
      for (int i = 0; i < bc; ++i) {
        const int sp = played_species(d.slot_bot_cards[at(p)][at(t)][at(i)], 1);
        switch (sp) {
          case kSpBlackberries:        sc_tb += 2 * sp_p.tag_counts[at(idx_plant)]; break;
          case kSpCommonToad:          if (bc == 2) sc_tb += 5; break;
          case kSpDigitalis: {
            static constexpr int kDig[6] = {0, 1, 3, 6, 10, 15};
            sc_tb += kDig[std::min(5, sp_p.distinct_plants)];
            break;
          }
          case kSpGentiana:            sc_tb += 3 * sp_p.tag_counts[at(idx_bfly)]; break;
          case kSpHedgehog:            sc_tb += 2 * sp_p.tag_counts[at(idx_bfly)]; break;
          case kSpIchthyosauraAlpestris: sc_tb += 2 * sp_p.tag_counts[at(idx_insect)]; break;
          case kSpLeontopodiumNivale:  sc_tb += 3; break;
          case kSpMoss:                if (sp_p.effective_trees >= 10) sc_tb += 10; break;
          case kSpPondTurtle:          sc_tb += 5; break;
          case kSpStagBeetle:          sc_tb += sp_p.tag_counts[at(idx_paw)]; break;
          case kSpTreeFerns:           sc_tb += 6 * sp_p.tag_counts[at(idx_amph)]; break;
          case kSpTreeFrog:            sc_tb += 5 * sp_p.species_counts[at(kSpGnat)]; break;
          case kSpUrtica:              sc_tb += 2 * sp_p.tag_counts[at(idx_bfly)]; break;
          case kSpVacciniummyrtillus:  sc_tb += 2 * sp_p.distinct_birds; break;
          case kSpWildStrawberries:    if (sp_p.distinct_real_trees >= 8) sc_tb += 10; break;
          case kSpWoodAnt:             sc_tb += 2 * sp_p.bottom_on_real_trees; break;
          default: break;
        }
      }

      // --- LEFT & RIGHT cards ---
      auto score_lr_card = [&](int cid, int side) {
        const int sp = played_species(cid, side);
        const int sym = played_tree_sym(cid, side);
        switch (sp) {
          case kSpBarbastelleBat:
          case kSpBechstein:
          case kSpBrownLongEaredBat:
          case kSpGreaterHorseshoeBat:
          case kSpHypsugoSavii:
          case kSpCommonPipistrelle:
            if (sp_p.distinct_bats >= 3) sc_lr += 5;
            break;
          case kSpBeechMarten:         sc_lr += 5 * sp_p.full_4side_real_trees; break;
          case kSpBeehive:             sc_lr += sp_p.tag_counts[at(idx_plant)]; break;
          case kSpCapraIbex:           sc_lr += 10; break;
          case kSpEuropeanBadger:      sc_lr += 2; break;
          case kSpEuropeanBison:       sc_lr += 2 * (sp_p.tree_sym_counts[at(kSymOak)] + sp_p.tree_sym_counts[at(kSymBeech)]); break;
          case kSpEuropeanFatDormouse: if (real_tree && tree_has_bat) sc_lr += 15; break;
          case kSpEuropeanHare:
          case kSpLepusTimidus:        sc_lr += sp_p.hares_total; break;
          case kSpEuropeanPolecat:     if (attached == 1) sc_lr += 10; break;
          case kSpEuropeanWildcat:     sc_lr += sp_p.tag_counts[at(idx_wood)]; break;
          case kSpFallowDeer:          sc_lr += 3 * sp_p.tag_counts[at(idx_cloven)]; break;
          case kSpGnat:
          case kSpMosquito:            sc_lr += sp_p.tag_counts[at(idx_bat)]; break;
          case kSpGreatGreenBushCricket: sc_lr += sp_p.tag_counts[at(idx_insect)]; break;
          case kSpLynx:                if (sp_p.species_counts[at(kSpRoeDeer)] > 0) sc_lr += 10; break;
          case kSpMarmotaMarmota:      sc_lr += 3 * sp_p.distinct_plants; break;
          case kSpRedDeer:             sc_lr += sp_p.tag_counts[at(idx_tree)] + sp_p.tag_counts[at(idx_plant)]; break;
          case kSpRedFox:              sc_lr += 2 * sp_p.hares_total; break;
          case kSpRoeDeer:
          case kSpRupicapraRupicapra:  if (sym >= 0 && sym < kNumTreeSyms) sc_lr += 3 * sp_p.tree_sym_counts[at(sym)]; break;
          case kSpSqueaker:
          case kSpSqueakerEdge:        sc_lr += 1; break;
          case kSpTetraoUrogallus:     sc_lr += sp_p.tag_counts[at(idx_plant)]; break;
          case kSpWildBoar:            if (sp_p.squeakers_total > 0) sc_lr += 10; break;
          case kSpWildBoarFemale:      sc_lr += 10 * sp_p.squeakers_total; break;
          case kSpWolf:                sc_lr += 5 * sp_p.tag_counts[at(idx_deer)]; break;
          default: break;
        }
      };

      for (int i = 0; i < lc; ++i) score_lr_card(d.slot_left_cards[at(p)][at(t)][at(i)], 0);
      for (int i = 0; i < rc; ++i) score_lr_card(d.slot_right_cards[at(p)][at(t)][at(i)], 1);
    }

    // --- Set-scored Top/Bottom species (scored ONCE) ---
    // Butterflies (7 species): [0, 0, 3, 6, 12, 20, 35, 55]
    {
      static constexpr int kBflySp[7] = {
          kSpCamberwellBeauty, kSpLargeTortoiseshell, kSpPeacockButterfly,
          kSpPurpleEmperor, kSpSilverWashedFritillary, kSpParnassiusPhoebus, kSpMapButterfly};
      static constexpr int kBflyPts[8] = {0, 0, 3, 6, 12, 20, 35, 55};
      std::array<int, 7> cnts{};
      int mx = 0;
      for (int i = 0; i < 7; ++i) {
        cnts[at(i)] = sp_p.species_counts[at(kBflySp[i])];
        if (cnts[at(i)] > mx) mx = cnts[at(i)];
      }
      for (int layer = 1; layer <= mx; ++layer) {
        int distinct = 0;
        for (int i = 0; i < 7; ++i) {
          if (cnts[at(i)] >= layer) distinct++;
        }
        sc_tb += kBflyPts[distinct];
      }
    }
    // Fire Salamander: [0, 5, 15, 25]
    {
      static constexpr int kSalPts[4] = {0, 5, 15, 25};
      sc_tb += kSalPts[std::min(3, sp_p.species_counts[at(kSpFireSalamander)])];
    }
    // Fireflies: [0, 0, 10, 15, 20]
    {
      static constexpr int kFfPts[5] = {0, 0, 10, 15, 20};
      sc_tb += kFfPts[std::min(4, sp_p.species_counts[at(kSpFireflies)])];
    }

    d.score_tree[at(p)] = sc_tree;
    d.score_top_bot[at(p)] = sc_tb;
    d.score_left_right[at(p)] = sc_lr;
    d.score_cave[at(p)] = sc_cave;
    d.scores[at(p)] = sc_tree + sc_tb + sc_lr + sc_cave;
  }
}

int estimate_marginal_vp(const ForestShuffleData& d, int p, int sp, int sym, SlotPos slot, int tree_idx) {
  if (slot == kSlotTree && d.tree_count[at(p)] >= kMaxTreesPerPlayer) return 0;
  int chosen_tree = tree_idx;
  if (slot != kSlotTree && slot != kSlotSapling && chosen_tree < 0) {
    int best = -999;
    for (int t = 0; t < d.tree_count[at(p)]; ++t) {
      if (!can_place_on_tree(d, p, t, sp, slot)) continue;
      const int v = estimate_marginal_vp(d, p, sp, sym, slot, t);
      if (v > best) best = v;
    }
    return best == -999 ? 0 : best;
  }
  ForestShuffleData tmp = d;
  const int before_diff = tmp.scores[at(p)] - tmp.scores[at(1 - p)];
  int sample_cid = -1;
  for (int c = 0; c < kNumCards; ++c) {
    const int k = kPhysicalCards[at(c)].kind;
    if (k < 0) continue;
    const auto& ks = kCardKindSpecs[at(k)];
    if (slot == kSlotTree && ks.type == kCardTree && ks.species[0] == sp && ks.tree_sym[0] == sym) { sample_cid = c; break; }
    if (slot == kSlotLeft && ks.type == kCardHorizontal && ks.species[0] == sp && ks.tree_sym[0] == sym) { sample_cid = c; break; }
    if (slot == kSlotRight && ks.type == kCardHorizontal && ks.species[1] == sp && ks.tree_sym[1] == sym) { sample_cid = c; break; }
    if (slot == kSlotTop && ks.type == kCardVertical && ks.species[0] == sp && ks.tree_sym[0] == sym) { sample_cid = c; break; }
    if (slot == kSlotBottom && ks.type == kCardVertical && ks.species[1] == sp && ks.tree_sym[1] == sym) { sample_cid = c; break; }
  }
  if (sample_cid < 0 && slot != kSlotSapling) return 0;
  if (slot == kSlotTree || slot == kSlotSapling) {
    const int t = tmp.tree_count[at(p)]++;
    tmp.tree_species[at(p)][at(t)] = static_cast<std::int8_t>(slot == kSlotSapling ? kSpTreeSapling : sp);
    tmp.tree_faceup_card[at(p)][at(t)] = static_cast<std::int16_t>(slot == kSlotSapling ? -1 : sample_cid);
  } else {
    if (chosen_tree < 0 || !can_place_on_tree(tmp, p, chosen_tree, sp, slot)) return 0;
    if (slot == kSlotTop) tmp.slot_top_cards[at(p)][at(chosen_tree)][at(tmp.slot_top_count[at(p)][at(chosen_tree)]++)] = static_cast<std::int16_t>(sample_cid);
    else if (slot == kSlotBottom) tmp.slot_bot_cards[at(p)][at(chosen_tree)][at(tmp.slot_bot_count[at(p)][at(chosen_tree)]++)] = static_cast<std::int16_t>(sample_cid);
    else if (slot == kSlotLeft) tmp.slot_left_cards[at(p)][at(chosen_tree)][at(tmp.slot_left_count[at(p)][at(chosen_tree)]++)] = static_cast<std::int16_t>(sample_cid);
    else if (slot == kSlotRight) tmp.slot_right_cards[at(p)][at(chosen_tree)][at(tmp.slot_right_count[at(p)][at(chosen_tree)]++)] = static_cast<std::int16_t>(sample_cid);
  }
  recompute_scores(tmp);
  const int after_diff = tmp.scores[at(p)] - tmp.scores[at(1 - p)];
  return after_diff - before_diff;
}

float hypergeom_winter_end_prob(int deck_size, int winter_revealed, int num_draws,
                                int winter1_deck_idx) noexcept {
  const int rem_w = kNumWinterCards - winter_revealed;
  if (rem_w <= 0 || deck_size <= 0 || num_draws < rem_w) return 0.0f;
  if (winter_revealed == 0) {
    const int top_safe = std::max(0, deck_size - (winter1_deck_idx + 1));
    const int k_bot = num_draws - top_safe - 1;
    if (k_bot < 2) return 0.0f;
    const int n_bot = std::min(winter1_deck_idx, std::max(2, deck_size - 1));
    if (k_bot >= n_bot) return 1.0f;
    return static_cast<float>(k_bot * (k_bot - 1)) / static_cast<float>(n_bot * (n_bot - 1));
  }
  if (num_draws >= deck_size) return 1.0f;
  double p = 1.0;
  for (int i = 0; i < rem_w; ++i) {
    p *= static_cast<double>(num_draws - i) / static_cast<double>(deck_size - i);
  }
  return static_cast<float>(std::clamp(p, 0.0, 1.0));
}

int count_passive_engine_draws(const PlayerSummary& self_s, int sp, SlotPos slot, int /*sym*/,
                               bool on_real_tree) noexcept {
  int draws = 0;
  if (slot == kSlotSapling || (sp >= 0 && species_has_tag(sp, kTagTree))) {
    draws += self_s.species_counts[at(kSpChanterelle)];
  }
  if (slot == kSlotTop && on_real_tree) draws += self_s.species_counts[at(kSpPennyBun)];
  if (slot == kSlotBottom && on_real_tree) draws += self_s.species_counts[at(kSpParasolMushroom)];
  if (sp >= 0 && sp < kNumSpecies) {
    if (species_has_tag(sp, kTagPaw)) draws += self_s.species_counts[at(kSpFlyAgaric)];
    if (species_has_tag(sp, kTagMountain)) draws += self_s.species_counts[at(kSpCraterellusCornucopiodes)];
    if (species_has_tag(sp, kTagPlant)) draws += self_s.species_counts[at(kSpSambucus)];
    if (species_has_tag(sp, kTagBat)) draws += self_s.species_counts[at(kSpCommonHazel)];
    if (species_has_tag(sp, kTagButterfly)) draws += self_s.species_counts[at(kSpBlackthorn)];
  }
  return draws;
}

int species_synergy_target_tag(int sp) noexcept {
  switch (sp) {
    case kSpSycamore: case kSpRedDeer: case kSpChanterelle: case kSpGreatSpottedWoodpecker:
    case kSpMoss: return kTagIdxTree;
    case kSpGoshawk: case kSpVacciniummyrtillus: return kTagIdxBird;
    case kSpGentiana: case kSpHedgehog: case kSpUrtica: case kSpBlackthorn:
    case kSpCamberwellBeauty: case kSpLargeTortoiseshell: case kSpPeacockButterfly:
    case kSpPurpleEmperor: case kSpSilverWashedFritillary: case kSpParnassiusPhoebus:
    case kSpMapButterfly: return kTagIdxButterfly;
    case kSpBullfinch: case kSpIchthyosauraAlpestris: case kSpGreatGreenBushCricket: return kTagIdxInsect;
    case kSpBlackberries: case kSpDigitalis: case kSpBeehive: case kSpMarmotaMarmota:
    case kSpTetraoUrogallus: case kSpSambucus: return kTagIdxPlant;
    case kSpTreeFerns: case kSpAquilaChrysaetos: return kTagIdxAmphibian;
    case kSpStagBeetle: case kSpFlyAgaric: case kSpRedFox: return kTagIdxPaw;
    case kSpBarnOwl: case kSpEuropeanFatDormouse: case kSpGnat: case kSpMosquito:
    case kSpCommonHazel: case kSpBarbastelleBat: case kSpBechstein: case kSpBrownLongEaredBat:
    case kSpGreaterHorseshoeBat: case kSpHypsugoSavii: case kSpCommonPipistrelle: return kTagIdxBat;
    case kSpFallowDeer: case kSpWildBoar: case kSpWildBoarFemale: case kSpEuropeanBison: return kTagIdxCloven;
    case kSpWolf: case kSpLynx: return kTagIdxDeer;
    case kSpPinusCembra: case kSpCraterellusCornucopiodes: return kTagIdxMountain;
    case kSpEuropeanWildcat: return kTagIdxWoodland;
    case kSpCommonNightingale: return kTagIdxShrub;
    default: return -1;
  }
}

int realized_tree_card_on_board_vp(const ForestShuffleData& d, int p,
                                   const PlayerSummary& self_s, const PlayerSummary& other_s,
                                   int tr_i) noexcept {
  if (tr_i < 0 || tr_i >= d.tree_count[at(p)]) return 0;
  const int tsp = d.tree_species[at(p)][at(tr_i)];
  switch (tsp) {
    case kSpBeech: return (self_s.eff_tree_species[at(kSpBeech)] >= 4) ? 5 : 0;
    case kSpBirch: return 1;
    case kSpDouglasFir: return 5;
    case kSpHorseChestnut: {
      const int n = std::min(7, self_s.eff_tree_species[at(kSpHorseChestnut)]);
      const int cnt = std::max(1, self_s.species_counts[at(kSpHorseChestnut)]);
      return (n * n) / cnt;
    }
    case kSpLinden:
      return (self_s.eff_tree_species[at(kSpLinden)] >= other_s.eff_tree_species[at(kSpLinden)]) ? 3 : 1;
    case kSpOak: return (self_s.distinct_real_trees >= 8) ? 10 : 0;
    case kSpSilverFir:
      return 2 * (d.slot_top_count[at(p)][at(tr_i)] + d.slot_bot_count[at(p)][at(tr_i)] +
                  d.slot_left_count[at(p)][at(tr_i)] + d.slot_right_count[at(p)][at(tr_i)]);
    case kSpSycamore: return self_s.tag_counts[at(kTagIdxTree)];
    case kSpLarixDecidua: return 3;
    case kSpPinusCembra: return self_s.tag_counts[at(kTagIdxMountain)];
    default: return 0;
  }
}

float actual_dweller_on_board_vp(const ForestShuffleData& d, int p,
                                 const PlayerSummary& self_s, const PlayerSummary& other_s,
                                 int tr_i, int sp, int sym) noexcept {
  if (tr_i < 0 || tr_i >= d.tree_count[at(p)]) return 0.0f;
  const int tsp = d.tree_species[at(p)][at(tr_i)];
  const bool real_tree = is_real_tree_species(tsp);
  const int tc = d.slot_top_count[at(p)][at(tr_i)];
  const int bc = d.slot_bot_count[at(p)][at(tr_i)];
  const int lc = d.slot_left_count[at(p)][at(tr_i)];
  const int rc = d.slot_right_count[at(p)][at(tr_i)];
  const int attached = tc + bc + lc + rc;
  switch (sp) {
    case kSpAquilaChrysaetos:
      return static_cast<float>(self_s.tag_counts[at(kTagIdxPaw)] + self_s.tag_counts[at(kTagIdxAmphibian)]);
    case kSpBarnOwl: return 3.0f * static_cast<float>(self_s.tag_counts[at(kTagIdxBat)]);
    case kSpBullfinch: return 2.0f * static_cast<float>(self_s.tag_counts[at(kTagIdxInsect)]);
    case kSpChaffinch: return (tsp == kSpBeech) ? 5.0f : 0.0f;
    case kSpCommonNightingale: return is_shrub_species(tsp) ? 5.0f : 0.0f;
    case kSpCorvusCorax: case kSpTawnyOwl: case kSpPondTurtle: return 5.0f;
    case kSpEurasianJay: case kSpEurasianMagpie: case kSpLeontopodiumNivale: return 3.0f;
    case kSpGoshawk: return 3.0f * static_cast<float>(self_s.tag_counts[at(kTagIdxBird)]);
    case kSpGreatSpottedWoodpecker:
      return (self_s.effective_trees >= other_s.effective_trees) ? 10.0f : 0.0f;
    case kSpGypaetusBarbatus: return static_cast<float>(d.cave_count[at(p)]);
    case kSpRedSquirrel: return (tsp == kSpOak) ? 5.0f : 0.0f;
    case kSpBlackberries: return 2.0f * static_cast<float>(self_s.tag_counts[at(kTagIdxPlant)]);
    case kSpCommonToad: return (bc == 2) ? 5.0f : 0.0f;
    case kSpDigitalis: {
      static constexpr int kDig[6] = {0, 1, 3, 6, 10, 15};
      return static_cast<float>(kDig[std::min(5, self_s.distinct_plants)]);
    }
    case kSpGentiana: return 3.0f * static_cast<float>(self_s.tag_counts[at(kTagIdxButterfly)]);
    case kSpHedgehog: case kSpUrtica:
      return 2.0f * static_cast<float>(self_s.tag_counts[at(kTagIdxButterfly)]);
    case kSpIchthyosauraAlpestris: return 2.0f * static_cast<float>(self_s.tag_counts[at(kTagIdxInsect)]);
    case kSpMoss: return (self_s.effective_trees >= 10) ? 10.0f : 0.0f;
    case kSpStagBeetle: return static_cast<float>(self_s.tag_counts[at(kTagIdxPaw)]);
    case kSpTreeFerns: return 6.0f * static_cast<float>(self_s.tag_counts[at(kTagIdxAmphibian)]);
    case kSpTreeFrog: return 5.0f * static_cast<float>(self_s.species_counts[at(kSpGnat)]);
    case kSpVacciniummyrtillus: return 2.0f * static_cast<float>(self_s.distinct_birds);
    case kSpWildStrawberries: return (self_s.distinct_real_trees >= 8) ? 10.0f : 0.0f;
    case kSpWoodAnt: return 2.0f * static_cast<float>(self_s.bottom_on_real_trees);
    case kSpBarbastelleBat: case kSpBechstein: case kSpBrownLongEaredBat:
    case kSpGreaterHorseshoeBat: case kSpHypsugoSavii: case kSpCommonPipistrelle:
      return (self_s.distinct_bats >= 3) ? 5.0f : 0.0f;
    case kSpBeechMarten: return 5.0f * static_cast<float>(self_s.full_4side_real_trees);
    case kSpBeehive: case kSpTetraoUrogallus:
      return static_cast<float>(self_s.tag_counts[at(kTagIdxPlant)]);
    case kSpCapraIbex: return 10.0f;
    case kSpEuropeanBadger: return 2.0f;
    case kSpEuropeanBison:
      return 2.0f * static_cast<float>(self_s.tree_sym_counts[at(kSymOak)] + self_s.tree_sym_counts[at(kSymBeech)]);
    case kSpEuropeanFatDormouse: {
      if (!real_tree) return 0.0f;
      for (int i = 0; i < lc; ++i) {
        if (species_has_tag(played_species(d.slot_left_cards[at(p)][at(tr_i)][at(i)], 0), kTagBat)) return 15.0f;
      }
      for (int i = 0; i < rc; ++i) {
        if (species_has_tag(played_species(d.slot_right_cards[at(p)][at(tr_i)][at(i)], 1), kTagBat)) return 15.0f;
      }
      return 0.0f;
    }
    case kSpEuropeanHare: case kSpLepusTimidus: return static_cast<float>(self_s.hares_total);
    case kSpEuropeanPolecat: return (attached == 1) ? 10.0f : 0.0f;
    case kSpEuropeanWildcat: return static_cast<float>(self_s.tag_counts[at(kTagIdxWoodland)]);
    case kSpFallowDeer: return 3.0f * static_cast<float>(self_s.tag_counts[at(kTagIdxCloven)]);
    case kSpGnat: case kSpMosquito: return static_cast<float>(self_s.tag_counts[at(kTagIdxBat)]);
    case kSpGreatGreenBushCricket: return static_cast<float>(self_s.tag_counts[at(kTagIdxInsect)]);
    case kSpLynx: return (self_s.species_counts[at(kSpRoeDeer)] > 0) ? 10.0f : 0.0f;
    case kSpMarmotaMarmota: return 3.0f * static_cast<float>(self_s.distinct_plants);
    case kSpRedDeer:
      return static_cast<float>(self_s.tag_counts[at(kTagIdxTree)] + self_s.tag_counts[at(kTagIdxPlant)]);
    case kSpRedFox: return 2.0f * static_cast<float>(self_s.hares_total);
    case kSpRoeDeer: case kSpRupicapraRupicapra:
      return (sym >= 0 && sym < kNumTreeSyms) ? 3.0f * static_cast<float>(self_s.tree_sym_counts[at(sym)]) : 0.0f;
    case kSpSqueaker: case kSpSqueakerEdge: return 1.0f;
    case kSpWildBoar: return (self_s.squeakers_total > 0) ? 10.0f : 0.0f;
    case kSpWildBoarFemale: return 10.0f * static_cast<float>(self_s.squeakers_total);
    case kSpWolf: return 5.0f * static_cast<float>(self_s.tag_counts[at(kTagIdxDeer)]);
    case kSpFireSalamander: {
      static constexpr float kSal[4] = {0.0f, 5.0f, 15.0f, 25.0f};
      const int c = self_s.species_counts[at(kSpFireSalamander)];
      return (c > 0) ? kSal[std::min(3, c)] / static_cast<float>(c) : 0.0f;
    }
    case kSpFireflies: {
      static constexpr float kFf[5] = {0.0f, 0.0f, 10.0f, 15.0f, 20.0f};
      const int c = self_s.species_counts[at(kSpFireflies)];
      return (c > 0) ? kFf[std::min(4, c)] / static_cast<float>(c) : 0.0f;
    }
    case kSpCamberwellBeauty: case kSpLargeTortoiseshell: case kSpPeacockButterfly:
    case kSpPurpleEmperor: case kSpSilverWashedFritillary: case kSpParnassiusPhoebus:
    case kSpMapButterfly: {
      static constexpr int kBflySp[7] = {
          kSpCamberwellBeauty, kSpLargeTortoiseshell, kSpPeacockButterfly,
          kSpPurpleEmperor, kSpSilverWashedFritillary, kSpParnassiusPhoebus, kSpMapButterfly};
      static constexpr float kBflyPts[8] = {0.0f, 0.0f, 3.0f, 6.0f, 12.0f, 20.0f, 35.0f, 55.0f};
      const int my_c = self_s.species_counts[at(sp)];
      if (my_c <= 0) return 0.0f;
      float total_sp_vp = 0.0f;
      for (int layer = 1; layer <= my_c; ++layer) {
        int d_layer = 0;
        for (int b : kBflySp) {
          if (self_s.species_counts[at(b)] >= layer) d_layer++;
        }
        if (d_layer > 0) total_sp_vp += kBflyPts[d_layer] / static_cast<float>(d_layer);
      }
      return total_sp_vp / static_cast<float>(my_c);
    }
    case kSpVioletCarpenterBee: {
      if (!real_tree || tsp < 0 || tsp >= kNumRealTrees) return 0.0f;
      float v = 0.0f;
      if (tsp == kSpHorseChestnut && self_s.eff_tree_species[at(kSpHorseChestnut)] <= 7) {
        const int n = self_s.eff_tree_species[at(kSpHorseChestnut)];
        v += static_cast<float>(2 * n - 1);
      } else if (tsp == kSpBeech && self_s.eff_tree_species[at(kSpBeech)] == 4) {
        v += 5.0f * static_cast<float>(self_s.species_counts[at(kSpBeech)]);
      } else if (tsp == kSpLinden && self_s.eff_tree_species[at(kSpLinden)] == other_s.eff_tree_species[at(kSpLinden)]) {
        v += 2.0f * static_cast<float>(self_s.species_counts[at(kSpLinden)]);
      }
      return v;
    }
    default: return 0.0f;
  }
}

namespace {

inline float eff_trees_inc_swing(const PlayerSummary& me, const PlayerSummary& opp,
                                 int extra_self_woodpecker = 0) noexcept {
  float delta = 0.0f;
  if (me.effective_trees == 9) {
    delta += 10.0f * static_cast<float>(me.species_counts[at(kSpMoss)]);
  }
  if (me.effective_trees + 1 == opp.effective_trees) {
    delta += 10.0f * static_cast<float>(me.species_counts[at(kSpGreatSpottedWoodpecker)] + extra_self_woodpecker);
  }
  if (me.effective_trees == opp.effective_trees) {
    delta += 10.0f * static_cast<float>(opp.species_counts[at(kSpGreatSpottedWoodpecker)]);
  }
  return delta;
}

inline float eff_tree_species_inc_swing(const PlayerSummary& me, const PlayerSummary& opp,
                                        int tsp, bool adding_card_itself) noexcept {
  float delta = 0.0f;
  if (tsp == kSpBeech) {
    const int n = me.eff_tree_species[at(kSpBeech)];
    if (n == 3) delta += 5.0f * static_cast<float>(me.species_counts[at(kSpBeech)] + (adding_card_itself ? 1 : 0));
    else if (n >= 4 && adding_card_itself) delta += 5.0f;
  } else if (tsp == kSpHorseChestnut) {
    const int old_pts = (me.species_counts[at(kSpHorseChestnut)] > 0)
                            ? (std::min(7, me.eff_tree_species[at(kSpHorseChestnut)]) *
                               std::min(7, me.eff_tree_species[at(kSpHorseChestnut)]))
                            : 0;
    const int new_n = std::min(7, me.eff_tree_species[at(kSpHorseChestnut)] + 1);
    if (me.species_counts[at(kSpHorseChestnut)] > 0 || adding_card_itself) {
      delta += static_cast<float>(new_n * new_n - old_pts);
    }
  } else if (tsp == kSpLinden) {
    const int my_l = me.eff_tree_species[at(kSpLinden)];
    const int op_l = opp.eff_tree_species[at(kSpLinden)];
    if (adding_card_itself) delta += (my_l + 1 >= op_l) ? 3.0f : 1.0f;
    if (my_l + 1 == op_l) delta += 2.0f * static_cast<float>(me.species_counts[at(kSpLinden)]);
    if (my_l == op_l) delta += 2.0f * static_cast<float>(opp.species_counts[at(kSpLinden)]);
  }
  return delta;
}

inline float tree_local_placement_swing(const ForestShuffleData& d, int p,
                                        const PlayerSummary& me, const PlayerSummary& opp,
                                        int t, int sp, SlotPos slot) noexcept {
  const int tsp = d.tree_species[at(p)][at(t)];
  const bool real_tree = is_real_tree_species(tsp);
  const int tc = d.slot_top_count[at(p)][at(t)];
  const int bc = d.slot_bot_count[at(p)][at(t)];
  const int lc = d.slot_left_count[at(p)][at(t)];
  const int rc = d.slot_right_count[at(p)][at(t)];
  const int attached = tc + bc + lc + rc;
  float loc = (tsp == kSpSilverFir) ? 2.0f : 0.0f;

  bool has_bat = false;
  bool has_polecat = false;
  int dormice = 0;
  for (int i = 0; i < lc; ++i) {
    const int lsp = played_species(d.slot_left_cards[at(p)][at(t)][at(i)], 0);
    if (species_has_tag(lsp, kTagBat)) has_bat = true;
    if (lsp == kSpEuropeanPolecat) has_polecat = true;
    if (lsp == kSpEuropeanFatDormouse) dormice++;
  }
  for (int i = 0; i < rc; ++i) {
    const int rsp = played_species(d.slot_right_cards[at(p)][at(t)][at(i)], 1);
    if (species_has_tag(rsp, kTagBat)) has_bat = true;
    if (rsp == kSpEuropeanPolecat) has_polecat = true;
    if (rsp == kSpEuropeanFatDormouse) dormice++;
  }
  if (has_polecat && attached == 1) loc -= 10.0f;
  if (real_tree) {
    const int ntc = tc + (slot == kSlotTop ? 1 : 0);
    const int nbc = bc + (slot == kSlotBottom ? 1 : 0);
    const int nlc = lc + (slot == kSlotLeft ? 1 : 0);
    const int nrc = rc + (slot == kSlotRight ? 1 : 0);
    if (!(tc > 0 && bc > 0 && lc > 0 && rc > 0) && (ntc > 0 && nbc > 0 && nlc > 0 && nrc > 0)) {
      loc += 5.0f * static_cast<float>(me.species_counts[at(kSpBeechMarten)] + (sp == kSpBeechMarten ? 1 : 0));
    }
    if (slot == kSlotBottom) {
      loc += 2.0f * static_cast<float>(me.species_counts[at(kSpWoodAnt)] + (sp == kSpWoodAnt ? 1 : 0));
    }
    if (species_has_tag(sp, kTagBat) && !has_bat && dormice > 0) {
      loc += 15.0f * static_cast<float>(dormice);
    }
  }
  if (sp == kSpChaffinch && tsp == kSpBeech) loc += 5.0f;
  else if (sp == kSpRedSquirrel && tsp == kSpOak) loc += 5.0f;
  else if (sp == kSpCommonNightingale && is_shrub_species(tsp)) loc += 5.0f;
  else if (sp == kSpEuropeanFatDormouse && real_tree && has_bat) loc += 15.0f;
  else if (sp == kSpEuropeanPolecat && attached == 0) loc += 10.0f;
  else if (sp == kSpCommonToad && bc == 1 &&
           played_species(d.slot_bot_cards[at(p)][at(t)][0], 1) == kSpCommonToad) {
    loc += 10.0f;
  } else if (sp == kSpVioletCarpenterBee && real_tree) {
    loc += eff_trees_inc_swing(me, opp);
    if (tsp >= 0 && tsp < kNumRealTrees) loc += eff_tree_species_inc_swing(me, opp, tsp, false);
  }
  return loc;
}

inline int count_roe_chamois_with_sym(const ForestShuffleData& d, int p,
                                      const PlayerSummary& me, int eff_sym) noexcept {
  if (eff_sym < 0 || eff_sym >= kNumTreeSyms) return 0;
  if (me.species_counts[at(kSpRoeDeer)] + me.species_counts[at(kSpRupicapraRupicapra)] == 0) return 0;
  int cnt = 0;
  for (int t = 0; t < d.tree_count[at(p)]; ++t) {
    for (int i = 0; i < d.slot_left_count[at(p)][at(t)]; ++i) {
      const int cid = d.slot_left_cards[at(p)][at(t)][at(i)];
      const int sp = played_species(cid, 0);
      if ((sp == kSpRoeDeer || sp == kSpRupicapraRupicapra) && played_tree_sym(cid, 0) == eff_sym) cnt++;
    }
    for (int i = 0; i < d.slot_right_count[at(p)][at(t)]; ++i) {
      const int cid = d.slot_right_cards[at(p)][at(t)][at(i)];
      const int sp = played_species(cid, 1);
      if ((sp == kSpRoeDeer || sp == kSpRupicapraRupicapra) && played_tree_sym(cid, 1) == eff_sym) cnt++;
    }
  }
  return cnt;
}

inline SlotPos infer_default_slot(int sp, int sym) noexcept {
  if (sp == kSpTreeSapling) return kSlotSapling;
  if (is_real_tree_species(sp) || is_shrub_species(sp)) return kSlotTree;
  for (int k = 0; k < kNumCardKinds; ++k) {
    const auto& ks = kCardKindSpecs[at(k)];
    for (int s = 0; s < 2; ++s) {
      if (ks.species[s] == sp && (sym < 0 || ks.tree_sym[s] == sym)) return card_side_slot(ks.type, s);
    }
  }
  return kSlotLeft;
}
}  // namespace

namespace {
float marginal_vp_swing_impl(const ForestShuffleData& d, int p,
                             const PlayerSummary& me, const PlayerSummary& opp,
                             int sp, int sym, SlotPos slot, int tree_idx,
                             bool allow_unplaced_potential) noexcept {
  if (sp < 0 || sp >= kNumSpecies) return 0.0f;
  const bool is_dweller_slot = (slot != kSlotTree && slot != kSlotSapling);
  if (!is_dweller_slot && d.tree_count[at(p)] >= kMaxTreesPerPlayer) return 0.0f;

  float best_tree_loc = 0.0f;
  if (is_dweller_slot) {
    if (tree_idx >= 0) {
      if (!can_place_on_tree(d, p, tree_idx, sp, slot)) return 0.0f;
      best_tree_loc = tree_local_placement_swing(d, p, me, opp, tree_idx, sp, slot);
    } else {
      bool found = false;
      float best = -1e9f;
      for (int t = 0; t < d.tree_count[at(p)]; ++t) {
        if (!can_place_on_tree(d, p, t, sp, slot)) continue;
        found = true;
        const float v = tree_local_placement_swing(d, p, me, opp, t, sp, slot);
        if (v > best) best = v;
      }
      if (!found && !allow_unplaced_potential) return 0.0f;
      if (found) best_tree_loc = best;
    }
  }

  const int eff_sp = (slot == kSlotSapling) ? kSpTreeSapling : sp;
  const int eff_sym = (slot == kSlotSapling) ? -1 : ((eff_sp >= 0 && eff_sp < kNumRealTrees) ? eff_sp : sym);
  const std::uint16_t tm = kSpeciesSpecs[at(eff_sp)].tags;
  const bool is_new = (me.species_counts[at(eff_sp)] == 0);
  const int new_drt = me.distinct_real_trees + ((eff_sp >= 0 && eff_sp < kNumRealTrees && is_new) ? 1 : 0);
  const int new_dp = me.distinct_plants + (((tm & kTagPlant) && is_new) ? 1 : 0);
  const int new_dbats = me.distinct_bats + (((tm & kTagBat) && is_new) ? 1 : 0);
  float delta = best_tree_loc;
  if (tm & kTagTree) {
    delta += static_cast<float>(me.species_counts[at(kSpSycamore)] + me.species_counts[at(kSpRedDeer)]);
    delta += eff_trees_inc_swing(me, opp);
    if (me.distinct_real_trees == 7 && new_drt == 8) {
      delta += 10.0f * static_cast<float>(me.species_counts[at(kSpOak)] + me.species_counts[at(kSpWildStrawberries)]);
    }
  }
  if (tm & kTagBird) {
    delta += 3.0f * static_cast<float>(me.species_counts[at(kSpGoshawk)]);
    if (is_new) delta += 2.0f * static_cast<float>(me.species_counts[at(kSpVacciniummyrtillus)]);
  }
  if (tm & kTagButterfly) {
    delta += 3.0f * static_cast<float>(me.species_counts[at(kSpGentiana)]) +
             2.0f * static_cast<float>(me.species_counts[at(kSpHedgehog)] + me.species_counts[at(kSpUrtica)]);
  }
  if (tm & kTagInsect) {
    delta += 2.0f * static_cast<float>(me.species_counts[at(kSpBullfinch)] + me.species_counts[at(kSpIchthyosauraAlpestris)]) +
             static_cast<float>(me.species_counts[at(kSpGreatGreenBushCricket)]);
  }
  if (tm & kTagPlant) {
    delta += 2.0f * static_cast<float>(me.species_counts[at(kSpBlackberries)]) +
             static_cast<float>(me.species_counts[at(kSpBeehive)] + me.species_counts[at(kSpRedDeer)] +
                                me.species_counts[at(kSpTetraoUrogallus)]);
    if (is_new) {
      delta += 3.0f * static_cast<float>(me.species_counts[at(kSpMarmotaMarmota)]);
      static constexpr int kDig[6] = {0, 1, 3, 6, 10, 15};
      if (me.distinct_plants < 5) {
        delta += static_cast<float>(kDig[me.distinct_plants + 1] - kDig[me.distinct_plants]) *
                 static_cast<float>(me.species_counts[at(kSpDigitalis)]);
      }
    }
  }
  if (tm & kTagAmphibian) {
    delta += 6.0f * static_cast<float>(me.species_counts[at(kSpTreeFerns)]) +
             static_cast<float>(me.species_counts[at(kSpAquilaChrysaetos)]);
  }
  if (tm & kTagPaw) {
    delta += static_cast<float>(me.species_counts[at(kSpAquilaChrysaetos)] + me.species_counts[at(kSpStagBeetle)]);
  }
  if (tm & kTagBat) {
    delta += 3.0f * static_cast<float>(me.species_counts[at(kSpBarnOwl)]) +
             static_cast<float>(me.species_counts[at(kSpGnat)] + me.species_counts[at(kSpMosquito)]);
    if (me.distinct_bats == 2 && new_dbats == 3) {
      delta += 5.0f * static_cast<float>(me.tag_counts[at(kTagIdxBat)]);
    }
  }
  if (tm & kTagCloven) delta += 3.0f * static_cast<float>(me.species_counts[at(kSpFallowDeer)]);
  if (tm & kTagDeer) delta += 5.0f * static_cast<float>(me.species_counts[at(kSpWolf)]);
  if (tm & kTagMountain) delta += static_cast<float>(me.species_counts[at(kSpPinusCembra)]);
  if (tm & kTagWoodland) delta += static_cast<float>(me.species_counts[at(kSpEuropeanWildcat)]);

  if (eff_sym >= 0 && eff_sym < kNumTreeSyms) {
    if (eff_sym == kSymOak || eff_sym == kSymBeech) {
      delta += 2.0f * static_cast<float>(me.species_counts[at(kSpEuropeanBison)]);
    }
    delta += 3.0f * static_cast<float>(count_roe_chamois_with_sym(d, p, me, eff_sym));
  }
  if (eff_sp == kSpGnat) delta += 5.0f * static_cast<float>(me.species_counts[at(kSpTreeFrog)]);
  if (eff_sp == kSpRoeDeer && is_new) delta += 10.0f * static_cast<float>(me.species_counts[at(kSpLynx)]);
  if (is_hare_species(eff_sp)) {
    delta += static_cast<float>(me.hares_total) + 2.0f * static_cast<float>(me.species_counts[at(kSpRedFox)]);
  }
  if (is_squeaker_species(eff_sp)) {
    delta += 10.0f * static_cast<float>(me.species_counts[at(kSpWildBoarFemale)]);
    if (me.squeakers_total == 0) delta += 10.0f * static_cast<float>(me.species_counts[at(kSpWildBoar)]);
  }
  switch (eff_sp) {
    case kSpBeech:
    case kSpHorseChestnut:
    case kSpLinden:
      delta += eff_tree_species_inc_swing(me, opp, eff_sp, true);
      break;
    case kSpBirch: delta += 1.0f; break;
    case kSpDouglasFir: delta += 5.0f; break;
    case kSpOak: if (new_drt >= 8) delta += 10.0f; break;
    case kSpSycamore: delta += static_cast<float>(me.tag_counts[at(kTagIdxTree)] + 1); break;
    case kSpLarixDecidua: delta += 3.0f; break;
    case kSpPinusCembra: delta += static_cast<float>(me.tag_counts[at(kTagIdxMountain)] + 1); break;
    case kSpAquilaChrysaetos:
      delta += static_cast<float>(me.tag_counts[at(kTagIdxPaw)] + me.tag_counts[at(kTagIdxAmphibian)]);
      break;
    case kSpBarnOwl: delta += 3.0f * static_cast<float>(me.tag_counts[at(kTagIdxBat)]); break;
    case kSpBullfinch: case kSpIchthyosauraAlpestris:
      delta += 2.0f * static_cast<float>(me.tag_counts[at(kTagIdxInsect)]);
      break;
    case kSpCorvusCorax: case kSpTawnyOwl: case kSpPondTurtle: delta += 5.0f; break;
    case kSpEurasianJay: case kSpEurasianMagpie: case kSpLeontopodiumNivale: delta += 3.0f; break;
    case kSpGoshawk: delta += 3.0f * static_cast<float>(me.tag_counts[at(kTagIdxBird)] + 1); break;
    case kSpGreatSpottedWoodpecker:
      if (me.effective_trees >= opp.effective_trees) delta += 10.0f;
      break;
    case kSpGypaetusBarbatus: delta += static_cast<float>(d.cave_count[at(p)]); break;
    case kSpBlackberries: delta += 2.0f * static_cast<float>(me.tag_counts[at(kTagIdxPlant)] + 1); break;
    case kSpDigitalis: {
      static constexpr int kDig[6] = {0, 1, 3, 6, 10, 15};
      delta += static_cast<float>(kDig[std::min(5, new_dp)]);
      break;
    }
    case kSpGentiana: delta += 3.0f * static_cast<float>(me.tag_counts[at(kTagIdxButterfly)]); break;
    case kSpHedgehog: case kSpUrtica:
      delta += 2.0f * static_cast<float>(me.tag_counts[at(kTagIdxButterfly)]);
      break;
    case kSpMoss: if (me.effective_trees >= 10) delta += 10.0f; break;
    case kSpStagBeetle: delta += static_cast<float>(me.tag_counts[at(kTagIdxPaw)]); break;
    case kSpTreeFerns: delta += 6.0f * static_cast<float>(me.tag_counts[at(kTagIdxAmphibian)]); break;
    case kSpTreeFrog: delta += 5.0f * static_cast<float>(me.species_counts[at(kSpGnat)]); break;
    case kSpVacciniummyrtillus:
      delta += 2.0f * static_cast<float>(me.distinct_birds + (((tm & kTagBird) && is_new) ? 1 : 0));
      break;
    case kSpWildStrawberries: if (new_drt >= 8) delta += 10.0f; break;
    case kSpWoodAnt: delta += 2.0f * static_cast<float>(me.bottom_on_real_trees); break;
    case kSpBarbastelleBat: case kSpBechstein: case kSpBrownLongEaredBat:
    case kSpGreaterHorseshoeBat: case kSpHypsugoSavii: case kSpCommonPipistrelle:
      if (new_dbats >= 3) delta += 5.0f;
      break;
    case kSpBeechMarten: delta += 5.0f * static_cast<float>(me.full_4side_real_trees); break;
    case kSpBeehive: case kSpTetraoUrogallus:
      delta += static_cast<float>(me.tag_counts[at(kTagIdxPlant)]);
      break;
    case kSpCapraIbex: delta += 10.0f; break;
    case kSpEuropeanBadger: delta += 2.0f; break;
    case kSpEuropeanBison:
      delta += 2.0f * static_cast<float>(me.tree_sym_counts[at(kSymOak)] + me.tree_sym_counts[at(kSymBeech)] +
                                         ((eff_sym == kSymOak || eff_sym == kSymBeech) ? 1 : 0));
      break;
    case kSpEuropeanHare: case kSpLepusTimidus:
      delta += static_cast<float>(me.hares_total + 1);
      break;
    case kSpEuropeanWildcat:
      delta += static_cast<float>(me.tag_counts[at(kTagIdxWoodland)] + 1);
      break;
    case kSpFallowDeer:
      delta += 3.0f * static_cast<float>(me.tag_counts[at(kTagIdxCloven)] + 1);
      break;
    case kSpGnat: case kSpMosquito:
      delta += static_cast<float>(me.tag_counts[at(kTagIdxBat)]);
      break;
    case kSpGreatGreenBushCricket:
      delta += static_cast<float>(me.tag_counts[at(kTagIdxInsect)] + 1);
      break;
    case kSpLynx:
      if (me.species_counts[at(kSpRoeDeer)] > 0) delta += 10.0f;
      break;
    case kSpMarmotaMarmota: delta += 3.0f * static_cast<float>(new_dp); break;
    case kSpRedDeer:
      delta += static_cast<float>(me.tag_counts[at(kTagIdxTree)] + me.tag_counts[at(kTagIdxPlant)]);
      break;
    case kSpRedFox: delta += 2.0f * static_cast<float>(me.hares_total); break;
    case kSpRoeDeer: case kSpRupicapraRupicapra:
      if (eff_sym >= 0 && eff_sym < kNumTreeSyms) {
        delta += 3.0f * static_cast<float>(me.tree_sym_counts[at(eff_sym)] + 1);
      }
      break;
    case kSpSqueaker: case kSpSqueakerEdge: delta += 1.0f; break;
    case kSpWildBoar: if (me.squeakers_total > 0) delta += 10.0f; break;
    case kSpWildBoarFemale: delta += 10.0f * static_cast<float>(me.squeakers_total); break;
    case kSpWolf: delta += 5.0f * static_cast<float>(me.tag_counts[at(kTagIdxDeer)]); break;
    case kSpFireSalamander: {
      static constexpr int kSal[4] = {0, 5, 15, 25};
      const int c = me.species_counts[at(kSpFireSalamander)];
      delta += static_cast<float>(kSal[std::min(3, c + 1)] - kSal[std::min(3, c)]);
      break;
    }
    case kSpFireflies: {
      static constexpr int kFf[5] = {0, 0, 10, 15, 20};
      const int c = me.species_counts[at(kSpFireflies)];
      delta += static_cast<float>(kFf[std::min(4, c + 1)] - kFf[std::min(4, c)]);
      break;
    }
    case kSpCamberwellBeauty: case kSpLargeTortoiseshell: case kSpPeacockButterfly:
    case kSpPurpleEmperor: case kSpSilverWashedFritillary: case kSpParnassiusPhoebus:
    case kSpMapButterfly: {
      static constexpr int kBflySp[7] = {
          kSpCamberwellBeauty, kSpLargeTortoiseshell, kSpPeacockButterfly,
          kSpPurpleEmperor, kSpSilverWashedFritillary, kSpParnassiusPhoebus, kSpMapButterfly};
      static constexpr int kBflyPts[8] = {0, 0, 3, 6, 12, 20, 35, 55};
      const int layer = me.species_counts[at(eff_sp)] + 1;
      int d_before = 0;
      for (int b : kBflySp) if (me.species_counts[at(b)] >= layer) d_before++;
      delta += static_cast<float>(kBflyPts[d_before + 1] - kBflyPts[d_before]);
      break;
    }
    default: break;
  }
  return delta;
}

}  // namespace

float fast_exact_marginal_vp_swing(const ForestShuffleData& d, int p,
                                   const PlayerSummary& me, const PlayerSummary& opp,
                                   int sp, int sym, SlotPos slot, int tree_idx) noexcept {
  return marginal_vp_swing_impl(d, p, me, opp, sp, sym, slot, tree_idx, false);
}

float bidirectional_marginal_vp(const ForestShuffleData& d, int p,
                                const PlayerSummary& self_s, const PlayerSummary& other_s,
                                int sp, int sym, int forced_tree_idx,
                                SlotPos forced_slot) noexcept {
  if (sp < 0 || sp >= kNumSpecies) return 0.0f;
  const SlotPos slot = (static_cast<int>(forced_slot) >= 0) ? forced_slot : infer_default_slot(sp, sym);
  const bool allow_unplaced = (forced_tree_idx < 0);
  return marginal_vp_swing_impl(d, p, self_s, other_s, sp, sym, slot, forced_tree_idx, allow_unplaced);
}

float compute_budget_feasible_hand_vp(const ForestShuffleData& d, int p,
                                      const PlayerSummary& self_s, const PlayerSummary& other_s) noexcept {
  struct Cand {
    float vp = 0.0f;
    float eff = 0.0f;
    int need = 1;
    SlotPos slot = kSlotTree;
    int sp = -1;
  };
  std::array<Cand, kHandLimit + 4> cands{};
  int n_cands = 0;
  for (int c = 0; c < kNumCards && n_cands < static_cast<int>(cands.size()); ++c) {
    if (d.hand_cards[at(p)][at(c)] != 1) continue;
    const int k = kPhysicalCards[at(c)].kind;
    if (k < 0) continue;
    const auto& ks = kCardKindSpecs[at(k)];
    const int nsides = (ks.type == kCardTree) ? 1 : 2;
    Cand best{};
    for (int s = 0; s < nsides; ++s) {
      const int sp = ks.species[s];
      const int sym = ks.tree_sym[s];
      const SlotPos slot = card_side_slot(ks.type, s);
      const int need = static_cast<int>(kSpeciesSpecs[at(sp)].cost) + 1;
      const float vp = bidirectional_marginal_vp(d, p, self_s, other_s, sp, sym, -1, slot);
      const float eff = vp / static_cast<float>(need);
      if (vp > 0.0f && eff > best.eff) best = {vp, eff, need, slot, sp};
    }
    if (best.vp > 0.0f) cands[at(n_cands++)] = best;
  }
  std::sort(cands.begin(), cands.begin() + n_cands,
            [](const Cand& a, const Cand& b) { return a.eff > b.eff; });
  int rem_cards = d.hand_count[at(p)];
  int rem_tree_cap = std::max(0, kMaxTreesPerPlayer - static_cast<int>(d.tree_count[at(p)]));
  int rem_top = self_s.safe_open_top;
  int rem_bot = self_s.safe_open_bot;
  int rem_left = self_s.safe_open_left;
  int rem_right = self_s.safe_open_right;
  int rem_toad = self_s.pairable_toad_slots;
  int rem_urtica_bfly = self_s.urtica_bfly_top_trees * 3;
  const bool has_hare = (self_s.species_counts[at(kSpEuropeanHare)] > 0);
  float total_vp = 0.0f;
  for (int i = 0; i < n_cands && rem_cards > 0; ++i) {
    const auto& cd = cands[at(i)];
    if (cd.need > rem_cards) continue;
    if (cd.slot == kSlotTree) {
      if (rem_tree_cap <= 0) continue;
      rem_tree_cap--;
      rem_cards -= cd.need;
      rem_top++; rem_bot++; rem_left++; rem_right++;
      total_vp += cd.vp;
      continue;
    }
    int* slot_rem = (cd.slot == kSlotTop) ? &rem_top
                    : (cd.slot == kSlotBottom ? &rem_bot
                       : (cd.slot == kSlotLeft ? &rem_left : &rem_right));
    bool placed = false;
    if (cd.slot == kSlotTop && species_has_tag(cd.sp, kTagButterfly) && rem_urtica_bfly > 0) {
      rem_urtica_bfly--; placed = true;
    } else if (cd.slot == kSlotBottom && cd.sp == kSpCommonToad && rem_toad > 0) {
      rem_toad--; placed = true;
    } else if ((cd.slot == kSlotLeft || cd.slot == kSlotRight) && cd.sp == kSpEuropeanHare && has_hare) {
      placed = true;
    } else if (*slot_rem > 0) {
      (*slot_rem)--; placed = true;
    } else if (rem_tree_cap > 0 && rem_cards >= cd.need + 1) {
      rem_tree_cap--; rem_cards--;
      rem_top++; rem_bot++; rem_left++; rem_right--;
      if (cd.slot != kSlotRight) { rem_right++; (*slot_rem)--; }
      placed = true;
    }
    if (placed) {
      rem_cards -= cd.need;
      total_vp += cd.vp;
    }
  }
  return total_vp;
}
float species_tempo_value(int sp, bool bonus_ok, int clearing_count, const PlayerSummary& me) noexcept {
  float v = 0.0f;
  switch (sp) {
    case kSpChanterelle: case kSpFlyAgaric: case kSpParasolMushroom:
    case kSpPennyBun: case kSpCraterellusCornucopiodes: v += 7.0f; break;
    case kSpBlackthorn: case kSpCommonHazel: case kSpSambucus: v += 5.5f; break;
    case kSpBrownBear: v += static_cast<float>(clearing_count) * 1.1f; break;
    case kSpWolf: v += 1.8f * static_cast<float>(me.tag_counts[at(kTagIdxDeer)]); break;
    case kSpRedFox: v += 1.8f * static_cast<float>(me.hares_total); break;
    case kSpEurasianJay: case kSpCapraIbex: case kSpEuropeanBison: case kSpBarnOwl: v += 5.5f; break;
    case kSpGnat: case kSpMosquito: case kSpMole: case kSpGentiana:
    case kSpGreatGreenBushCricket: case kSpTetraoUrogallus: case kSpVacciniummyrtillus: v += 4.5f; break;
    case kSpGypaetusBarbatus: case kSpEurasianMagpie: case kSpEuropeanWildcat: case kSpBeehive:
      v += static_cast<float>(std::min(clearing_count, 3)) * 1.8f; break;
    case kSpBeech: case kSpBirch: case kSpPinusCembra: case kSpBeechMarten:
    case kSpCorvusCorax: case kSpGreatSpottedWoodpecker: case kSpLeontopodiumNivale:
    case kSpPondTurtle: case kSpTawnyOwl: case kSpTreeFerns: v += 3.0f; break;
    default: break;
  }
  if (bonus_ok && species_has_tree_bonus(sp)) {
    if (sp == kSpDouglasFir || sp == kSpOak || sp == kSpWolf || sp == kSpBrownBear ||
        sp == kSpCommonNightingale || sp == kSpEuropeanPolecat || sp == kSpEuropeanWaterVole) {
      v += 6.5f;
    } else if (sp == kSpIchthyosauraAlpestris) {
      v += 8.0f;
    } else {
      v += 4.5f;
    }
  }
  return v;
}

float evaluate_forestshuffle_position(const ForestShuffleData& d, int perspective) {
  const int opp = 1 - perspective;
  if (d.terminal) {
    if (d.winner == perspective) return 1.0f;
    if (d.winner == opp) return -1.0f;
    return 0.0f;
  }
  const float vp_diff = static_cast<float>(d.scores[at(perspective)] - d.scores[at(opp)]);
  const float hand_diff = 1.5f * static_cast<float>(d.hand_count[at(perspective)] - d.hand_count[at(opp)]);
  const float tree_diff = 1.2f * static_cast<float>(d.tree_count[at(perspective)] - d.tree_count[at(opp)]);
  return std::tanh((vp_diff + hand_diff + tree_diff) / 40.0f);
}

std::vector<ActionId> ForestShuffleRules::legal_actions(const IGameState& state) const {
  const auto& d = checked_cast<ForestShuffleState>(state).data;
  std::vector<ActionId> out;
  if (d.terminal) return out;
  const int p = d.current_player;

  std::array<int, kNumCardKinds> hkind{};
  for (int c = 0; c < kNumCards; ++c) {
    if (d.hand_cards[at(p)][at(c)] == 1) {
      const int k = kPhysicalCards[at(c)].kind;
      if (k >= 0) hkind[at(k)]++;
    }
  }

  auto add_clearing_takes = [&](int filter_mode) {
    std::array<bool, kNumCardKinds> seen{};
    for (int c = 0; c < kNumCards; ++c) {
      if (d.clearing[at(c)] == 1 && card_matches_take_filter(c, filter_mode)) {
        const int k = kPhysicalCards[at(c)].kind;
        if (k >= 0 && !seen[at(k)]) {
          seen[at(k)] = true;
          out.push_back(kActClearingBase + k);
        }
      }
    }
  };

  auto add_playable_cards = [&](bool free_mode, int free_arg, bool allow_sapling) {
    if (free_mode && free_arg == kFreeArgSapling) {
      if (d.tree_count[at(p)] >= kMaxTreesPerPlayer) return;
      std::array<bool, kNumCardKinds> seen{};
      for (int c = 0; c < kNumCards; ++c) {
        if (d.hand_cards[at(p)][at(c)] == 1 && d.vole_allowed[at(p)][at(c)] == 1) {
          const int k = kPhysicalCards[at(c)].kind;
          if (k >= 0 && !seen[at(k)]) {
            seen[at(k)] = true;
            out.push_back(kActHandSaplingBase + k);
          }
        }
      }
      return;
    }

    for (int k = 0; k < kNumCardKinds; ++k) {
      if (hkind[at(k)] == 0) continue;
      const auto& ks = kCardKindSpecs[at(k)];
      if (ks.type == kCardTree) {
        const int sp = ks.species[0];
        const int cost = free_mode ? 0 : kSpeciesSpecs[at(sp)].cost;
        const bool ok = (free_arg < 0) || species_matches_free_arg(sp, free_arg);
        if (ok && d.tree_count[at(p)] < kMaxTreesPerPlayer && (d.hand_count[at(p)] - 1) >= cost) {
          out.push_back(kActHandSide0Base + k);
        }
      } else {
        for (int side = 0; side < 2; ++side) {
          const int sp = ks.species[side];
          const int cost = free_mode ? 0 : kSpeciesSpecs[at(sp)].cost;
          const bool ok = (free_arg < 0) || species_matches_free_arg(sp, free_arg);
          if (!ok || (d.hand_count[at(p)] - 1) < cost) continue;
          if (has_eligible_tree(d, p, sp, card_side_slot(ks.type, side))) {
            out.push_back((side == 0 ? kActHandSide0Base : kActHandSide1Base) + k);
          }
        }
      }
      if (allow_sapling && d.tree_count[at(p)] < kMaxTreesPerPlayer) {
        out.push_back(kActHandSaplingBase + k);
      }
    }
  };

  switch (d.phase) {
    case kPhaseMain:
      if (d.hand_count[at(p)] < kHandLimit) {
        out.push_back(kActDrawDeck);
        add_clearing_takes(kTakeFilterAny);
      }
      add_playable_cards(false, -1, true);
      if (out.empty()) out.push_back(kActDone);
      break;

    case kPhaseDrawSecond:
      if (d.hand_count[at(p)] < kHandLimit) {
        out.push_back(kActDrawDeck);
        add_clearing_takes(kTakeFilterAny);
      }
      if (out.empty()) out.push_back(kActDone);
      break;

    case kPhasePickTree: {
      const auto& ks = kCardKindSpecs[at(d.pending_card_kind)];
      const int sp = ks.species[d.pending_side];
      const SlotPos slot = card_side_slot(ks.type, d.pending_side);
      for (int t = 0; t < d.tree_count[at(p)]; ++t) {
        if (can_place_on_tree(d, p, t, sp, slot)) out.push_back(kActPickTreeBase + t);
      }
      break;
    }

    case kPhasePay: {
      std::array<int, kNumCardKinds + 1> suffix{};
      for (int k = kNumCardKinds - 1; k >= 0; --k) suffix[at(k)] = suffix[at(k + 1)] + hkind[at(k)];
      for (int k = d.pending_pay_min_kind; k < kNumCardKinds; ++k) {
        if (hkind[at(k)] > 0 && suffix[at(k)] >= d.pending_pay_left) {
          out.push_back(kActHandSide0Base + k);
        }
      }
      break;
    }

    case kPhaseRaccoon:
      out.push_back(kActDone);
      for (int k = d.raccoon_min_kind[at(p)]; k < kNumCardKinds; ++k) {
        if (hkind[at(k)] > 0) out.push_back(kActHandSide0Base + k);
      }
      break;

    case kPhaseFreePlay:
      out.push_back(kActDone);
      add_playable_cards(true, d.pending_free_arg, false);
      break;

    case kPhaseFreePlayAll:
      out.push_back(kActDone);
      add_playable_cards(true, d.pending_free_arg, false);
      break;

    case kPhaseMole:
      out.push_back(kActDone);
      add_playable_cards(false, -1, true);
      break;

    case kPhaseTakeClearing:
      out.push_back(kActDone);
      if (d.pending_take_left > 0 && (d.pending_take_dest == 1 || d.hand_count[at(p)] < kHandLimit)) {
        add_clearing_takes(d.pending_take_filter);
      }
      break;
  }

  return out;
}

void ForestShuffleRules::apply_action(IGameState& state, ActionId action) const {
  auto& st = checked_cast<ForestShuffleState>(state);
  auto& d = st.data;
  if (d.terminal) throw std::invalid_argument("forestshuffle: action on terminal state");

  const int p = d.current_player;
  d.ply++;

  auto start_faceup_play = [&](int k, int side, PlayMode mode) {
    const int cid = find_lowest_hand_card_of_kind(d, p, k);
    if (cid < 0) throw std::invalid_argument("forestshuffle: card kind not in hand");
    d.hand_cards[at(p)][at(cid)] = 0;
    d.hand_known_public[at(p)][at(cid)] = 0;
    d.hand_maybe_facedown[at(p)][at(cid)] = 0;
    d.hand_count[at(p)]--;

    const auto& ks = kCardKindSpecs[at(k)];
    const int sp = ks.species[side];
    const SlotPos slot = card_side_slot(ks.type, side);
    const bool is_free = (mode == kPlayFreeOne || mode == kPlayFreeAll);
    const int cost = is_free ? 0 : kSpeciesSpecs[at(sp)].cost;

    d.pending_play_mode = static_cast<std::int8_t>(mode);
    d.pending_card_id = static_cast<std::int16_t>(cid);
    d.pending_card_kind = static_cast<std::int16_t>(k);
    d.pending_side = static_cast<std::int8_t>(side);
    d.pending_tree_idx = -1;
    d.pending_pay_left = static_cast<std::int8_t>(cost);
    d.pending_pay_min_kind = 0;
    d.pending_bonus_ok = 1;
    d.pending_paid_count = 0;

    if (slot == kSlotTree) {
      enter_pay_or_complete(d);
      return;
    }

    int first_t = -1, elig_cnt = 0;
    for (int t = 0; t < d.tree_count[at(p)]; ++t) {
      if (can_place_on_tree(d, p, t, sp, slot)) {
        if (first_t < 0) first_t = t;
        elig_cnt++;
      }
    }
    if (elig_cnt == 0) throw std::invalid_argument("forestshuffle: no eligible tree for dweller");
    if (elig_cnt == 1) {
      d.pending_tree_idx = static_cast<std::int8_t>(first_t);
      enter_pay_or_complete(d);
    } else {
      d.phase = kPhasePickTree;
    }
  };

  auto play_sapling = [&](int k, PlayMode mode) {
    int cid = -1;
    if (mode == kPlayFreeAll && d.pending_free_arg == kFreeArgSapling) {
      for (int c = 0; c < kNumCards; ++c) {
        if (d.hand_cards[at(p)][at(c)] == 1 && d.vole_allowed[at(p)][at(c)] == 1 &&
            kPhysicalCards[at(c)].kind == k) {
          cid = c;
          break;
        }
      }
    } else {
      cid = find_lowest_hand_card_of_kind(d, p, k);
    }
    if (cid < 0) throw std::invalid_argument("forestshuffle: sapling card kind not in hand");
    d.hand_cards[at(p)][at(cid)] = 0;
    d.vole_allowed[at(p)][at(cid)] = 0;
    d.hand_count[at(p)]--;
    mark_facedown_played(d, p);

    d.pending_play_mode = static_cast<std::int8_t>(mode);
    const int t = d.tree_count[at(p)]++;
    d.tree_species[at(p)][at(t)] = kSpTreeSapling;
    d.tree_faceup_card[at(p)][at(t)] = -1;
    d.tree_sapling_card[at(p)][at(t)] = static_cast<std::int16_t>(cid);
    d.sapling_count[at(p)]++;

    if (!flip_card_to_clearing(d)) {
      finish_game(d);
      return;
    }
    trigger_passives(d, p, kSpTreeSapling, kSlotSapling, t);
    if (d.terminal) {
      finish_game(d);
      return;
    }
    recompute_scores(d);

    if (mode == kPlayFreeAll && d.pending_free_arg == kFreeArgSapling) {
      if (can_play_any_free_arg(d, p, kFreeArgSapling)) {
        d.phase = kPhaseFreePlayAll;
      } else {
        dispatch_pending_or_end_turn(d);
      }
    } else if (mode == kPlayMole) {
      if (can_play_any_paid(d, p)) d.phase = kPhaseMole;
      else finish_mole_phase(d);
    } else {
      dispatch_pending_or_end_turn(d);
    }
  };

  switch (d.phase) {
    case kPhaseMain:
      if (action == kActDrawDeck) {
        draw_one_to_hand(d, p);
        if (d.terminal) break;
        if (d.hand_count[at(p)] < kHandLimit) d.phase = kPhaseDrawSecond;
        else dispatch_pending_or_end_turn(d);
      } else if (action >= kActClearingBase && action < kActClearingBase + kNumCardKinds) {
        const int cid = find_lowest_clearing_card_of_kind(d, action - kActClearingBase);
        if (cid < 0) throw std::invalid_argument("forestshuffle: clearing card not found");
        d.clearing[at(cid)] = 0;
        d.clearing_count--;
        d.hand_cards[at(p)][at(cid)] = 1;
        d.hand_known_public[at(p)][at(cid)] = 1;
        d.hand_count[at(p)]++;
        if (d.hand_count[at(p)] < kHandLimit) d.phase = kPhaseDrawSecond;
        else dispatch_pending_or_end_turn(d);
      } else if (action >= kActHandSide0Base && action < kActHandSide0Base + kNumCardKinds) {
        start_faceup_play(action - kActHandSide0Base, 0, kPlayNormal);
      } else if (action >= kActHandSide1Base && action < kActHandSide1Base + kNumCardKinds) {
        start_faceup_play(action - kActHandSide1Base, 1, kPlayNormal);
      } else if (action >= kActHandSaplingBase && action < kActHandSaplingBase + kNumCardKinds) {
        play_sapling(action - kActHandSaplingBase, kPlayNormal);
      } else if (action == kActDone) {
        dispatch_pending_or_end_turn(d);
      } else {
        throw std::invalid_argument("forestshuffle: illegal action in kPhaseMain");
      }
      break;

    case kPhaseDrawSecond:
      if (action == kActDrawDeck) {
        draw_one_to_hand(d, p);
        if (!d.terminal) dispatch_pending_or_end_turn(d);
      } else if (action >= kActClearingBase && action < kActClearingBase + kNumCardKinds) {
        const int cid = find_lowest_clearing_card_of_kind(d, action - kActClearingBase);
        if (cid < 0) throw std::invalid_argument("forestshuffle: clearing card not found (draw2)");
        d.clearing[at(cid)] = 0;
        d.clearing_count--;
        d.hand_cards[at(p)][at(cid)] = 1;
        d.hand_known_public[at(p)][at(cid)] = 1;
        d.hand_count[at(p)]++;
        dispatch_pending_or_end_turn(d);
      } else if (action == kActDone) {
        dispatch_pending_or_end_turn(d);
      } else {
        throw std::invalid_argument("forestshuffle: illegal action in kPhaseDrawSecond");
      }
      break;

    case kPhasePickTree: {
      const int t = action - kActPickTreeBase;
      if (t < 0 || t >= d.tree_count[at(p)]) throw std::invalid_argument("forestshuffle: invalid tree idx");
      d.pending_tree_idx = static_cast<std::int8_t>(t);
      enter_pay_or_complete(d);
      break;
    }

    case kPhasePay: {
      const int k = action - kActHandSide0Base;
      if (k < d.pending_pay_min_kind || k >= kNumCardKinds) {
        throw std::invalid_argument("forestshuffle: invalid pay card kind");
      }
      const int cid = find_lowest_hand_card_of_kind(d, p, k);
      if (cid < 0) throw std::invalid_argument("forestshuffle: pay card not in hand");
      d.hand_cards[at(p)][at(cid)] = 0;
      d.hand_known_public[at(p)][at(cid)] = 0;
      d.hand_maybe_facedown[at(p)][at(cid)] = 0;
      d.hand_count[at(p)]--;
      d.clearing[at(cid)] = 1;
      d.clearing_count++;
      d.pending_paid_count++;
      d.pending_pay_left--;
      d.pending_pay_min_kind = static_cast<std::int16_t>(k);

      const int target_sym = kCardKindSpecs[at(d.pending_card_kind)].tree_sym[d.pending_side];
      if (!card_has_tree_sym(cid, target_sym)) d.pending_bonus_ok = 0;

      if (d.pending_pay_left == 0) {
        complete_card_play(d);
      } else {
        int avail = 0;
        for (int c = 0; c < kNumCards; ++c) {
          if (d.hand_cards[at(p)][at(c)] == 1 && kPhysicalCards[at(c)].kind >= k) avail++;
        }
        if (avail == d.pending_pay_left) {
          for (int c = 0; c < kNumCards; ++c) {
            if (d.hand_cards[at(p)][at(c)] == 1 && kPhysicalCards[at(c)].kind >= k) {
              d.hand_cards[at(p)][at(c)] = 0;
              d.hand_known_public[at(p)][at(c)] = 0;
              d.hand_maybe_facedown[at(p)][at(c)] = 0;
              d.hand_count[at(p)]--;
              d.clearing[at(c)] = 1;
              d.clearing_count++;
              d.pending_paid_count++;
              d.pending_pay_left--;
              if (!card_has_tree_sym(c, target_sym)) d.pending_bonus_ok = 0;
            }
          }
          complete_card_play(d);
        }
      }
      break;
    }

    case kPhaseRaccoon:
      if (action == kActDone) {
        const int n = d.pending_raccoon_placed;
        d.pending_raccoon_placed = 0;
        d.raccoon_min_kind[at(p)] = 0;
        for (int i = 0; i < n; ++i) {
          if (!draw_one_to_hand(d, p)) break;
        }
        if (!d.terminal) {
          recompute_scores(d);
          dispatch_pending_or_end_turn(d);
        }
      } else if (action >= kActHandSide0Base && action < kActHandSide0Base + kNumCardKinds) {
        const int k = action - kActHandSide0Base;
        const int cid = find_lowest_hand_card_of_kind(d, p, k);
        if (cid < 0) throw std::invalid_argument("forestshuffle: raccoon card not in hand");
        d.hand_cards[at(p)][at(cid)] = 0;
        d.hand_count[at(p)]--;
        mark_facedown_played(d, p);
        d.cave_secret[at(p)][at(cid)] = 1;
        d.secret_cave_count[at(p)]++;
        d.cave_count[at(p)]++;
        d.pending_raccoon_placed++;
        d.raccoon_min_kind[at(p)] = static_cast<std::int16_t>(k);
        recompute_scores(d);
        if (d.hand_count[at(p)] == 0) {
          const int n = d.pending_raccoon_placed;
          d.pending_raccoon_placed = 0;
          d.raccoon_min_kind[at(p)] = 0;
          for (int i = 0; i < n; ++i) {
            if (!draw_one_to_hand(d, p)) break;
          }
          if (!d.terminal) dispatch_pending_or_end_turn(d);
        }
      } else {
        throw std::invalid_argument("forestshuffle: illegal action in kPhaseRaccoon");
      }
      break;

    case kPhaseFreePlay:
      if (action == kActDone) {
        dispatch_pending_or_end_turn(d);
      } else if (action >= kActHandSide0Base && action < kActHandSide0Base + kNumCardKinds) {
        start_faceup_play(action - kActHandSide0Base, 0, kPlayFreeOne);
      } else if (action >= kActHandSide1Base && action < kActHandSide1Base + kNumCardKinds) {
        start_faceup_play(action - kActHandSide1Base, 1, kPlayFreeOne);
      } else {
        throw std::invalid_argument("forestshuffle: illegal action in kPhaseFreePlay");
      }
      break;

    case kPhaseFreePlayAll:
      if (action == kActDone) {
        dispatch_pending_or_end_turn(d);
      } else if (action >= kActHandSaplingBase && action < kActHandSaplingBase + kNumCardKinds) {
        play_sapling(action - kActHandSaplingBase, kPlayFreeAll);
      } else if (action >= kActHandSide0Base && action < kActHandSide0Base + kNumCardKinds) {
        start_faceup_play(action - kActHandSide0Base, 0, kPlayFreeAll);
      } else if (action >= kActHandSide1Base && action < kActHandSide1Base + kNumCardKinds) {
        start_faceup_play(action - kActHandSide1Base, 1, kPlayFreeAll);
      } else {
        throw std::invalid_argument("forestshuffle: illegal action in kPhaseFreePlayAll");
      }
      break;

    case kPhaseMole:
      if (action == kActDone) {
        finish_mole_phase(d);
      } else if (action >= kActHandSide0Base && action < kActHandSide0Base + kNumCardKinds) {
        start_faceup_play(action - kActHandSide0Base, 0, kPlayMole);
      } else if (action >= kActHandSide1Base && action < kActHandSide1Base + kNumCardKinds) {
        start_faceup_play(action - kActHandSide1Base, 1, kPlayMole);
      } else if (action >= kActHandSaplingBase && action < kActHandSaplingBase + kNumCardKinds) {
        play_sapling(action - kActHandSaplingBase, kPlayMole);
      } else {
        throw std::invalid_argument("forestshuffle: illegal action in kPhaseMole");
      }
      break;

    case kPhaseTakeClearing:
      if (action == kActDone) {
        dispatch_pending_or_end_turn(d);
      } else if (action >= kActClearingBase && action < kActClearingBase + kNumCardKinds) {
        const int k = action - kActClearingBase;
        int cid = -1;
        for (int c = 0; c < kNumCards; ++c) {
          if (d.clearing[at(c)] == 1 && kPhysicalCards[at(c)].kind == k &&
              card_matches_take_filter(c, d.pending_take_filter)) {
            cid = c;
            break;
          }
        }
        if (cid < 0) throw std::invalid_argument("forestshuffle: take clearing card not found");
        d.clearing[at(cid)] = 0;
        d.clearing_count--;
        if (d.pending_take_dest == 1) {
          d.cave_public[at(p)][at(cid)] = 1;
          d.cave_count[at(p)]++;
          recompute_scores(d);
        } else {
          d.hand_cards[at(p)][at(cid)] = 1;
          d.hand_known_public[at(p)][at(cid)] = 1;
          d.hand_count[at(p)]++;
        }
        d.pending_take_left--;
        // Check if more eligible cards remain
        bool more = (d.pending_take_left > 0) && (d.pending_take_dest == 1 || d.hand_count[at(p)] < kHandLimit);
        if (more) {
          bool any_match = false;
          for (int c = 0; c < kNumCards; ++c) {
            if (d.clearing[at(c)] == 1 && card_matches_take_filter(c, d.pending_take_filter)) {
              any_match = true;
              break;
            }
          }
          if (!any_match) more = false;
        }
        if (!more) dispatch_pending_or_end_turn(d);
      } else {
        throw std::invalid_argument("forestshuffle: illegal action in kPhaseTakeClearing");
      }
      break;
  }
}

bool ForestShuffleRules::validate_action(const IGameState& state, ActionId action) const {
  const auto leg = legal_actions(state);
  return std::find(leg.begin(), leg.end(), action) != leg.end();
}

void ForestShuffleRules::do_action_fast_impl(IGameState& state, ActionId action, std::mt19937_64& /*rng*/) const {
  apply_action(state, action);
}

UndoToken ForestShuffleRules::do_action_deterministic_impl(IGameState& state, ActionId action) const {
  auto& st = checked_cast<ForestShuffleState>(state);
  st.undo_stack_.push_back(st.data);
  UndoToken tok;
  tok.undo_depth = static_cast<std::uint32_t>(st.undo_stack_.size());
  apply_action(state, action);
  return tok;
}

void ForestShuffleRules::undo_action_impl(IGameState& state, const UndoToken& /*token*/) const {
  auto& st = checked_cast<ForestShuffleState>(state);
  if (st.undo_stack_.empty()) return;
  st.data = st.undo_stack_.back();
  st.undo_stack_.pop_back();
}

ActionId ForestShuffleRules::public_action(const IGameState& state, ActionId action) const {
  const auto& d = checked_cast<ForestShuffleState>(state).data;
  if (action >= kActHandSaplingBase && action < kActHandSaplingBase + kNumCardKinds) {
    return kActHiddenStandIn;
  }
  if (d.phase == kPhaseRaccoon && action >= kActHandSide0Base && action < kActHandSide0Base + kNumCardKinds) {
    return kActHiddenStandIn;
  }
  return action;
}

std::vector<PublicEvent> extract_events_forestshuffle(const IGameState& before, ActionId action,
                                                      const IGameState& after, int /*perspective*/) {
  const auto& b = checked_cast<ForestShuffleState>(before).data;
  const auto& a = checked_cast<ForestShuffleState>(after).data;
  const int actor = b.current_player;
  std::vector<PublicEvent> out;

  auto emit_pay = [&](int ck, int tk) {
    AnyMap m;
    m["actor"] = std::any(actor);
    m["card_kind"] = std::any(ck);
    m["target_kind"] = std::any(tk);
    out.emplace_back("pay_card", std::move(m));
  };

  if (b.phase == kPhaseMain || b.phase == kPhaseDrawSecond ||
      (b.phase == kPhaseTakeClearing && b.pending_take_dest == 0)) {
    if (action >= kActClearingBase && action < kActClearingBase + kNumCardKinds) {
      AnyMap m;
      m["actor"] = std::any(actor);
      m["card_kind"] = std::any(static_cast<int>(action - kActClearingBase));
      out.emplace_back("take_clearing", std::move(m));
    } else if (action == kActDrawDeck) {
      AnyMap m;
      m["actor"] = std::any(actor);
      out.emplace_back("draw_deck", std::move(m));
    }
  }
  if (b.phase == kPhasePay && action >= kActHandSide0Base && action < kActHandSide0Base + kNumCardKinds) {
    const int k = static_cast<int>(action - kActHandSide0Base);
    const int tk = static_cast<int>(b.pending_card_kind);
    emit_pay(k, tk);
    if (b.pending_pay_left > 1 && a.phase != kPhasePay) {
      const int cid0 = find_lowest_hand_card_of_kind(b, actor, k);
      for (int c = 0; c < kNumCards; ++c) {
        if (c != cid0 && b.hand_cards[at(actor)][at(c)] == 1 && kPhysicalCards[at(c)].kind >= k) {
          emit_pay(static_cast<int>(kPhysicalCards[at(c)].kind), tk);
        }
      }
    }
  }
  if (b.phase == kPhasePickTree && b.pending_pay_left > 0 && b.hand_count[at(actor)] == b.pending_pay_left) {
    const int tk = static_cast<int>(b.pending_card_kind);
    for (int c = 0; c < kNumCards; ++c) {
      if (b.hand_cards[at(actor)][at(c)] == 1 && kPhysicalCards[at(c)].kind >= 0) {
        emit_pay(static_cast<int>(kPhysicalCards[at(c)].kind), tk);
      }
    }
  }
  if ((b.phase == kPhaseMain || b.phase == kPhaseFreePlay || b.phase == kPhaseFreePlayAll || b.phase == kPhaseMole) &&
      action >= kActHandSide0Base && action < kActHandSide1Base + kNumCardKinds) {
    const int k = (action < kActHandSide1Base) ? (action - kActHandSide0Base) : (action - kActHandSide1Base);
    const int side = (action < kActHandSide1Base) ? 0 : 1;
    AnyMap m;
    m["actor"] = std::any(actor);
    m["card_kind"] = std::any(k);
    m["side"] = std::any(side);
    out.emplace_back("play_card", std::move(m));
    const bool is_free = (b.phase == kPhaseFreePlay || b.phase == kPhaseFreePlayAll);
    const int sp = kCardKindSpecs[at(k)].species[side];
    const int cost = is_free ? 0 : static_cast<int>(kSpeciesSpecs[at(sp)].cost);
    if (cost > 0 && a.phase != kPhasePickTree && (b.hand_count[at(actor)] - 1) == cost) {
      const int played_cid = find_lowest_hand_card_of_kind(b, actor, k);
      for (int c = 0; c < kNumCards; ++c) {
        if (c != played_cid && b.hand_cards[at(actor)][at(c)] == 1 && kPhysicalCards[at(c)].kind >= 0) {
          emit_pay(static_cast<int>(kPhysicalCards[at(c)].kind), k);
        }
      }
    }
  }
  if (a.sapling_count[at(actor)] > b.sapling_count[at(actor)] ||
      a.secret_cave_count[at(actor)] > b.secret_cave_count[at(actor)]) {
    AnyMap m;
    m["actor"] = std::any(actor);
    out.emplace_back("facedown_play", std::move(m));
  }
  return out;
}

}  // namespace board_ai::forestshuffle
