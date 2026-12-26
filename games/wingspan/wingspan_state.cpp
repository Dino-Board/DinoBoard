#include "wingspan_state.h"

#include <algorithm>
#include <numeric>
#include <random>
#include <stdexcept>

#include "../../engine/core/masked_state.h"
#include "../../engine/core/schema_hash.h"
#include "../../engine/core/viz_runtime.h"

namespace board_ai::wingspan {

namespace {

enum : viz::FieldId {
  kCurrentPlayer = 0,
  kTerminal,
  kWinner,
  kPly,
  kPhase,
  kDeckMode,
  kGoalBoardType,
  kIncludeLangBonuses,
  kPowerfulBirdsMode,
  kIncludeSwiftStart,
  kRound,
  kFirstPlayer,
  kTurnOwner,
  kActsMask,
  kCubesLeft,
  kRoundGoals,
  kRoundGoalPts,
  kFeederCount,
  kFeederDice,
  kTrayBirds,
  kDisplayPicksLeft,
  kDisplayBirds,
  kBirdDeckSize,
  kBirdDiscardSize,
  kBonusDeckSize,
  kBonusDiscardSize,
  kBirdKnownDiscarded,
  kBirdKnownTucked,
  kBonusKnownDiscarded,
  kFood,
  kHabCount,
  kSlotBird,
  kSlotEggs,
  kSlotCached,
  kSlotTucked,
  kPinkUsed,
  kHandCount,
  kBonusCount,
  kHandKnownPublic,
  kHandMaybePublic,
  kPublicVp,
  kFinalVp,
  kResumePoint,
  kActiveHabitat,
  kBrownCol,
  kActiveSlot,
  kActiveSpecBird,
  kPendingBird,
  kPendingHab,
  kPendingForcedHab,
  kPendingIsAdditional,
  kPendingTrade,
  kPendingCount,
  kPendingCacheDest,
  kPendingFoodMask,
  kPendingCanReroll,
  kPendingNestFilter,
  kPendingHabFilter,
  kPendingExcludeSlot,
  kPendingLaidSlotMask,
  kPendingSecondActor,
  kPendingFoodRem,
  kPendingWildRem,
  kPendingIsOrCost,
  kPendingSubHalf,
  kTurnGainedFoodMask,
  kPendingEotDiscards,
  kPinkQLen,
  kPinkQPlayer,
  kPinkQSlot,
  kPinkQKind,
  kSetupDealtBirds,
  kSetupDealtBonuses,
  kPendingCommits,
  kHandHasBird,
  kBonusHasCard,
  kPendingBonusChoices,
  kSeenDiscardedBonuses,
  kBirdDeck,
  kBirdDiscard,
  kBonusDeck,
  kBonusDiscard,
  kNumSchemaFields
};

inline std::size_t at(int i) { return static_cast<std::size_t>(i); }

template <typename Vec>
void fy_shuffle(Vec& vec, std::mt19937_64& rng) {
  for (int i = static_cast<int>(vec.size()) - 1; i > 0; --i) {
    const int j = static_cast<int>(rng() % static_cast<std::uint64_t>(i + 1));
    std::swap(vec[at(i)], vec[at(j)]);
  }
}

void init_empty_data(WingspanData& d, int goal_board, int lang_bonus, int powerful_mode, int swift_start) {
  d = WingspanData{};
  d.goal_board_type = static_cast<std::int8_t>(std::clamp(goal_board, 0, 1));
  d.include_lang_bonuses = static_cast<std::int8_t>(lang_bonus != 0 ? 1 : 0);
  d.powerful_birds_mode = static_cast<std::int8_t>(std::clamp(powerful_mode, 0, 2));
  d.include_swift_start = static_cast<std::int8_t>(swift_start != 0 ? 1 : 0);
  d.deck_mode = static_cast<std::uint8_t>(
      LegacyDeckModeForOptions(d.powerful_birds_mode, d.include_swift_start));
  d.round_goals.fill(-1);
  d.feeder_dice.fill(-1);
  d.tray_birds.fill(-1);
  d.display_birds.fill(-1);
  d.bird_known_discarded.fill(0);
  d.bird_known_tucked.fill(0);
  d.bonus_known_discarded.fill(0);
  d.pink_q_player.fill(-1);
  d.pink_q_slot.fill(-1);
  d.pink_q_kind.fill(0);
  d.bird_deck.fill(-1);
  d.bird_discard.fill(-1);
  d.bonus_deck.fill(-1);
  d.bonus_discard.fill(-1);
  for (int p = 0; p < kNumPlayers; ++p) {
    d.hand_known_public[at(p)].fill(0);
    d.hand_maybe_public[at(p)].fill(0);
    d.setup_dealt_birds[at(p)].fill(-1);
    d.setup_dealt_bonuses[at(p)].fill(-1);
    d.pending_commits[at(p)].fill(0);
    d.hand_has_bird[at(p)].fill(0);
    d.bonus_has_card[at(p)].fill(0);
    d.pending_bonus_choices[at(p)].fill(-1);
    d.seen_discarded_bonuses[at(p)].fill(0);
    for (int h = 0; h < kNumHabitats; ++h) {
      d.slot_bird[at(p)][at(h)].fill(-1);
    }
  }
}

}  // namespace

const viz::VisibilitySchema& WingspanState::schema() {
  static const viz::VisibilitySchema s = []() {
    viz::VisibilitySchema sc;
    sc.n_players = kNumPlayers;
    viz::declare_field(sc, "current_player", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "terminal", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "winner", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "ply", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "phase", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "deck_mode", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "goal_board_type", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "include_lang_bonuses", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "powerful_birds_mode", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "include_swift_start", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "round", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "first_player", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "turn_owner", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "acts_mask", viz::all_public({kNumPlayers}, kNumPlayers));
    viz::declare_field(sc, "cubes_left", viz::all_public({kNumPlayers}, kNumPlayers));
    viz::declare_field(sc, "round_goals", viz::all_public({kNumRounds}, kNumPlayers));
    viz::declare_field(sc, "round_goal_pts", viz::all_public({kNumPlayers, kNumRounds}, kNumPlayers));
    viz::declare_field(sc, "feeder_count", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "feeder_dice", viz::all_public({kNumFeederDice}, kNumPlayers));
    viz::declare_field(sc, "tray_birds", viz::all_public({kTraySize}, kNumPlayers));
    viz::declare_field(sc, "display_picks_left", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "display_birds", viz::all_public({kMaxDisplayBirds}, kNumPlayers));
    viz::declare_field(sc, "bird_deck_size", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "bird_discard_size", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "bonus_deck_size", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "bonus_discard_size", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "bird_known_discarded", viz::all_public({kNumBirds}, kNumPlayers));
    viz::declare_field(sc, "bird_known_tucked", viz::all_public({kNumBirds}, kNumPlayers));
    viz::declare_field(sc, "bonus_known_discarded", viz::all_public({kNumBonuses}, kNumPlayers));
    viz::declare_field(sc, "food", viz::all_public({kNumPlayers, kNumFoods}, kNumPlayers));
    viz::declare_field(sc, "hab_count", viz::all_public({kNumPlayers, kNumHabitats}, kNumPlayers));
    viz::declare_field(sc, "slot_bird", viz::all_public({kNumPlayers, kNumHabitats, kMaxHabitatSlots}, kNumPlayers));
    viz::declare_field(sc, "slot_eggs", viz::all_public({kNumPlayers, kNumHabitats, kMaxHabitatSlots}, kNumPlayers));
    viz::declare_field(sc, "slot_cached", viz::all_public({kNumPlayers, kNumHabitats, kMaxHabitatSlots}, kNumPlayers));
    viz::declare_field(sc, "slot_tucked", viz::all_public({kNumPlayers, kNumHabitats, kMaxHabitatSlots}, kNumPlayers));
    viz::declare_field(sc, "pink_used", viz::all_public({kNumPlayers, kNumHabitats, kMaxHabitatSlots}, kNumPlayers));
    viz::declare_field(sc, "hand_count", viz::all_public({kNumPlayers}, kNumPlayers));
    viz::declare_field(sc, "bonus_count", viz::all_public({kNumPlayers}, kNumPlayers));
    viz::declare_field(sc, "hand_known_public", viz::all_public({kNumPlayers, kNumBirds}, kNumPlayers));
    viz::declare_field(sc, "hand_maybe_public", viz::all_public({kNumPlayers, kNumBirds}, kNumPlayers));
    viz::declare_field(sc, "public_vp", viz::all_public({kNumPlayers}, kNumPlayers));
    viz::declare_field(sc, "final_vp", viz::all_public({kNumPlayers}, kNumPlayers));
    viz::declare_field(sc, "resume_point", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "active_habitat", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "brown_col", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "active_slot", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "active_spec_bird", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "pending_bird", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "pending_hab", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "pending_forced_hab", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "pending_is_additional", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "pending_trade", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "pending_count", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "pending_cache_dest", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "pending_food_mask", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "pending_can_reroll", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "pending_nest_filter", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "pending_hab_filter", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "pending_exclude_slot", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "pending_laid_slot_mask", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "pending_second_actor", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "pending_food_rem", viz::all_public({kNumFoods}, kNumPlayers));
    viz::declare_field(sc, "pending_wild_rem", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "pending_is_or_cost", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "pending_sub_half", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "turn_gained_food_mask", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "pending_eot_discards", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "pink_q_len", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "pink_q_player", viz::all_public({kMaxPinkQueue}, kNumPlayers));
    viz::declare_field(sc, "pink_q_slot", viz::all_public({kMaxPinkQueue}, kNumPlayers));
    viz::declare_field(sc, "pink_q_kind", viz::all_public({kMaxPinkQueue}, kNumPlayers));
    viz::declare_field(sc, "setup_dealt_birds", viz::owner_only_first_axis({kNumPlayers, kStartDealBirds}, kNumPlayers));
    viz::declare_field(sc, "setup_dealt_bonuses", viz::owner_only_first_axis({kNumPlayers, kStartDealBonuses}, kNumPlayers));
    viz::declare_field(sc, "pending_commits", viz::owner_only_first_axis({kNumPlayers, 3}, kNumPlayers));
    viz::declare_field(sc, "hand_has_bird", viz::owner_only_first_axis({kNumPlayers, kNumBirds}, kNumPlayers));
    viz::declare_field(sc, "bonus_has_card", viz::owner_only_first_axis({kNumPlayers, kNumBonuses}, kNumPlayers));
    viz::declare_field(sc, "pending_bonus_choices", viz::owner_only_first_axis({kNumPlayers, kMaxBonusDrawChoices}, kNumPlayers));
    viz::declare_field(sc, "seen_discarded_bonuses", viz::owner_only_first_axis({kNumPlayers, kNumBonuses}, kNumPlayers));
    viz::declare_field(sc, "bird_deck", viz::all_hidden({kNumBirds}, kNumPlayers));
    viz::declare_field(sc, "bird_discard", viz::all_hidden({kNumBirds}, kNumPlayers));
    viz::declare_field(sc, "bonus_deck", viz::all_hidden({kNumBonuses}, kNumPlayers));
    viz::declare_field(sc, "bonus_discard", viz::all_hidden({kNumBonuses}, kNumPlayers));
    if (static_cast<viz::FieldId>(sc.fields.size()) != kNumSchemaFields) {
      throw std::logic_error("WingspanState::schema field count mismatch");
    }
    return sc;
  }();
  return s;
}

WingspanState::WingspanState()
    : WingspanState(kGoalBoardGreen, 1, kPowerfulRemovePlusDuck, 1, false) {}

WingspanState::WingspanState(DeckMode mode) {
  int pb = kPowerfulRemovePlusDuck;
  int ss = 1;
  if (mode == kDeckFull180) {
    pb = kPowerfulIncludeAll;
    ss = 1;
  } else if (mode == kDeckBgaBaseNoBig4) {
    pb = kPowerfulRemoveBig4;
    ss = 0;
  }
  randomize_options_on_reset_ = false;
  reset_with_seed_and_options(0x57494E475350414EULL, kGoalBoardGreen, 1, pb, ss);
  data.deck_mode = static_cast<std::uint8_t>(mode);
}

WingspanState::WingspanState(int goal_board, int lang_bonus, int powerful_mode, int swift_start,
                             bool randomize_on_reset)
    : randomize_options_on_reset_(randomize_on_reset) {
  configure_options(goal_board, lang_bonus, powerful_mode, swift_start);
  reset_with_seed(0x57494E475350414EULL);
}

void WingspanState::configure_options(int goal_board, int lang_bonus, int powerful_mode,
                                      int swift_start) {
  data.goal_board_type = static_cast<std::int8_t>(std::clamp(goal_board, 0, 1));
  data.include_lang_bonuses = static_cast<std::int8_t>(lang_bonus != 0 ? 1 : 0);
  data.powerful_birds_mode = static_cast<std::int8_t>(std::clamp(powerful_mode, 0, 2));
  data.include_swift_start = static_cast<std::int8_t>(swift_start != 0 ? 1 : 0);
  data.deck_mode = static_cast<std::uint8_t>(
      LegacyDeckModeForOptions(data.powerful_birds_mode, data.include_swift_start));
}

void WingspanState::reset_with_seed(std::uint64_t seed) {
  IGameState::reset_step_count_base();
  int gb = data.goal_board_type;
  int lb = data.include_lang_bonuses;
  int pb = data.powerful_birds_mode;
  int ss = data.include_swift_start;
  if (randomize_options_on_reset_) {
    std::mt19937_64 opt_rng(seed ^ 0x3C6EF372FE94F82AULL);
    auto u01 = [&]() {
      return static_cast<double>(opt_rng() >> 11) * (1.0 / 9007199254740992.0);
    };
    if (u01() < 0.55) {
      gb = kGoalBoardGreen;
      lb = 1;
      pb = kPowerfulRemovePlusDuck;
      ss = 1;
    } else {
      gb = (u01() < 0.30) ? kGoalBoardBlue : kGoalBoardGreen;
      lb = (u01() < 0.25) ? 0 : 1;
      const double up = u01();
      pb = (up < 0.35) ? kPowerfulIncludeAll
                       : ((up < 0.70) ? kPowerfulRemoveBig4 : kPowerfulRemovePlusDuck);
      ss = (u01() < 0.35) ? 0 : 1;
    }
  }
  reset_with_seed_and_options(seed, gb, lb, pb, ss);
}

void WingspanState::reset_with_seed_and_mode(std::uint64_t seed, DeckMode mode) {
  int pb = kPowerfulRemovePlusDuck;
  int ss = 1;
  if (mode == kDeckFull180) {
    pb = kPowerfulIncludeAll;
    ss = 1;
  } else if (mode == kDeckBgaBaseNoBig4) {
    pb = kPowerfulRemoveBig4;
    ss = 0;
  }
  reset_with_seed_and_options(seed, kGoalBoardGreen, 1, pb, ss);
  data.deck_mode = static_cast<std::uint8_t>(mode);
}

void WingspanState::reset_with_seed_and_options(std::uint64_t seed, int goal_board, int lang_bonus,
                                                int powerful_mode, int swift_start) {
  IGameState::reset_step_count_base();
  init_empty_data(data, goal_board, lang_bonus, powerful_mode, swift_start);
  undo_stack_.clear();

  std::mt19937_64 rng(seed);

  std::vector<int> birds;
  birds.reserve(kNumBirds);
  for (int b = 0; b < kNumBirds; ++b) {
    if (data.is_bird_enabled(b)) birds.push_back(b);
  }
  fy_shuffle(birds, rng);
  data.bird_deck_size = static_cast<std::int16_t>(birds.size());
  for (int i = 0; i < data.bird_deck_size; ++i) {
    data.bird_deck[at(i)] = static_cast<std::int16_t>(birds[at(i)]);
  }

  std::vector<int> bonuses;
  bonuses.reserve(kNumBonuses);
  for (int bn = 0; bn < kNumBonuses; ++bn) {
    if (data.is_bonus_enabled(bn)) bonuses.push_back(bn);
  }
  fy_shuffle(bonuses, rng);
  data.bonus_deck_size = static_cast<std::int8_t>(bonuses.size());
  for (int i = 0; i < data.bonus_deck_size; ++i) {
    data.bonus_deck[at(i)] = static_cast<std::int8_t>(bonuses[at(i)]);
  }

  std::array<int, kNumGoalTiles> tiles{};
  std::iota(tiles.begin(), tiles.end(), 0);
  fy_shuffle(tiles, rng);
  for (int r = 0; r < kNumRounds; ++r) {
    const int side = static_cast<int>(rng() & 1ULL) << 3;
    data.round_goals[at(r)] = static_cast<std::int8_t>(tiles[at(r)] | side);
  }

  roll_all_feeder_dice(rng);
  refill_tray(rng);

  for (int p = 0; p < kNumPlayers; ++p) {
    for (int i = 0; i < kStartDealBirds; ++i) {
      data.setup_dealt_birds[at(p)][at(i)] = static_cast<std::int16_t>(draw_bird_card(rng));
    }
    for (int i = 0; i < kStartDealBonuses; ++i) {
      data.setup_dealt_bonuses[at(p)][at(i)] = static_cast<std::int8_t>(draw_bonus_card(rng));
    }
    data.acts_mask[at(p)] = 1;
    data.cubes_left[at(p)] = kTurnsPerRound[0];
  }
  data.phase = kPhaseSetup;
  data.current_player = 0;
  data.first_player = 0;
  data.turn_owner = 0;

  viz::init_viz(*this, schema());
}

StateHash64 WingspanState::state_hash() const {
  const int p = current_player();
  return state_hash_for_perspective(p >= 0 && p < kNumPlayers ? p : 0);
}

void WingspanState::hash_field_slot(Hasher& h, viz::FieldId fid, const std::vector<int>& idx) const {
  const auto& d = data;
  switch (fid) {
    case kCurrentPlayer:         h.add(d.current_player + 3); return;
    case kTerminal:              h.add(d.terminal ? 1 : 0); return;
    case kWinner:                h.add(d.winner + 5); return;
    case kPly:                   h.add(d.ply + 7); return;
    case kPhase:                 h.add(d.phase + 11); return;
    case kDeckMode:              h.add(static_cast<int>(d.deck_mode) + 13); return;
    case kGoalBoardType:         h.add(d.goal_board_type + 367); return;
    case kIncludeLangBonuses:    h.add(d.include_lang_bonuses + 373); return;
    case kPowerfulBirdsMode:     h.add(d.powerful_birds_mode + 379); return;
    case kIncludeSwiftStart:     h.add(d.include_swift_start + 383); return;
    case kRound:                 h.add(d.round + 17); return;
    case kFirstPlayer:           h.add(d.first_player + 19); return;
    case kTurnOwner:             h.add(d.turn_owner + 23); return;
    case kActsMask:              h.add(d.acts_mask[at(idx[0])] + 29); return;
    case kCubesLeft:             h.add(d.cubes_left[at(idx[0])] + 31); return;
    case kRoundGoals:            h.add(d.round_goals[at(idx[0])] + 37); return;
    case kRoundGoalPts:          h.add(d.round_goal_pts[at(idx[0])][at(idx[1])] + 41); return;
    case kFeederCount:           h.add(d.feeder_count + 43); return;
    case kFeederDice:            h.add(d.feeder_dice[at(idx[0])] + 47); return;
    case kTrayBirds:             h.add(d.tray_birds[at(idx[0])] + 53); return;
    case kDisplayPicksLeft:      h.add(d.display_picks_left + 59); return;
    case kDisplayBirds:          h.add(d.display_birds[at(idx[0])] + 61); return;
    case kBirdDeckSize:          h.add(d.bird_deck_size + 67); return;
    case kBirdDiscardSize:       h.add(d.bird_discard_size + 71); return;
    case kBonusDeckSize:         h.add(d.bonus_deck_size + 73); return;
    case kBonusDiscardSize:      h.add(d.bonus_discard_size + 79); return;
    case kBirdKnownDiscarded:    h.add(d.bird_known_discarded[at(idx[0])] + 83); return;
    case kBirdKnownTucked:       h.add(d.bird_known_tucked[at(idx[0])] + 389); return;
    case kBonusKnownDiscarded:   h.add(d.bonus_known_discarded[at(idx[0])] + 397); return;
    case kFood:                  h.add(d.food[at(idx[0])][at(idx[1])] + 89); return;
    case kHabCount:              h.add(d.hab_count[at(idx[0])][at(idx[1])] + 97); return;
    case kSlotBird:              h.add(d.slot_bird[at(idx[0])][at(idx[1])][at(idx[2])] + 101); return;
    case kSlotEggs:              h.add(d.slot_eggs[at(idx[0])][at(idx[1])][at(idx[2])] + 103); return;
    case kSlotCached:            h.add(d.slot_cached[at(idx[0])][at(idx[1])][at(idx[2])] + 107); return;
    case kSlotTucked:            h.add(d.slot_tucked[at(idx[0])][at(idx[1])][at(idx[2])] + 109); return;
    case kPinkUsed:              h.add(d.pink_used[at(idx[0])][at(idx[1])][at(idx[2])] + 113); return;
    case kHandCount:             h.add(d.hand_count[at(idx[0])] + 127); return;
    case kBonusCount:            h.add(d.bonus_count[at(idx[0])] + 131); return;
    case kHandKnownPublic:       h.add(d.hand_known_public[at(idx[0])][at(idx[1])] + 401); return;
    case kHandMaybePublic:       h.add(d.hand_maybe_public[at(idx[0])][at(idx[1])] + 409); return;
    case kPublicVp:              h.add(d.public_vp[at(idx[0])] + 137); return;
    case kFinalVp:               h.add(d.final_vp[at(idx[0])] + 139); return;
    case kResumePoint:           h.add(d.resume_point + 149); return;
    case kActiveHabitat:         h.add(d.active_habitat + 151); return;
    case kBrownCol:              h.add(d.brown_col + 157); return;
    case kActiveSlot:            h.add(d.active_slot + 163); return;
    case kActiveSpecBird:        h.add(d.active_spec_bird + 167); return;
    case kPendingBird:           h.add(d.pending_bird + 173); return;
    case kPendingHab:            h.add(d.pending_hab + 179); return;
    case kPendingForcedHab:      h.add(d.pending_forced_hab + 181); return;
    case kPendingIsAdditional:   h.add(d.pending_is_additional + 191); return;
    case kPendingTrade:          h.add(d.pending_trade + 193); return;
    case kPendingCount:          h.add(d.pending_count + 197); return;
    case kPendingCacheDest:      h.add(d.pending_cache_dest + 199); return;
    case kPendingFoodMask:       h.add(static_cast<int>(d.pending_food_mask) + 211); return;
    case kPendingCanReroll:      h.add(d.pending_can_reroll + 223); return;
    case kPendingNestFilter:     h.add(d.pending_nest_filter + 227); return;
    case kPendingHabFilter:      h.add(d.pending_hab_filter + 229); return;
    case kPendingExcludeSlot:    h.add(d.pending_exclude_slot + 233); return;
    case kPendingLaidSlotMask:   h.add(static_cast<int>(d.pending_laid_slot_mask) + 367); return;
    case kPendingSecondActor:    h.add(d.pending_second_actor + 239); return;
    case kPendingFoodRem:        h.add(d.pending_food_rem[at(idx[0])] + 241); return;
    case kPendingWildRem:        h.add(d.pending_wild_rem + 251); return;
    case kPendingIsOrCost:       h.add(d.pending_is_or_cost + 257); return;
    case kPendingSubHalf:        h.add(d.pending_sub_half + 263); return;
    case kTurnGainedFoodMask:    h.add(static_cast<int>(d.turn_gained_food_mask) + 269); return;
    case kPendingEotDiscards:    h.add(d.pending_eot_discards + 271); return;
    case kPinkQLen:              h.add(d.pink_q_len + 277); return;
    case kPinkQPlayer:           h.add(d.pink_q_player[at(idx[0])] + 281); return;
    case kPinkQSlot:             h.add(d.pink_q_slot[at(idx[0])] + 283); return;
    case kPinkQKind:             h.add(d.pink_q_kind[at(idx[0])] + 293); return;
    case kSetupDealtBirds:       h.add(d.setup_dealt_birds[at(idx[0])][at(idx[1])] + 307); return;
    case kSetupDealtBonuses:     h.add(d.setup_dealt_bonuses[at(idx[0])][at(idx[1])] + 311); return;
    case kPendingCommits:        h.add(d.pending_commits[at(idx[0])][at(idx[1])] + 313); return;
    case kHandHasBird:           h.add(d.hand_has_bird[at(idx[0])][at(idx[1])] + 317); return;
    case kBonusHasCard:          h.add(d.bonus_has_card[at(idx[0])][at(idx[1])] + 331); return;
    case kPendingBonusChoices:   h.add(d.pending_bonus_choices[at(idx[0])][at(idx[1])] + 337); return;
    case kSeenDiscardedBonuses:  h.add(d.seen_discarded_bonuses[at(idx[0])][at(idx[1])] + 341); return;
    case kBirdDeck:              h.add(d.bird_deck[at(idx[0])] + 347); return;
    case kBirdDiscard:           h.add(d.bird_discard[at(idx[0])] + 349); return;
    case kBonusDeck:             h.add(d.bonus_deck[at(idx[0])] + 353); return;
    case kBonusDiscard:          h.add(d.bonus_discard[at(idx[0])] + 359); return;
    default:                     return;
  }
}

void WingspanState::hash_field_bulk(Hasher& h, viz::FieldId fid, const viz::VizTensor& v,
                                    int perspective) const {
  const auto& d = data;
  switch (fid) {
    case kBirdKnownDiscarded:
      h.add(fid);
      h.add_pod_array(d.bird_known_discarded.data(), d.bird_known_discarded.size());
      return;
    case kBirdKnownTucked:
      h.add(fid);
      h.add_pod_array(d.bird_known_tucked.data(), d.bird_known_tucked.size());
      return;
    case kBonusKnownDiscarded:
      h.add(fid);
      h.add_pod_array(d.bonus_known_discarded.data(), d.bonus_known_discarded.size());
      return;
    case kHandKnownPublic:
      static_assert(sizeof(d.hand_known_public) == kNumPlayers * kNumBirds * sizeof(std::int8_t));
      h.add(fid);
      h.add_pod_array(&d.hand_known_public[0][0], kNumPlayers * kNumBirds);
      return;
    case kHandMaybePublic:
      static_assert(sizeof(d.hand_maybe_public) == kNumPlayers * kNumBirds * sizeof(std::int8_t));
      h.add(fid);
      h.add_pod_array(&d.hand_maybe_public[0][0], kNumPlayers * kNumBirds);
      return;
    case kSlotBird:
      static_assert(sizeof(d.slot_bird) == kNumPlayers * kNumBoardSlots * sizeof(std::int16_t));
      h.add(fid);
      h.add_pod_array(&d.slot_bird[0][0][0], kNumPlayers * kNumBoardSlots);
      return;
    case kSlotEggs:
      static_assert(sizeof(d.slot_eggs) == kNumPlayers * kNumBoardSlots * sizeof(std::int8_t));
      h.add(fid);
      h.add_pod_array(&d.slot_eggs[0][0][0], kNumPlayers * kNumBoardSlots);
      return;
    case kSlotCached:
      static_assert(sizeof(d.slot_cached) == kNumPlayers * kNumBoardSlots * sizeof(std::int8_t));
      h.add(fid);
      h.add_pod_array(&d.slot_cached[0][0][0], kNumPlayers * kNumBoardSlots);
      return;
    case kSlotTucked:
      static_assert(sizeof(d.slot_tucked) == kNumPlayers * kNumBoardSlots * sizeof(std::int8_t));
      h.add(fid);
      h.add_pod_array(&d.slot_tucked[0][0][0], kNumPlayers * kNumBoardSlots);
      return;
    case kPinkUsed:
      static_assert(sizeof(d.pink_used) == kNumPlayers * kNumBoardSlots * sizeof(std::int8_t));
      h.add(fid);
      h.add_pod_array(&d.pink_used[0][0][0], kNumPlayers * kNumBoardSlots);
      return;
    case kHandHasBird:
      h.add(fid);
      for (int p = 0; p < kNumPlayers; ++p) {
        h.add(p);
        if (p == perspective) h.add_pod_array(d.hand_has_bird[at(p)].data(), kNumBirds);
        else h.combine(kHiddenHashSentinel);
      }
      return;
    case kBonusHasCard:
      h.add(fid);
      for (int p = 0; p < kNumPlayers; ++p) {
        h.add(p);
        if (p == perspective) h.add_pod_array(d.bonus_has_card[at(p)].data(), kNumBonuses);
        else h.combine(kHiddenHashSentinel);
      }
      return;
    case kSeenDiscardedBonuses:
      h.add(fid);
      for (int p = 0; p < kNumPlayers; ++p) {
        h.add(p);
        if (p == perspective) h.add_pod_array(d.seen_discarded_bonuses[at(p)].data(), kNumBonuses);
        else h.combine(kHiddenHashSentinel);
      }
      return;
    case kBirdDeck:
    case kBirdDiscard:
    case kBonusDeck:
    case kBonusDiscard:
      h.add(fid);
      h.combine(kHiddenHashSentinel);
      return;
    default:
      break;
  }
  IGameState::hash_field_bulk(h, fid, v, perspective);
}

std::any WingspanState::read_field_slot(viz::FieldId fid, const std::vector<int>& idx) const {
  const auto& d = data;
  switch (fid) {
    case kCurrentPlayer:         return std::any(static_cast<int>(d.current_player));
    case kTerminal:              return std::any(d.terminal ? 1 : 0);
    case kWinner:                return std::any(static_cast<int>(d.winner));
    case kPly:                   return std::any(d.ply);
    case kPhase:                 return std::any(static_cast<int>(d.phase));
    case kDeckMode:              return std::any(static_cast<int>(d.deck_mode));
    case kGoalBoardType:         return std::any(static_cast<int>(d.goal_board_type));
    case kIncludeLangBonuses:    return std::any(static_cast<int>(d.include_lang_bonuses));
    case kPowerfulBirdsMode:     return std::any(static_cast<int>(d.powerful_birds_mode));
    case kIncludeSwiftStart:     return std::any(static_cast<int>(d.include_swift_start));
    case kRound:                 return std::any(static_cast<int>(d.round));
    case kFirstPlayer:           return std::any(static_cast<int>(d.first_player));
    case kTurnOwner:             return std::any(static_cast<int>(d.turn_owner));
    case kActsMask:              return std::any(static_cast<int>(d.acts_mask[at(idx[0])]));
    case kCubesLeft:             return std::any(static_cast<int>(d.cubes_left[at(idx[0])]));
    case kRoundGoals:            return std::any(static_cast<int>(d.round_goals[at(idx[0])]));
    case kRoundGoalPts:          return std::any(static_cast<int>(d.round_goal_pts[at(idx[0])][at(idx[1])]));
    case kFeederCount:           return std::any(static_cast<int>(d.feeder_count));
    case kFeederDice:            return std::any(static_cast<int>(d.feeder_dice[at(idx[0])]));
    case kTrayBirds:             return std::any(static_cast<int>(d.tray_birds[at(idx[0])]));
    case kDisplayPicksLeft:      return std::any(static_cast<int>(d.display_picks_left));
    case kDisplayBirds:          return std::any(static_cast<int>(d.display_birds[at(idx[0])]));
    case kBirdDeckSize:          return std::any(static_cast<int>(d.bird_deck_size));
    case kBirdDiscardSize:       return std::any(static_cast<int>(d.bird_discard_size));
    case kBonusDeckSize:         return std::any(static_cast<int>(d.bonus_deck_size));
    case kBonusDiscardSize:      return std::any(static_cast<int>(d.bonus_discard_size));
    case kBirdKnownDiscarded:    return std::any(static_cast<int>(d.bird_known_discarded[at(idx[0])]));
    case kBirdKnownTucked:       return std::any(static_cast<int>(d.bird_known_tucked[at(idx[0])]));
    case kBonusKnownDiscarded:   return std::any(static_cast<int>(d.bonus_known_discarded[at(idx[0])]));
    case kFood:                  return std::any(static_cast<int>(d.food[at(idx[0])][at(idx[1])]));
    case kHabCount:              return std::any(static_cast<int>(d.hab_count[at(idx[0])][at(idx[1])]));
    case kSlotBird:              return std::any(static_cast<int>(d.slot_bird[at(idx[0])][at(idx[1])][at(idx[2])]));
    case kSlotEggs:              return std::any(static_cast<int>(d.slot_eggs[at(idx[0])][at(idx[1])][at(idx[2])]));
    case kSlotCached:            return std::any(static_cast<int>(d.slot_cached[at(idx[0])][at(idx[1])][at(idx[2])]));
    case kSlotTucked:            return std::any(static_cast<int>(d.slot_tucked[at(idx[0])][at(idx[1])][at(idx[2])]));
    case kPinkUsed:              return std::any(static_cast<int>(d.pink_used[at(idx[0])][at(idx[1])][at(idx[2])]));
    case kHandCount:             return std::any(static_cast<int>(d.hand_count[at(idx[0])]));
    case kBonusCount:            return std::any(static_cast<int>(d.bonus_count[at(idx[0])]));
    case kHandKnownPublic:       return std::any(static_cast<int>(d.hand_known_public[at(idx[0])][at(idx[1])]));
    case kHandMaybePublic:       return std::any(static_cast<int>(d.hand_maybe_public[at(idx[0])][at(idx[1])]));
    case kPublicVp:              return std::any(d.public_vp[at(idx[0])]);
    case kFinalVp:               return std::any(d.final_vp[at(idx[0])]);
    case kResumePoint:           return std::any(static_cast<int>(d.resume_point));
    case kActiveHabitat:         return std::any(static_cast<int>(d.active_habitat));
    case kBrownCol:              return std::any(static_cast<int>(d.brown_col));
    case kActiveSlot:            return std::any(static_cast<int>(d.active_slot));
    case kActiveSpecBird:        return std::any(static_cast<int>(d.active_spec_bird));
    case kPendingBird:           return std::any(static_cast<int>(d.pending_bird));
    case kPendingHab:            return std::any(static_cast<int>(d.pending_hab));
    case kPendingForcedHab:      return std::any(static_cast<int>(d.pending_forced_hab));
    case kPendingIsAdditional:   return std::any(static_cast<int>(d.pending_is_additional));
    case kPendingTrade:          return std::any(static_cast<int>(d.pending_trade));
    case kPendingCount:          return std::any(static_cast<int>(d.pending_count));
    case kPendingCacheDest:      return std::any(static_cast<int>(d.pending_cache_dest));
    case kPendingFoodMask:       return std::any(static_cast<int>(d.pending_food_mask));
    case kPendingCanReroll:      return std::any(static_cast<int>(d.pending_can_reroll));
    case kPendingNestFilter:     return std::any(static_cast<int>(d.pending_nest_filter));
    case kPendingHabFilter:      return std::any(static_cast<int>(d.pending_hab_filter));
    case kPendingExcludeSlot:    return std::any(static_cast<int>(d.pending_exclude_slot));
    case kPendingLaidSlotMask:   return std::any(static_cast<int>(d.pending_laid_slot_mask));
    case kPendingSecondActor:    return std::any(static_cast<int>(d.pending_second_actor));
    case kPendingFoodRem:        return std::any(static_cast<int>(d.pending_food_rem[at(idx[0])]));
    case kPendingWildRem:        return std::any(static_cast<int>(d.pending_wild_rem));
    case kPendingIsOrCost:       return std::any(static_cast<int>(d.pending_is_or_cost));
    case kPendingSubHalf:        return std::any(static_cast<int>(d.pending_sub_half));
    case kTurnGainedFoodMask:    return std::any(static_cast<int>(d.turn_gained_food_mask));
    case kPendingEotDiscards:    return std::any(static_cast<int>(d.pending_eot_discards));
    case kPinkQLen:              return std::any(static_cast<int>(d.pink_q_len));
    case kPinkQPlayer:           return std::any(static_cast<int>(d.pink_q_player[at(idx[0])]));
    case kPinkQSlot:             return std::any(static_cast<int>(d.pink_q_slot[at(idx[0])]));
    case kPinkQKind:             return std::any(static_cast<int>(d.pink_q_kind[at(idx[0])]));
    case kSetupDealtBirds:       return std::any(static_cast<int>(d.setup_dealt_birds[at(idx[0])][at(idx[1])]));
    case kSetupDealtBonuses:     return std::any(static_cast<int>(d.setup_dealt_bonuses[at(idx[0])][at(idx[1])]));
    case kPendingCommits:        return std::any(static_cast<int>(d.pending_commits[at(idx[0])][at(idx[1])]));
    case kHandHasBird:           return std::any(static_cast<int>(d.hand_has_bird[at(idx[0])][at(idx[1])]));
    case kBonusHasCard:          return std::any(static_cast<int>(d.bonus_has_card[at(idx[0])][at(idx[1])]));
    case kPendingBonusChoices:   return std::any(static_cast<int>(d.pending_bonus_choices[at(idx[0])][at(idx[1])]));
    case kSeenDiscardedBonuses:  return std::any(static_cast<int>(d.seen_discarded_bonuses[at(idx[0])][at(idx[1])]));
    case kBirdDeck:              return std::any(static_cast<int>(d.bird_deck[at(idx[0])]));
    case kBirdDiscard:           return std::any(static_cast<int>(d.bird_discard[at(idx[0])]));
    case kBonusDeck:             return std::any(static_cast<int>(d.bonus_deck[at(idx[0])]));
    case kBonusDiscard:          return std::any(static_cast<int>(d.bonus_discard[at(idx[0])]));
    default:                     return {};
  }
}

void WingspanState::mask_field_slot(viz::FieldId fid, const std::vector<int>& idx) {
  switch (fid) {
    case kSetupDealtBirds:     data.setup_dealt_birds[at(idx[0])][at(idx[1])] = kPlaceholderInt16; return;
    case kSetupDealtBonuses:   data.setup_dealt_bonuses[at(idx[0])][at(idx[1])] = kPlaceholderInt8; return;
    // Masked pending_commits MUST be 0 ("stale 0 = uncommitted" per simultaneous.md) so search plays opponent commits!
    case kPendingCommits:      data.pending_commits[at(idx[0])][at(idx[1])] = 0; return;
    case kHandHasBird:         data.hand_has_bird[at(idx[0])][at(idx[1])] = kPlaceholderInt8; return;
    case kBonusHasCard:          data.bonus_has_card[at(idx[0])][at(idx[1])] = kPlaceholderInt8; return;
    case kPendingBonusChoices:   data.pending_bonus_choices[at(idx[0])][at(idx[1])] = kPlaceholderInt8; return;
    case kSeenDiscardedBonuses:  data.seen_discarded_bonuses[at(idx[0])][at(idx[1])] = kPlaceholderInt8; return;
    case kBirdDeck:            data.bird_deck[at(idx[0])] = kPlaceholderInt16; return;
    case kBirdDiscard:         data.bird_discard[at(idx[0])] = kPlaceholderInt16; return;
    case kBonusDeck:           data.bonus_deck[at(idx[0])] = kPlaceholderInt8; return;
    case kBonusDiscard:        data.bonus_discard[at(idx[0])] = kPlaceholderInt8; return;
    default:                   return;
  }
}

void WingspanState::write_field_slot(viz::FieldId fid, const std::vector<int>& idx, const std::any& value) {
  auto& d = data;
  auto as_int = [&]() -> int {
    if (value.type() == typeid(int)) return std::any_cast<int>(value);
    if (value.type() == typeid(bool)) return std::any_cast<bool>(value) ? 1 : 0;
    return 0;
  };
  auto as_i8 = [&]() { return static_cast<std::int8_t>(as_int()); };
  auto as_u8 = [&]() { return static_cast<std::uint8_t>(as_int()); };
  auto as_u16 = [&]() { return static_cast<std::uint16_t>(as_int()); };
  auto as_i16 = [&]() { return static_cast<std::int16_t>(as_int()); };
  switch (fid) {
    case kCurrentPlayer:         d.current_player = as_i8(); return;
    case kTerminal:              d.terminal = as_int() != 0; return;
    case kWinner:                d.winner = as_i8(); return;
    case kPly:                   d.ply = as_int(); return;
    case kPhase:                 d.phase = as_i8(); return;
    case kDeckMode:              d.deck_mode = as_u8(); return;
    case kGoalBoardType:         d.goal_board_type = as_i8(); return;
    case kIncludeLangBonuses:    d.include_lang_bonuses = as_i8(); return;
    case kPowerfulBirdsMode:
      d.powerful_birds_mode = as_i8();
      d.deck_mode = static_cast<std::uint8_t>(
          LegacyDeckModeForOptions(d.powerful_birds_mode, d.include_swift_start));
      return;
    case kIncludeSwiftStart:
      d.include_swift_start = as_i8();
      d.deck_mode = static_cast<std::uint8_t>(
          LegacyDeckModeForOptions(d.powerful_birds_mode, d.include_swift_start));
      return;
    case kRound:                 d.round = as_i8(); return;
    case kFirstPlayer:           d.first_player = as_i8(); return;
    case kTurnOwner:             d.turn_owner = as_i8(); return;
    case kActsMask:              d.acts_mask[at(idx[0])] = as_i8(); return;
    case kCubesLeft:             d.cubes_left[at(idx[0])] = as_i8(); return;
    case kRoundGoals:            d.round_goals[at(idx[0])] = as_i8(); return;
    case kRoundGoalPts:          d.round_goal_pts[at(idx[0])][at(idx[1])] = as_i8(); return;
    case kFeederCount:           d.feeder_count = as_i8(); return;
    case kFeederDice:            d.feeder_dice[at(idx[0])] = as_i8(); return;
    case kTrayBirds:             d.tray_birds[at(idx[0])] = as_i16(); return;
    case kDisplayPicksLeft:      d.display_picks_left = as_i8(); return;
    case kDisplayBirds:          d.display_birds[at(idx[0])] = as_i16(); return;
    case kBirdDeckSize:          d.bird_deck_size = as_i16(); return;
    case kBirdDiscardSize:       d.bird_discard_size = as_i16(); return;
    case kBonusDeckSize:         d.bonus_deck_size = as_i8(); return;
    case kBonusDiscardSize:      d.bonus_discard_size = as_i8(); return;
    case kBirdKnownDiscarded:    d.bird_known_discarded[at(idx[0])] = as_i8(); return;
    case kBirdKnownTucked:       d.bird_known_tucked[at(idx[0])] = as_i8(); return;
    case kBonusKnownDiscarded:   d.bonus_known_discarded[at(idx[0])] = as_i8(); return;
    case kFood:                  d.food[at(idx[0])][at(idx[1])] = as_i8(); return;
    case kHabCount:              d.hab_count[at(idx[0])][at(idx[1])] = as_i8(); return;
    case kSlotBird:              d.slot_bird[at(idx[0])][at(idx[1])][at(idx[2])] = as_i16(); return;
    case kSlotEggs:              d.slot_eggs[at(idx[0])][at(idx[1])][at(idx[2])] = as_i8(); return;
    case kSlotCached:            d.slot_cached[at(idx[0])][at(idx[1])][at(idx[2])] = as_i8(); return;
    case kSlotTucked:            d.slot_tucked[at(idx[0])][at(idx[1])][at(idx[2])] = as_i8(); return;
    case kPinkUsed:              d.pink_used[at(idx[0])][at(idx[1])][at(idx[2])] = as_i8(); return;
    case kHandCount:             d.hand_count[at(idx[0])] = as_i8(); return;
    case kBonusCount:            d.bonus_count[at(idx[0])] = as_i8(); return;
    case kHandKnownPublic:       d.hand_known_public[at(idx[0])][at(idx[1])] = as_i8(); return;
    case kHandMaybePublic:       d.hand_maybe_public[at(idx[0])][at(idx[1])] = as_i8(); return;
    case kPublicVp:              d.public_vp[at(idx[0])] = as_int(); return;
    case kFinalVp:               d.final_vp[at(idx[0])] = as_int(); return;
    case kResumePoint:           d.resume_point = as_i8(); return;
    case kActiveHabitat:         d.active_habitat = as_i8(); return;
    case kBrownCol:              d.brown_col = as_i8(); return;
    case kActiveSlot:            d.active_slot = as_i8(); return;
    case kActiveSpecBird:        d.active_spec_bird = as_i16(); return;
    case kPendingBird:           d.pending_bird = as_i16(); return;
    case kPendingHab:            d.pending_hab = as_i8(); return;
    case kPendingForcedHab:      d.pending_forced_hab = as_i8(); return;
    case kPendingIsAdditional:   d.pending_is_additional = as_i8(); return;
    case kPendingTrade:          d.pending_trade = as_i8(); return;
    case kPendingCount:          d.pending_count = as_i8(); return;
    case kPendingCacheDest:      d.pending_cache_dest = as_i8(); return;
    case kPendingFoodMask:       d.pending_food_mask = as_u8(); return;
    case kPendingCanReroll:      d.pending_can_reroll = as_i8(); return;
    case kPendingNestFilter:     d.pending_nest_filter = as_i8(); return;
    case kPendingHabFilter:      d.pending_hab_filter = as_i8(); return;
    case kPendingExcludeSlot:    d.pending_exclude_slot = as_i8(); return;
    case kPendingLaidSlotMask:   d.pending_laid_slot_mask = as_u16(); return;
    case kPendingSecondActor:    d.pending_second_actor = as_i8(); return;
    case kPendingFoodRem:        d.pending_food_rem[at(idx[0])] = as_i8(); return;
    case kPendingWildRem:        d.pending_wild_rem = as_i8(); return;
    case kPendingIsOrCost:       d.pending_is_or_cost = as_i8(); return;
    case kPendingSubHalf:        d.pending_sub_half = as_i8(); return;
    case kTurnGainedFoodMask:    d.turn_gained_food_mask = as_u8(); return;
    case kPendingEotDiscards:    d.pending_eot_discards = as_i8(); return;
    case kPinkQLen:              d.pink_q_len = as_i8(); return;
    case kPinkQPlayer:           d.pink_q_player[at(idx[0])] = as_i8(); return;
    case kPinkQSlot:             d.pink_q_slot[at(idx[0])] = as_i8(); return;
    case kPinkQKind:             d.pink_q_kind[at(idx[0])] = as_i8(); return;
    case kSetupDealtBirds:       d.setup_dealt_birds[at(idx[0])][at(idx[1])] = as_i16(); return;
    case kSetupDealtBonuses:     d.setup_dealt_bonuses[at(idx[0])][at(idx[1])] = as_i8(); return;
    case kPendingCommits:        d.pending_commits[at(idx[0])][at(idx[1])] = as_i8(); return;
    case kHandHasBird:           d.hand_has_bird[at(idx[0])][at(idx[1])] = as_i8(); return;
    case kBonusHasCard:          d.bonus_has_card[at(idx[0])][at(idx[1])] = as_i8(); return;
    case kPendingBonusChoices:   d.pending_bonus_choices[at(idx[0])][at(idx[1])] = as_i8(); return;
    case kSeenDiscardedBonuses:  d.seen_discarded_bonuses[at(idx[0])][at(idx[1])] = as_i8(); return;
    case kBirdDeck:              d.bird_deck[at(idx[0])] = as_i16(); return;
    case kBirdDiscard:           d.bird_discard[at(idx[0])] = as_i16(); return;
    case kBonusDeck:             d.bonus_deck[at(idx[0])] = as_i8(); return;
    case kBonusDiscard:          d.bonus_discard[at(idx[0])] = as_i8(); return;
    default:                     return;
  }
}

void WingspanState::canonicalize_feeder() {
  std::array<std::int8_t, kNumFeederDice> active{};
  int cnt = 0;
  for (std::int8_t f : data.feeder_dice) {
    if (f >= 0 && f < kNumDieFaces) active[at(cnt++)] = f;
  }
  std::sort(active.begin(), active.begin() + cnt);
  data.feeder_count = static_cast<std::int8_t>(cnt);
  for (int i = 0; i < cnt; ++i) data.feeder_dice[at(i)] = active[at(i)];
  for (int i = cnt; i < kNumFeederDice; ++i) data.feeder_dice[at(i)] = -1;
}

void WingspanState::roll_all_feeder_dice(std::mt19937_64& rng) {
  for (int i = 0; i < kNumFeederDice; ++i) {
    data.feeder_dice[at(i)] = static_cast<std::int8_t>(rng() % static_cast<std::uint64_t>(kNumDieFaces));
  }
  canonicalize_feeder();
}

bool WingspanState::can_reroll_feeder() const {
  if (data.feeder_count <= 0) return true;
  return data.feeder_dice[0] == data.feeder_dice[at(data.feeder_count - 1)];
}

bool WingspanState::has_feeder_die(DieFace face) const {
  for (int i = 0; i < data.feeder_count; ++i) {
    if (data.feeder_dice[at(i)] == static_cast<std::int8_t>(face)) return true;
  }
  return false;
}

bool WingspanState::remove_feeder_die(DieFace face) {
  for (int i = 0; i < data.feeder_count; ++i) {
    if (data.feeder_dice[at(i)] == static_cast<std::int8_t>(face)) {
      data.feeder_dice[at(i)] = -1;
      canonicalize_feeder();
      return true;
    }
  }
  return false;
}

int WingspanState::draw_bird_card(std::mt19937_64& rng) {
  if (data.bird_deck_size <= 0) {
    if (data.bird_discard_size <= 0) return -1;
    std::vector<std::int16_t> pool(
        data.bird_discard.begin(), data.bird_discard.begin() + data.bird_discard_size);
    fy_shuffle(pool, rng);
    data.bird_deck_size = data.bird_discard_size;
    for (int i = 0; i < data.bird_deck_size; ++i) {
      data.bird_deck[at(i)] = pool[at(i)];
      data.bird_discard[at(i)] = -1;
    }
    data.bird_discard_size = 0;
    data.bird_known_discarded.fill(0);
  }
  const int card = data.bird_deck[at(--data.bird_deck_size)];
  data.bird_deck[at(data.bird_deck_size)] = -1;
  return card;
}

void WingspanState::discard_bird_card(int bird_id, bool publicly_seen) {
  if (bird_id < 0 || bird_id >= kNumBirds) return;
  if (data.bird_discard_size < kNumBirds) {
    data.bird_discard[at(data.bird_discard_size++)] = static_cast<std::int16_t>(bird_id);
  }
  if (publicly_seen) {
    data.bird_known_discarded[at(bird_id)] = 1;
  }
}

int WingspanState::draw_bonus_card(std::mt19937_64& rng) {
  if (data.bonus_deck_size <= 0) {
    if (data.bonus_discard_size <= 0) return -1;
    std::vector<std::int8_t> pool(
        data.bonus_discard.begin(), data.bonus_discard.begin() + data.bonus_discard_size);
    fy_shuffle(pool, rng);
    data.bonus_deck_size = data.bonus_discard_size;
    for (int i = 0; i < data.bonus_deck_size; ++i) {
      data.bonus_deck[at(i)] = pool[at(i)];
      data.bonus_discard[at(i)] = -1;
    }
    data.bonus_discard_size = 0;
    data.bonus_known_discarded.fill(0);
    for (int p = 0; p < kNumPlayers; ++p) data.seen_discarded_bonuses[at(p)].fill(0);
  }
  const int card = data.bonus_deck[at(--data.bonus_deck_size)];
  data.bonus_deck[at(data.bonus_deck_size)] = -1;
  return card;
}

void WingspanState::discard_bonus_card(int bonus_id, int /*seen_by_player*/) {
  if (bonus_id < 0 || bonus_id >= kNumBonuses) return;
  if (data.bonus_discard_size < kNumBonuses) {
    data.bonus_discard[at(data.bonus_discard_size++)] = static_cast<std::int8_t>(bonus_id);
  }
  data.bonus_known_discarded[at(bonus_id)] = 1;
  for (int p = 0; p < kNumPlayers; ++p) {
    data.seen_discarded_bonuses[at(p)][at(bonus_id)] = 1;
  }
}

void WingspanState::refill_tray(std::mt19937_64& rng) {
  for (int i = 0; i < kTraySize; ++i) {
    if (data.tray_birds[at(i)] < 0) {
      data.tray_birds[at(i)] = static_cast<std::int16_t>(draw_bird_card(rng));
    }
  }
}

void WingspanState::discard_and_refill_tray(std::mt19937_64& rng) {
  for (int i = 0; i < kTraySize; ++i) {
    if (data.tray_birds[at(i)] >= 0) {
      discard_bird_card(data.tray_birds[at(i)], /*publicly_seen=*/true);
      data.tray_birds[at(i)] = -1;
    }
  }
  refill_tray(rng);
}

int WingspanState::total_food_supply(int player) const {
  int sum = 0;
  for (int f = 0; f < kNumFoods; ++f) sum += data.food[at(player)][at(f)];
  return sum;
}

int WingspanState::total_eggs_on_board(int player) const {
  int sum = 0;
  for (int h = 0; h < kNumHabitats; ++h) {
    for (int c = 0; c < data.hab_count[at(player)][at(h)]; ++c) {
      sum += data.slot_eggs[at(player)][at(h)][at(c)];
    }
  }
  return sum;
}

int WingspanState::total_birds_on_board(int player) const {
  int sum = 0;
  for (int h = 0; h < kNumHabitats; ++h) sum += data.hab_count[at(player)][at(h)];
  return sum;
}

int WingspanState::eval_goal_progress(int player, int goal_id) const {
  if (goal_id < 0 || goal_id >= kNumGoals) return 0;
  const auto& g = kGoalSpecs[at(goal_id)];
  switch (g.kind) {
    case kGoalEggsInNest: {
      int eggs = 0;
      for (int h = 0; h < kNumHabitats; ++h) {
        for (int c = 0; c < data.hab_count[at(player)][at(h)]; ++c) {
          const int b = data.slot_bird[at(player)][at(h)][at(c)];
          if (b >= 0 && NestMatches(kBirdSpecs[at(b)].nest, g.target_nest)) {
            eggs += data.slot_eggs[at(player)][at(h)][at(c)];
          }
        }
      }
      return eggs;
    }
    case kGoalBirdsInHabitat:
      return data.hab_count[at(player)][at(static_cast<int>(g.target_habitat))];
    case kGoalTotalBirds:
      return total_birds_on_board(player);
    case kGoalNestBirdsWithEggs: {
      int birds = 0;
      for (int h = 0; h < kNumHabitats; ++h) {
        for (int c = 0; c < data.hab_count[at(player)][at(h)]; ++c) {
          const int b = data.slot_bird[at(player)][at(h)][at(c)];
          if (b >= 0 && data.slot_eggs[at(player)][at(h)][at(c)] > 0 &&
              NestMatches(kBirdSpecs[at(b)].nest, g.target_nest)) {
            ++birds;
          }
        }
      }
      return birds;
    }
    case kGoalEggsInHabitat: {
      const int h = static_cast<int>(g.target_habitat);
      int eggs = 0;
      for (int c = 0; c < data.hab_count[at(player)][at(h)]; ++c) {
        eggs += data.slot_eggs[at(player)][at(h)][at(c)];
      }
      return eggs;
    }
    case kGoalSetsOfEggs3Habitats: {
      std::array<int, kNumHabitats> eh{};
      for (int h = 0; h < kNumHabitats; ++h) {
        for (int c = 0; c < data.hab_count[at(player)][at(h)]; ++c) {
          eh[at(h)] += data.slot_eggs[at(player)][at(h)][at(c)];
        }
      }
      return std::min({eh[0], eh[1], eh[2]});
    }
  }
  return 0;
}

int WingspanState::eval_single_bonus(int player, int bonus_id) const {
  if (bonus_id < 0 || bonus_id >= kNumBonuses) return 0;
  const auto& bs = kBonusSpecs[at(bonus_id)];
  int qualifying = 0;
  switch (bs.kind) {
    case kBonusBirdMask:
      for (int h = 0; h < kNumHabitats; ++h) {
        for (int c = 0; c < data.hab_count[at(player)][at(h)]; ++c) {
          if (bs.MatchesBird(data.slot_bird[at(player)][at(h)][at(c)])) ++qualifying;
        }
      }
      break;
    case kBonusBirdsWith4PlusEggs:
      for (int h = 0; h < kNumHabitats; ++h) {
        for (int c = 0; c < data.hab_count[at(player)][at(h)]; ++c) {
          if (data.slot_eggs[at(player)][at(h)][at(c)] >= 4) ++qualifying;
        }
      }
      break;
    case kBonusMinHabitatBirds:
      qualifying = std::min({static_cast<int>(data.hab_count[at(player)][0]),
                             static_cast<int>(data.hab_count[at(player)][1]),
                             static_cast<int>(data.hab_count[at(player)][2])});
      break;
    case kBonusBirdsWith1PlusEggs:
      for (int h = 0; h < kNumHabitats; ++h) {
        for (int c = 0; c < data.hab_count[at(player)][at(h)]; ++c) {
          if (data.slot_eggs[at(player)][at(h)][at(c)] >= 1) ++qualifying;
        }
      }
      break;
    case kBonusHandSizeAtEnd:
      qualifying = data.hand_count[at(player)];
      break;
  }
  return bs.ScoreCount(qualifying);
}

ScoreBreakdown WingspanState::compute_score(int player) const {
  ScoreBreakdown s;
  for (int h = 0; h < kNumHabitats; ++h) {
    for (int c = 0; c < data.hab_count[at(player)][at(h)]; ++c) {
      const int b = data.slot_bird[at(player)][at(h)][at(c)];
      if (b >= 0) s.birds_vp += kBirdSpecs[at(b)].vp;
      s.eggs_vp += data.slot_eggs[at(player)][at(h)][at(c)];
      s.cached_vp += data.slot_cached[at(player)][at(h)][at(c)];
      s.tucked_vp += data.slot_tucked[at(player)][at(h)][at(c)];
    }
  }
  for (int r = 0; r < kNumRounds; ++r) {
    s.goals_vp += data.round_goal_pts[at(player)][at(r)];
  }
  for (int b = 0; b < kNumBonuses; ++b) {
    if (data.bonus_has_card[at(player)][at(b)] == 1) {
      s.bonus_vp += eval_single_bonus(player, b);
    }
  }
  s.total_vp = s.birds_vp + s.bonus_vp + s.goals_vp + s.eggs_vp + s.cached_vp + s.tucked_vp;
  s.unused_food = total_food_supply(player);
  return s;
}

void WingspanState::update_public_vp() {
  for (int p = 0; p < kNumPlayers; ++p) {
    const ScoreBreakdown s = compute_score(p);
    data.public_vp[at(p)] = s.birds_vp + s.goals_vp + s.eggs_vp + s.cached_vp + s.tucked_vp;
  }
}

void WingspanState::finalize_game_scores() {
  const ScoreBreakdown s0 = compute_score(0);
  const ScoreBreakdown s1 = compute_score(1);
  data.public_vp[0] = s0.total_vp - s0.bonus_vp;
  data.public_vp[1] = s1.total_vp - s1.bonus_vp;
  data.final_vp[0] = s0.total_vp;
  data.final_vp[1] = s1.total_vp;
  data.terminal = true;
  data.acts_mask = {0, 0};
  if (s0.total_vp != s1.total_vp) {
    data.winner = s0.total_vp > s1.total_vp ? 0 : 1;
  } else if (s0.unused_food != s1.unused_food) {
    data.winner = s0.unused_food > s1.unused_food ? 0 : 1;
  } else {
    data.winner = -1;
  }
}

std::array<float, kNumPlayers> WingspanState::final_scores() const {
  if (data.terminal) {
    return {static_cast<float>(data.final_vp[0]), static_cast<float>(data.final_vp[1])};
  }
  return {static_cast<float>(compute_score(0).total_vp),
          static_cast<float>(compute_score(1).total_vp)};
}

float WingspanValueModel::terminal_value_for_player(const IGameState& state, int player) const {
  if (!state.is_terminal()) return 0.0f;
  const int w = state.winner();
  if (w < 0) return 0.0f;
  return w == player ? 1.0f : -1.0f;
}

std::array<float, kNumPlayers> WingspanValueModel::final_scores(const IGameState& state) const {
  return checked_cast<WingspanState>(state).final_scores();
}

}  // namespace board_ai::wingspan
