#include "forestshuffle_state.h"

#include <algorithm>
#include <numeric>
#include <random>
#include <stdexcept>

#include "../../engine/core/masked_state.h"
#include "../../engine/core/rng_salt.h"
#include "../../engine/core/schema_hash.h"
#include "../../engine/core/viz_runtime.h"

namespace board_ai::forestshuffle {

namespace {

enum : viz::FieldId {
  kCurrentPlayer = 0,
  kTerminal,
  kWinner,
  kPly,
  kTurnNumber,
  kPhase,
  kDeckSize,
  kWinterRevealed,
  kClearingCount,
  kPendingPlayMode,
  kPendingCardId,
  kPendingCardKind,
  kPendingSide,
  kPendingTreeIdx,
  kPendingPayLeft,
  kPendingPayMinKind,
  kPendingBonusOk,
  kPendingPaidCount,
  kPendingFreeArg,
  kPendingRaccoonPlaced,
  kPendingMoleDraws,
  kPendingTakeLeft,
  kPendingTakeDest,
  kPendingTakeFilter,
  kPendingQLen,
  kPendingQType,
  kPendingQArg,
  kClearing,
  kDiscardPublic,
  kCavePublic,
  kHandKnownPublic,
  kHandMaybeFacedown,
  kHandCount,
  kCaveCount,
  kSaplingCount,
  kSecretCaveCount,
  kTreeCount,
  kTreeSpecies,
  kTreeFaceupCard,
  kSlotTopCount,
  kSlotTopCards,
  kSlotBotCount,
  kSlotBotCards,
  kSlotLeftCount,
  kSlotLeftCards,
  kSlotRightCount,
  kSlotRightCards,
  kScores,
  kScoreTree,
  kScoreTopBot,
  kScoreLeftRight,
  kScoreCave,
  kHandCards,
  kTreeSaplingCard,
  kCaveSecret,
  kRaccoonMinKind,
  kVoleAllowed,
  kDeck,
  kInitialRemoved,
  kHasAlpine,
  kHasWoodland,
  kFieldCount,
};

inline std::size_t at(int i) { return static_cast<std::size_t>(i); }

constexpr std::uint8_t resolve_fixed_expansion_mask(ForestShuffleMixMode mode) noexcept {
  switch (mode) {
    case ForestShuffleMixMode::kFixedBase:
      return kExpNone;
    case ForestShuffleMixMode::kFixedAlpine:
      return kExpAlpine;
    case ForestShuffleMixMode::kFixedWoodland:
      return kExpWoodland;
    case ForestShuffleMixMode::kFixedBoth:
    case ForestShuffleMixMode::kMixAll:
      return kExpBoth;
  }
  return kExpBoth;
}

std::uint8_t resolve_expansion_mask_for_seed(ForestShuffleMixMode mode, std::uint64_t seed) noexcept {
  if (mode == ForestShuffleMixMode::kMixAll) {
    return static_cast<std::uint8_t>(
        board_ai::rng::derive_subseed(seed, "forestshuffle.expansion_mask") & 0x3ULL);
  }
  return resolve_fixed_expansion_mask(mode);
}

void init_empty_data(ForestShuffleData& d, bool has_alpine = true, bool has_woodland = true) {
  d = ForestShuffleData{};
  d.has_alpine = has_alpine ? 1 : 0;
  d.has_woodland = has_woodland ? 1 : 0;
  d.pending_q_type.fill(kPendNone);
  d.pending_q_arg.fill(-1);
  d.clearing.fill(0);
  d.discard_public.fill(0);
  d.initial_removed.fill(0);
  d.deck.fill(-1);
  for (int p = 0; p < kNumPlayers; ++p) {
    d.cave_public[at(p)].fill(0);
    d.hand_known_public[at(p)].fill(0);
    d.hand_maybe_facedown[at(p)].fill(0);
    d.hand_cards[at(p)].fill(0);
    d.cave_secret[at(p)].fill(0);
    d.vole_allowed[at(p)].fill(0);
    d.raccoon_min_kind[at(p)] = 0;
    d.tree_species[at(p)].fill(-1);
    d.tree_faceup_card[at(p)].fill(-1);
    d.tree_sapling_card[at(p)].fill(-1);
    d.slot_top_count[at(p)].fill(0);
    d.slot_bot_count[at(p)].fill(0);
    d.slot_left_count[at(p)].fill(0);
    d.slot_right_count[at(p)].fill(0);
    for (int t = 0; t < kMaxTreesPerPlayer; ++t) {
      d.slot_top_cards[at(p)][at(t)].fill(-1);
      d.slot_bot_cards[at(p)][at(t)].fill(-1);
      d.slot_left_cards[at(p)][at(t)].fill(-1);
      d.slot_right_cards[at(p)][at(t)].fill(-1);
    }
  }
}

}  // namespace

const viz::VisibilitySchema& ForestShuffleState::schema() {
  static const viz::VisibilitySchema s = []() {
    viz::VisibilitySchema sc;
    sc.n_players = kNumPlayers;
    viz::declare_field(sc, "current_player", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "terminal", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "winner", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "ply", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "turn_number", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "phase", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "deck_size", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "winter_revealed", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "clearing_count", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "pending_play_mode", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "pending_card_id", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "pending_card_kind", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "pending_side", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "pending_tree_idx", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "pending_pay_left", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "pending_pay_min_kind", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "pending_bonus_ok", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "pending_paid_count", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "pending_free_arg", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "pending_raccoon_placed", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "pending_mole_draws", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "pending_take_left", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "pending_take_dest", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "pending_take_filter", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "pending_q_len", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "pending_q_type", viz::all_public({kMaxPendingActions}, kNumPlayers));
    viz::declare_field(sc, "pending_q_arg", viz::all_public({kMaxPendingActions}, kNumPlayers));
    viz::declare_field(sc, "clearing", viz::all_public({kNumCards}, kNumPlayers));
    viz::declare_field(sc, "discard_public", viz::all_public({kNumCards}, kNumPlayers));
    viz::declare_field(sc, "cave_public", viz::all_public({kNumPlayers, kNumCards}, kNumPlayers));
    viz::declare_field(sc, "hand_known_public", viz::all_public({kNumPlayers, kNumCards}, kNumPlayers));
    viz::declare_field(sc, "hand_maybe_facedown", viz::all_public({kNumPlayers, kNumCards}, kNumPlayers));
    viz::declare_field(sc, "hand_count", viz::all_public({kNumPlayers}, kNumPlayers));
    viz::declare_field(sc, "cave_count", viz::all_public({kNumPlayers}, kNumPlayers));
    viz::declare_field(sc, "sapling_count", viz::all_public({kNumPlayers}, kNumPlayers));
    viz::declare_field(sc, "secret_cave_count", viz::all_public({kNumPlayers}, kNumPlayers));
    viz::declare_field(sc, "tree_count", viz::all_public({kNumPlayers}, kNumPlayers));
    viz::declare_field(sc, "tree_species", viz::all_public({kNumPlayers, kMaxTreesPerPlayer}, kNumPlayers));
    viz::declare_field(sc, "tree_faceup_card", viz::all_public({kNumPlayers, kMaxTreesPerPlayer}, kNumPlayers));
    viz::declare_field(sc, "slot_top_count", viz::all_public({kNumPlayers, kMaxTreesPerPlayer}, kNumPlayers));
    viz::declare_field(sc, "slot_top_cards", viz::all_public({kNumPlayers, kMaxTreesPerPlayer, kMaxTopStack}, kNumPlayers));
    viz::declare_field(sc, "slot_bot_count", viz::all_public({kNumPlayers, kMaxTreesPerPlayer}, kNumPlayers));
    viz::declare_field(sc, "slot_bot_cards", viz::all_public({kNumPlayers, kMaxTreesPerPlayer, kMaxToadsPerSlot}, kNumPlayers));
    viz::declare_field(sc, "slot_left_count", viz::all_public({kNumPlayers, kMaxTreesPerPlayer}, kNumPlayers));
    viz::declare_field(sc, "slot_left_cards", viz::all_public({kNumPlayers, kMaxTreesPerPlayer, kMaxHaresPerSlot}, kNumPlayers));
    viz::declare_field(sc, "slot_right_count", viz::all_public({kNumPlayers, kMaxTreesPerPlayer}, kNumPlayers));
    viz::declare_field(sc, "slot_right_cards", viz::all_public({kNumPlayers, kMaxTreesPerPlayer, kMaxHaresPerSlot}, kNumPlayers));
    viz::declare_field(sc, "scores", viz::all_public({kNumPlayers}, kNumPlayers));
    viz::declare_field(sc, "score_tree", viz::all_public({kNumPlayers}, kNumPlayers));
    viz::declare_field(sc, "score_top_bot", viz::all_public({kNumPlayers}, kNumPlayers));
    viz::declare_field(sc, "score_left_right", viz::all_public({kNumPlayers}, kNumPlayers));
    viz::declare_field(sc, "score_cave", viz::all_public({kNumPlayers}, kNumPlayers));
    viz::declare_field(sc, "hand_cards", viz::owner_only_first_axis({kNumPlayers, kNumCards}, kNumPlayers));
    viz::declare_field(sc, "tree_sapling_card", viz::owner_only_first_axis({kNumPlayers, kMaxTreesPerPlayer}, kNumPlayers));
    viz::declare_field(sc, "cave_secret", viz::owner_only_first_axis({kNumPlayers, kNumCards}, kNumPlayers));
    viz::declare_field(sc, "raccoon_min_kind", viz::owner_only_first_axis({kNumPlayers}, kNumPlayers));
    viz::declare_field(sc, "vole_allowed", viz::owner_only_first_axis({kNumPlayers, kNumCards}, kNumPlayers));
    viz::declare_field(sc, "deck", viz::all_hidden({kDeckInitSize}, kNumPlayers));
    viz::declare_field(sc, "initial_removed", viz::all_hidden({kNumCards}, kNumPlayers));
    viz::declare_field(sc, "has_alpine", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "has_woodland", viz::all_public({}, kNumPlayers));
    if (sc.fields.size() != static_cast<std::size_t>(kFieldCount)) {
      throw std::logic_error("ForestShuffleState::schema field count mismatch");
    }
    return sc;
  }();
  return s;
}

ForestShuffleState::ForestShuffleState(ForestShuffleMixMode mode)
    : mix_mode_(mode) {
  reset_with_seed(0xF05E5701ULL);
}

void ForestShuffleState::reset_with_seed(std::uint64_t seed) {
  IGameState::reset_step_count_base();
  const std::uint8_t exp_mask = resolve_expansion_mask_for_seed(mix_mode_, seed);
  const bool has_alpine = (exp_mask & kExpAlpine) != 0;
  const bool has_woodland = (exp_mask & kExpWoodland) != 0;

  std::mt19937_64 rng;
  rng.seed(seed);
  auto fy_shuffle = [&rng](auto& vec) {
    for (int i = static_cast<int>(vec.size()) - 1; i > 0; --i) {
      const int j = static_cast<int>(rng() % static_cast<std::uint64_t>(i + 1));
      std::swap(vec[at(i)], vec[at(j)]);
    }
  };

  // Collect active non-winter cards in ascending cid order and shuffle.
  const int playable_pool = playable_pool_for_mode(has_alpine, has_woodland);
  std::vector<int> playable;
  playable.reserve(at(playable_pool));
  for (int c = 0; c < kNumCards; ++c) {
    if (!is_winter_card(c) && is_card_active_in_mode(c, has_alpine, has_woodland)) {
      playable.push_back(c);
    }
  }
  fy_shuffle(playable);

  // Remove face-down at setup (BGA 2P: 30 / 55 / 55 / 90).
  const int removed_count = removed_at_setup_for_mode(has_alpine, has_woodland);
  std::vector<int> removed(at(removed_count));
  for (int i = 0; i < removed_count; ++i) removed[at(i)] = playable[at(i)];

  // Build 3-winter deck: bottom intdiv(remaining, 3) + 2 winter cards shuffled,
  // 3rd winter card stacked on top at winter1_idx, remaining non-winter cards above.
  const int bottom_nw = bottom_non_winter_for_mode(has_alpine, has_woodland);
  const int winter1_idx = winter1_deck_idx_for_mode(has_alpine, has_woodland);
  const int deck_init = deck_init_size_for_mode(has_alpine, has_woodland);
  std::vector<int> bottom;
  bottom.reserve(at(bottom_nw + 2));
  for (int i = 0; i < bottom_nw; ++i) bottom.push_back(playable[at(removed_count + i)]);
  bottom.push_back(kWinterCardFirst);      // 66
  bottom.push_back(kWinterCardFirst + 1);  // 67
  fy_shuffle(bottom);

  std::vector<int> deck_cards(at(deck_init));
  for (int i = 0; i < bottom_nw + 2; ++i) deck_cards[at(i)] = bottom[at(i)];
  deck_cards[at(winter1_idx)] = kWinterCardLast;  // 68 at winter1_idx (44 or 48)
  const int top_nw = (playable_pool - removed_count) - bottom_nw;
  for (int i = 0; i < top_nw; ++i) {
    deck_cards[at(winter1_idx + 1 + i)] = playable[at(removed_count + bottom_nw + i)];
  }

  reset_from_setup(removed, deck_cards, has_alpine, has_woodland);
}

void ForestShuffleState::reset_from_setup(const std::vector<int>& removed,
                                          const std::vector<int>& deck_cards,
                                          bool has_alpine,
                                          bool has_woodland) {
  if (static_cast<int>(deck_cards.size()) < kNumPlayers * kStartHandSize ||
      static_cast<int>(deck_cards.size()) > kDeckInitSize) {
    throw std::invalid_argument("forestshuffle: invalid deck_cards size in reset_from_setup");
  }
  IGameState::reset_step_count_base();
  init_empty_data(data, has_alpine, has_woodland);
  undo_stack_.clear();

  for (int c : removed) {
    if (c < 0 || c >= kNumCards) {
      throw std::invalid_argument("forestshuffle: invalid removed card id in reset_from_setup");
    }
    data.initial_removed[at(c)] = 1;
  }

  int top = static_cast<int>(deck_cards.size());
  for (int p = 0; p < kNumPlayers; ++p) {
    for (int k = 0; k < kStartHandSize; ++k) {
      const int c = deck_cards[at(--top)];
      if (c < 0 || c >= kNumCards) {
        throw std::invalid_argument("forestshuffle: invalid hand card id in reset_from_setup");
      }
      data.hand_cards[at(p)][at(c)] = 1;
    }
    data.hand_count[at(p)] = kStartHandSize;
  }
  data.deck_size = static_cast<std::int16_t>(top);
  for (int i = 0; i < top; ++i) data.deck[at(i)] = static_cast<std::int16_t>(deck_cards[at(i)]);
  data.current_player = 0;
  data.phase = kPhaseMain;
  data.turn_number = 1;

  viz::init_viz(*this, schema());
}

void ForestShuffleState::reset_from_setup(const std::array<int, kRemovedAtSetup>& removed_90,
                                          const std::array<int, kDeckInitSize>& deck_143) {
  const std::vector<int> removed(removed_90.begin(), removed_90.end());
  const std::vector<int> deck_cards(deck_143.begin(), deck_143.end());
  reset_from_setup(removed, deck_cards, true, true);
}

StateHash64 ForestShuffleState::state_hash() const {
  return state_hash_for_perspective(data.current_player);
}

void ForestShuffleState::hash_field_slot(Hasher& h, viz::FieldId fid, const std::vector<int>& idx) const {
  const auto& d = data;
  switch (fid) {
    case kCurrentPlayer:        h.add(d.current_player + 3); return;
    case kTerminal:             h.add(d.terminal ? 1 : 0); return;
    case kWinner:               h.add(d.winner + 5); return;
    case kPly:                  h.add(d.ply + 7); return;
    case kTurnNumber:           h.add(d.turn_number + 11); return;
    case kPhase:                h.add(d.phase + 13); return;
    case kDeckSize:             h.add(d.deck_size + 17); return;
    case kWinterRevealed:       h.add(d.winter_revealed + 19); return;
    case kClearingCount:        h.add(d.clearing_count + 23); return;
    case kPendingPlayMode:      h.add(d.pending_play_mode + 29); return;
    case kPendingCardId:        h.add(d.pending_card_id + 31); return;
    case kPendingCardKind:      h.add(d.pending_card_kind + 37); return;
    case kPendingSide:          h.add(d.pending_side + 41); return;
    case kPendingTreeIdx:       h.add(d.pending_tree_idx + 43); return;
    case kPendingPayLeft:       h.add(d.pending_pay_left + 47); return;
    case kPendingPayMinKind:    h.add(d.pending_pay_min_kind + 53); return;
    case kPendingBonusOk:       h.add(d.pending_bonus_ok + 59); return;
    case kPendingPaidCount:     h.add(d.pending_paid_count + 61); return;
    case kPendingFreeArg:       h.add(d.pending_free_arg + 67); return;
    case kPendingRaccoonPlaced: h.add(d.pending_raccoon_placed + 71); return;
    case kPendingMoleDraws:     h.add(d.pending_mole_draws + 73); return;
    case kPendingTakeLeft:      h.add(d.pending_take_left + 79); return;
    case kPendingTakeDest:      h.add(d.pending_take_dest + 83); return;
    case kPendingTakeFilter:    h.add(d.pending_take_filter + 89); return;
    case kPendingQLen:          h.add(d.pending_q_len + 97); return;
    case kPendingQType:         h.add(d.pending_q_type[at(idx[0])] + 101); return;
    case kPendingQArg:          h.add(d.pending_q_arg[at(idx[0])] + 103); return;
    case kHandCount:            h.add(d.hand_count[at(idx[0])] + 107); return;
    case kCaveCount:            h.add(d.cave_count[at(idx[0])] + 109); return;
    case kSaplingCount:         h.add(d.sapling_count[at(idx[0])] + 113); return;
    case kSecretCaveCount:      h.add(d.secret_cave_count[at(idx[0])] + 127); return;
    case kTreeCount:            h.add(d.tree_count[at(idx[0])] + 131); return;
    case kScores:               h.add(d.scores[at(idx[0])] + 137); return;
    case kScoreTree:            h.add(d.score_tree[at(idx[0])] + 139); return;
    case kScoreTopBot:          h.add(d.score_top_bot[at(idx[0])] + 149); return;
    case kScoreLeftRight:       h.add(d.score_left_right[at(idx[0])] + 151); return;
    case kScoreCave:            h.add(d.score_cave[at(idx[0])] + 157); return;
    case kHasAlpine:            h.add(d.has_alpine + 163); return;
    case kHasWoodland:          h.add(d.has_woodland + 167); return;
    default:                    return;
  }
}

void ForestShuffleState::hash_field_bulk(Hasher& h, viz::FieldId fid, const viz::VizTensor& v,
                                         int perspective) const {
  const auto& d = data;
  switch (fid) {
    case kClearing:
      h.add(fid);
      h.add_pod_array(d.clearing.data(), d.clearing.size());
      return;
    case kDiscardPublic:
      h.add(fid);
      h.add_pod_array(d.discard_public.data(), d.discard_public.size());
      return;
    case kCavePublic:
      static_assert(sizeof(d.cave_public) == kNumPlayers * kNumCards * sizeof(std::int8_t));
      h.add(fid);
      h.add_pod_array(&d.cave_public[0][0], kNumPlayers * kNumCards);
      return;
    case kHandKnownPublic:
      static_assert(sizeof(d.hand_known_public) == kNumPlayers * kNumCards * sizeof(std::int8_t));
      h.add(fid);
      h.add_pod_array(&d.hand_known_public[0][0], kNumPlayers * kNumCards);
      return;
    case kHandMaybeFacedown:
      static_assert(sizeof(d.hand_maybe_facedown) == kNumPlayers * kNumCards * sizeof(std::int8_t));
      h.add(fid);
      h.add_pod_array(&d.hand_maybe_facedown[0][0], kNumPlayers * kNumCards);
      return;
    case kTreeSpecies:
      static_assert(sizeof(d.tree_species) == kNumPlayers * kMaxTreesPerPlayer * sizeof(std::int8_t));
      h.add(fid);
      h.add_pod_array(&d.tree_species[0][0], kNumPlayers * kMaxTreesPerPlayer);
      return;
    case kTreeFaceupCard:
      static_assert(sizeof(d.tree_faceup_card) == kNumPlayers * kMaxTreesPerPlayer * sizeof(std::int16_t));
      h.add(fid);
      h.add_pod_array(&d.tree_faceup_card[0][0], kNumPlayers * kMaxTreesPerPlayer);
      return;
    case kSlotTopCount:
      static_assert(sizeof(d.slot_top_count) == kNumPlayers * kMaxTreesPerPlayer * sizeof(std::int8_t));
      h.add(fid);
      h.add_pod_array(&d.slot_top_count[0][0], kNumPlayers * kMaxTreesPerPlayer);
      return;
    case kSlotTopCards:
      static_assert(sizeof(d.slot_top_cards) == kNumPlayers * kMaxTreesPerPlayer * kMaxTopStack * sizeof(std::int16_t));
      h.add(fid);
      h.add_pod_array(&d.slot_top_cards[0][0][0], kNumPlayers * kMaxTreesPerPlayer * kMaxTopStack);
      return;
    case kSlotBotCount:
      static_assert(sizeof(d.slot_bot_count) == kNumPlayers * kMaxTreesPerPlayer * sizeof(std::int8_t));
      h.add(fid);
      h.add_pod_array(&d.slot_bot_count[0][0], kNumPlayers * kMaxTreesPerPlayer);
      return;
    case kSlotBotCards:
      static_assert(sizeof(d.slot_bot_cards) == kNumPlayers * kMaxTreesPerPlayer * kMaxToadsPerSlot * sizeof(std::int16_t));
      h.add(fid);
      h.add_pod_array(&d.slot_bot_cards[0][0][0], kNumPlayers * kMaxTreesPerPlayer * kMaxToadsPerSlot);
      return;
    case kSlotLeftCount:
      static_assert(sizeof(d.slot_left_count) == kNumPlayers * kMaxTreesPerPlayer * sizeof(std::int8_t));
      h.add(fid);
      h.add_pod_array(&d.slot_left_count[0][0], kNumPlayers * kMaxTreesPerPlayer);
      return;
    case kSlotLeftCards:
      static_assert(sizeof(d.slot_left_cards) == kNumPlayers * kMaxTreesPerPlayer * kMaxHaresPerSlot * sizeof(std::int16_t));
      h.add(fid);
      h.add_pod_array(&d.slot_left_cards[0][0][0], kNumPlayers * kMaxTreesPerPlayer * kMaxHaresPerSlot);
      return;
    case kSlotRightCount:
      static_assert(sizeof(d.slot_right_count) == kNumPlayers * kMaxTreesPerPlayer * sizeof(std::int8_t));
      h.add(fid);
      h.add_pod_array(&d.slot_right_count[0][0], kNumPlayers * kMaxTreesPerPlayer);
      return;
    case kSlotRightCards:
      static_assert(sizeof(d.slot_right_cards) == kNumPlayers * kMaxTreesPerPlayer * kMaxHaresPerSlot * sizeof(std::int16_t));
      h.add(fid);
      h.add_pod_array(&d.slot_right_cards[0][0][0], kNumPlayers * kMaxTreesPerPlayer * kMaxHaresPerSlot);
      return;
    case kHandCards:
      h.add(fid);
      for (int p = 0; p < kNumPlayers; ++p) {
        h.add(p);
        if (p == perspective) h.add_pod_array(d.hand_cards[at(p)].data(), kNumCards);
        else h.combine(kHiddenHashSentinel);
      }
      return;
    case kTreeSaplingCard:
      h.add(fid);
      for (int p = 0; p < kNumPlayers; ++p) {
        h.add(p);
        if (p == perspective) h.add_pod_array(d.tree_sapling_card[at(p)].data(), kMaxTreesPerPlayer);
        else h.combine(kHiddenHashSentinel);
      }
      return;
    case kCaveSecret:
      h.add(fid);
      for (int p = 0; p < kNumPlayers; ++p) {
        h.add(p);
        if (p == perspective) h.add_pod_array(d.cave_secret[at(p)].data(), kNumCards);
        else h.combine(kHiddenHashSentinel);
      }
      return;
    case kRaccoonMinKind:
      h.add(fid);
      for (int p = 0; p < kNumPlayers; ++p) {
        h.add(p);
        if (p == perspective) h.add(d.raccoon_min_kind[at(p)] + 79);
        else h.combine(kHiddenHashSentinel);
      }
      return;
    case kVoleAllowed:
      h.add(fid);
      for (int p = 0; p < kNumPlayers; ++p) {
        h.add(p);
        if (p == perspective) h.add_pod_array(d.vole_allowed[at(p)].data(), kNumCards);
        else h.combine(kHiddenHashSentinel);
      }
      return;
    case kDeck:
    case kInitialRemoved:
      h.add(fid);
      h.combine(kHiddenHashSentinel);
      return;
    default:
      break;
  }
  IGameState::hash_field_bulk(h, fid, v, perspective);
}

std::any ForestShuffleState::read_field_slot(viz::FieldId fid, const std::vector<int>& idx) const {
  const auto& d = data;
  switch (fid) {
    case kCurrentPlayer:        return std::any(static_cast<int>(d.current_player));
    case kTerminal:             return std::any(d.terminal ? 1 : 0);
    case kWinner:               return std::any(static_cast<int>(d.winner));
    case kPly:                  return std::any(d.ply);
    case kTurnNumber:           return std::any(d.turn_number);
    case kPhase:                return std::any(static_cast<int>(d.phase));
    case kDeckSize:             return std::any(static_cast<int>(d.deck_size));
    case kWinterRevealed:       return std::any(static_cast<int>(d.winter_revealed));
    case kClearingCount:        return std::any(static_cast<int>(d.clearing_count));
    case kPendingPlayMode:      return std::any(static_cast<int>(d.pending_play_mode));
    case kPendingCardId:        return std::any(static_cast<int>(d.pending_card_id));
    case kPendingCardKind:      return std::any(static_cast<int>(d.pending_card_kind));
    case kPendingSide:          return std::any(static_cast<int>(d.pending_side));
    case kPendingTreeIdx:       return std::any(static_cast<int>(d.pending_tree_idx));
    case kPendingPayLeft:       return std::any(static_cast<int>(d.pending_pay_left));
    case kPendingPayMinKind:    return std::any(static_cast<int>(d.pending_pay_min_kind));
    case kPendingBonusOk:       return std::any(static_cast<int>(d.pending_bonus_ok));
    case kPendingPaidCount:     return std::any(static_cast<int>(d.pending_paid_count));
    case kPendingFreeArg:       return std::any(static_cast<int>(d.pending_free_arg));
    case kPendingRaccoonPlaced: return std::any(static_cast<int>(d.pending_raccoon_placed));
    case kPendingMoleDraws:     return std::any(static_cast<int>(d.pending_mole_draws));
    case kPendingTakeLeft:      return std::any(static_cast<int>(d.pending_take_left));
    case kPendingTakeDest:      return std::any(static_cast<int>(d.pending_take_dest));
    case kPendingTakeFilter:    return std::any(static_cast<int>(d.pending_take_filter));
    case kPendingQLen:          return std::any(static_cast<int>(d.pending_q_len));
    case kPendingQType:         return std::any(static_cast<int>(d.pending_q_type[at(idx[0])]));
    case kPendingQArg:          return std::any(static_cast<int>(d.pending_q_arg[at(idx[0])]));
    case kClearing:             return std::any(static_cast<int>(d.clearing[at(idx[0])]));
    case kDiscardPublic:        return std::any(static_cast<int>(d.discard_public[at(idx[0])]));
    case kCavePublic:           return std::any(static_cast<int>(d.cave_public[at(idx[0])][at(idx[1])]));
    case kHandKnownPublic:      return std::any(static_cast<int>(d.hand_known_public[at(idx[0])][at(idx[1])]));
    case kHandMaybeFacedown:    return std::any(static_cast<int>(d.hand_maybe_facedown[at(idx[0])][at(idx[1])]));
    case kHandCount:            return std::any(static_cast<int>(d.hand_count[at(idx[0])]));
    case kCaveCount:            return std::any(static_cast<int>(d.cave_count[at(idx[0])]));
    case kSaplingCount:         return std::any(static_cast<int>(d.sapling_count[at(idx[0])]));
    case kSecretCaveCount:      return std::any(static_cast<int>(d.secret_cave_count[at(idx[0])]));
    case kTreeCount:            return std::any(static_cast<int>(d.tree_count[at(idx[0])]));
    case kTreeSpecies:          return std::any(static_cast<int>(d.tree_species[at(idx[0])][at(idx[1])]));
    case kTreeFaceupCard:       return std::any(static_cast<int>(d.tree_faceup_card[at(idx[0])][at(idx[1])]));
    case kSlotTopCount:         return std::any(static_cast<int>(d.slot_top_count[at(idx[0])][at(idx[1])]));
    case kSlotTopCards:         return std::any(static_cast<int>(d.slot_top_cards[at(idx[0])][at(idx[1])][at(idx[2])]));
    case kSlotBotCount:         return std::any(static_cast<int>(d.slot_bot_count[at(idx[0])][at(idx[1])]));
    case kSlotBotCards:         return std::any(static_cast<int>(d.slot_bot_cards[at(idx[0])][at(idx[1])][at(idx[2])]));
    case kSlotLeftCount:        return std::any(static_cast<int>(d.slot_left_count[at(idx[0])][at(idx[1])]));
    case kSlotLeftCards:        return std::any(static_cast<int>(d.slot_left_cards[at(idx[0])][at(idx[1])][at(idx[2])]));
    case kSlotRightCount:       return std::any(static_cast<int>(d.slot_right_count[at(idx[0])][at(idx[1])]));
    case kSlotRightCards:       return std::any(static_cast<int>(d.slot_right_cards[at(idx[0])][at(idx[1])][at(idx[2])]));
    case kScores:               return std::any(d.scores[at(idx[0])]);
    case kScoreTree:            return std::any(d.score_tree[at(idx[0])]);
    case kScoreTopBot:          return std::any(d.score_top_bot[at(idx[0])]);
    case kScoreLeftRight:       return std::any(d.score_left_right[at(idx[0])]);
    case kScoreCave:            return std::any(d.score_cave[at(idx[0])]);
    case kHandCards:            return std::any(static_cast<int>(d.hand_cards[at(idx[0])][at(idx[1])]));
    case kTreeSaplingCard:      return std::any(static_cast<int>(d.tree_sapling_card[at(idx[0])][at(idx[1])]));
    case kCaveSecret:           return std::any(static_cast<int>(d.cave_secret[at(idx[0])][at(idx[1])]));
    case kRaccoonMinKind:       return std::any(static_cast<int>(d.raccoon_min_kind[at(idx[0])]));
    case kVoleAllowed:          return std::any(static_cast<int>(d.vole_allowed[at(idx[0])][at(idx[1])]));
    case kDeck:                 return std::any(static_cast<int>(d.deck[at(idx[0])]));
    case kInitialRemoved:       return std::any(static_cast<int>(d.initial_removed[at(idx[0])]));
    case kHasAlpine:            return std::any(static_cast<int>(d.has_alpine));
    case kHasWoodland:          return std::any(static_cast<int>(d.has_woodland));
  }
  return {};
}

void ForestShuffleState::write_field_slot(viz::FieldId fid, const std::vector<int>& idx, const std::any& value) {
  auto& d = data;
  auto as_int = [&]() -> int {
    if (value.type() == typeid(int)) return std::any_cast<int>(value);
    if (value.type() == typeid(bool)) return std::any_cast<bool>(value) ? 1 : 0;
    return 0;
  };
  auto as_i8 = [&]() { return static_cast<std::int8_t>(as_int()); };
  auto as_i16 = [&]() { return static_cast<std::int16_t>(as_int()); };
  switch (fid) {
    case kCurrentPlayer:        d.current_player = as_i8(); return;
    case kTerminal:             d.terminal = as_int() != 0; return;
    case kWinner:               d.winner = as_i8(); return;
    case kPly:                  d.ply = as_int(); return;
    case kTurnNumber:           d.turn_number = as_int(); return;
    case kPhase:                d.phase = as_i8(); return;
    case kDeckSize:             d.deck_size = as_i16(); return;
    case kWinterRevealed:       d.winter_revealed = as_i8(); return;
    case kClearingCount:        d.clearing_count = as_i8(); return;
    case kPendingPlayMode:      d.pending_play_mode = as_i8(); return;
    case kPendingCardId:        d.pending_card_id = as_i16(); return;
    case kPendingCardKind:      d.pending_card_kind = as_i16(); return;
    case kPendingSide:          d.pending_side = as_i8(); return;
    case kPendingTreeIdx:       d.pending_tree_idx = as_i8(); return;
    case kPendingPayLeft:       d.pending_pay_left = as_i8(); return;
    case kPendingPayMinKind:    d.pending_pay_min_kind = as_i16(); return;
    case kPendingBonusOk:       d.pending_bonus_ok = as_i8(); return;
    case kPendingPaidCount:     d.pending_paid_count = as_i8(); return;
    case kPendingFreeArg:       d.pending_free_arg = as_i16(); return;
    case kPendingRaccoonPlaced: d.pending_raccoon_placed = as_i8(); return;
    case kPendingMoleDraws:     d.pending_mole_draws = as_i8(); return;
    case kPendingTakeLeft:      d.pending_take_left = as_i8(); return;
    case kPendingTakeDest:      d.pending_take_dest = as_i8(); return;
    case kPendingTakeFilter:    d.pending_take_filter = as_i8(); return;
    case kPendingQLen:          d.pending_q_len = as_i8(); return;
    case kPendingQType:         d.pending_q_type[at(idx[0])] = as_i8(); return;
    case kPendingQArg:          d.pending_q_arg[at(idx[0])] = as_i16(); return;
    case kClearing:             d.clearing[at(idx[0])] = as_i8(); return;
    case kDiscardPublic:        d.discard_public[at(idx[0])] = as_i8(); return;
    case kCavePublic:           d.cave_public[at(idx[0])][at(idx[1])] = as_i8(); return;
    case kHandKnownPublic:      d.hand_known_public[at(idx[0])][at(idx[1])] = as_i8(); return;
    case kHandMaybeFacedown:    d.hand_maybe_facedown[at(idx[0])][at(idx[1])] = as_i8(); return;
    case kHandCount:            d.hand_count[at(idx[0])] = as_i8(); return;
    case kCaveCount:            d.cave_count[at(idx[0])] = as_i16(); return;
    case kSaplingCount:         d.sapling_count[at(idx[0])] = as_i8(); return;
    case kSecretCaveCount:      d.secret_cave_count[at(idx[0])] = as_i16(); return;
    case kTreeCount:            d.tree_count[at(idx[0])] = as_i8(); return;
    case kTreeSpecies:          d.tree_species[at(idx[0])][at(idx[1])] = as_i8(); return;
    case kTreeFaceupCard:       d.tree_faceup_card[at(idx[0])][at(idx[1])] = as_i16(); return;
    case kSlotTopCount:         d.slot_top_count[at(idx[0])][at(idx[1])] = as_i8(); return;
    case kSlotTopCards:         d.slot_top_cards[at(idx[0])][at(idx[1])][at(idx[2])] = as_i16(); return;
    case kSlotBotCount:         d.slot_bot_count[at(idx[0])][at(idx[1])] = as_i8(); return;
    case kSlotBotCards:         d.slot_bot_cards[at(idx[0])][at(idx[1])][at(idx[2])] = as_i16(); return;
    case kSlotLeftCount:        d.slot_left_count[at(idx[0])][at(idx[1])] = as_i8(); return;
    case kSlotLeftCards:        d.slot_left_cards[at(idx[0])][at(idx[1])][at(idx[2])] = as_i16(); return;
    case kSlotRightCount:       d.slot_right_count[at(idx[0])][at(idx[1])] = as_i8(); return;
    case kSlotRightCards:       d.slot_right_cards[at(idx[0])][at(idx[1])][at(idx[2])] = as_i16(); return;
    case kScores:               d.scores[at(idx[0])] = as_int(); return;
    case kScoreTree:            d.score_tree[at(idx[0])] = as_int(); return;
    case kScoreTopBot:          d.score_top_bot[at(idx[0])] = as_int(); return;
    case kScoreLeftRight:       d.score_left_right[at(idx[0])] = as_int(); return;
    case kScoreCave:            d.score_cave[at(idx[0])] = as_int(); return;
    case kHandCards:            d.hand_cards[at(idx[0])][at(idx[1])] = as_i8(); return;
    case kTreeSaplingCard:      d.tree_sapling_card[at(idx[0])][at(idx[1])] = as_i16(); return;
    case kCaveSecret:           d.cave_secret[at(idx[0])][at(idx[1])] = as_i8(); return;
    case kRaccoonMinKind:       d.raccoon_min_kind[at(idx[0])] = as_i16(); return;
    case kVoleAllowed:          d.vole_allowed[at(idx[0])][at(idx[1])] = as_i8(); return;
    case kDeck:                 d.deck[at(idx[0])] = as_i16(); return;
    case kInitialRemoved:       d.initial_removed[at(idx[0])] = as_i8(); return;
    case kHasAlpine:            d.has_alpine = as_i8(); return;
    case kHasWoodland:          d.has_woodland = as_i8(); return;
  }
}

void ForestShuffleState::mask_field_slot(viz::FieldId fid, const std::vector<int>& idx) {
  switch (fid) {
    case kHandCards:
      data.hand_cards[at(idx[0])][at(idx[1])] = kPlaceholderInt8;
      return;
    case kTreeSaplingCard:
      data.tree_sapling_card[at(idx[0])][at(idx[1])] = kPlaceholderInt16;
      return;
    case kCaveSecret:
      data.cave_secret[at(idx[0])][at(idx[1])] = kPlaceholderInt8;
      return;
    case kRaccoonMinKind:
      data.raccoon_min_kind[at(idx[0])] = kPlaceholderInt16;
      return;
    case kVoleAllowed:
      data.vole_allowed[at(idx[0])][at(idx[1])] = kPlaceholderInt8;
      return;
    case kDeck:
      data.deck[at(idx[0])] = kPlaceholderInt16;
      return;
    case kInitialRemoved:
      data.initial_removed[at(idx[0])] = kPlaceholderInt8;
      return;
    default:
      return;
  }
}

}  // namespace board_ai::forestshuffle
