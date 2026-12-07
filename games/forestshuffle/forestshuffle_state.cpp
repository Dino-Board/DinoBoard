#include "forestshuffle_state.h"

#include <algorithm>
#include <numeric>
#include <random>
#include <stdexcept>

#include "../../engine/core/masked_state.h"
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
};

inline std::size_t at(int i) { return static_cast<std::size_t>(i); }

void init_empty_data(ForestShuffleData& d) {
  d = ForestShuffleData{};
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
    return sc;
  }();
  return s;
}

ForestShuffleState::ForestShuffleState() { reset_with_seed(0xF05E5701ULL); }

void ForestShuffleState::reset_with_seed(std::uint64_t seed) {
  IGameState::reset_step_count_base();
  std::mt19937_64 rng;
  rng.seed(seed);
  auto fy_shuffle = [&rng](auto& vec) {
    for (int i = static_cast<int>(vec.size()) - 1; i > 0; --i) {
      const int j = static_cast<int>(rng() % static_cast<std::uint64_t>(i + 1));
      std::swap(vec[at(i)], vec[at(j)]);
    }
  };

  // Collect all 230 non-winter cards (Base 158 + Alpine 36 + Woodland Edge 36) and shuffle.
  std::vector<int> playable;
  playable.reserve(kNumPlayableCards);
  for (int c = 0; c < kNumCards; ++c) {
    if (!is_winter_card(c)) playable.push_back(c);
  }
  fy_shuffle(playable);

  // Remove first 90 face-down (BGA CARD_TO_REMOVE[2 expansions][2p] = 90).
  std::array<int, kRemovedAtSetup> removed{};
  for (int i = 0; i < kRemovedAtSetup; ++i) removed[at(i)] = playable[at(i)];

  // Remaining 140 cards: bottom intdiv(140,3)=46 + 2 winter cards shuffled (=48),
  // 3rd winter on top (idx 48), top 94 cards stacked above -> 143 total.
  constexpr int kBottomNonWinter = 46;
  std::vector<int> bottom;
  bottom.reserve(kBottomNonWinter + 2);
  for (int i = 0; i < kBottomNonWinter; ++i) bottom.push_back(playable[at(kRemovedAtSetup + i)]);
  bottom.push_back(kWinterCardFirst);      // 66
  bottom.push_back(kWinterCardFirst + 1);  // 67
  fy_shuffle(bottom);

  std::array<int, kDeckInitSize> deck_143{};
  for (int i = 0; i < kBottomNonWinter + 2; ++i) deck_143[at(i)] = bottom[at(i)];
  deck_143[at(kWinter1DeckIdx)] = kWinterCardLast;  // 68 at idx 48
  constexpr int kTopNonWinter = (kNumPlayableCards - kRemovedAtSetup) - kBottomNonWinter;  // 94
  for (int i = 0; i < kTopNonWinter; ++i) {
    deck_143[at(kWinter1DeckIdx + 1 + i)] = playable[at(kRemovedAtSetup + kBottomNonWinter + i)];
  }

  reset_from_setup(removed, deck_143);
}

void ForestShuffleState::reset_from_setup(const std::array<int, kRemovedAtSetup>& removed_90,
                                          const std::array<int, kDeckInitSize>& deck_143) {
  IGameState::reset_step_count_base();
  init_empty_data(data);
  undo_stack_.clear();

  for (int c : removed_90) data.initial_removed[at(c)] = 1;

  int top = kDeckInitSize;
  for (int p = 0; p < kNumPlayers; ++p) {
    for (int k = 0; k < kStartHandSize; ++k) {
      const int c = deck_143[at(--top)];
      data.hand_cards[at(p)][at(c)] = 1;
    }
    data.hand_count[at(p)] = kStartHandSize;
  }
  data.deck_size = static_cast<std::int16_t>(top);  // 131
  for (int i = 0; i < top; ++i) data.deck[at(i)] = static_cast<std::int16_t>(deck_143[at(i)]);
  data.current_player = 0;
  data.phase = kPhaseMain;
  data.turn_number = 1;

  viz::init_viz(*this, schema());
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
    default:                    return;
  }
}

void ForestShuffleState::hash_field_bulk(Hasher& h, viz::FieldId fid, const viz::VizTensor& v,
                                         int perspective) const {
  const auto& d = data;
  switch (fid) {
    case kClearing:
      for (int c = 0; c < kNumCards; ++c) { h.add(fid); h.add(c); h.add(d.clearing[at(c)] + 7); }
      return;
    case kDiscardPublic:
      for (int c = 0; c < kNumCards; ++c) { h.add(fid); h.add(c); h.add(d.discard_public[at(c)] + 11); }
      return;
    case kCavePublic:
      for (int p = 0; p < kNumPlayers; ++p)
        for (int c = 0; c < kNumCards; ++c) { h.add(fid); h.add(p); h.add(c); h.add(d.cave_public[at(p)][at(c)] + 13); }
      return;
    case kHandKnownPublic:
      for (int p = 0; p < kNumPlayers; ++p)
        for (int c = 0; c < kNumCards; ++c) { h.add(fid); h.add(p); h.add(c); h.add(d.hand_known_public[at(p)][at(c)] + 17); }
      return;
    case kHandMaybeFacedown:
      for (int p = 0; p < kNumPlayers; ++p)
        for (int c = 0; c < kNumCards; ++c) { h.add(fid); h.add(p); h.add(c); h.add(d.hand_maybe_facedown[at(p)][at(c)] + 19); }
      return;
    case kTreeSpecies:
      for (int p = 0; p < kNumPlayers; ++p)
        for (int t = 0; t < kMaxTreesPerPlayer; ++t) { h.add(fid); h.add(p); h.add(t); h.add(d.tree_species[at(p)][at(t)] + 23); }
      return;
    case kTreeFaceupCard:
      for (int p = 0; p < kNumPlayers; ++p)
        for (int t = 0; t < kMaxTreesPerPlayer; ++t) { h.add(fid); h.add(p); h.add(t); h.add(d.tree_faceup_card[at(p)][at(t)] + 29); }
      return;
    case kSlotTopCount:
      for (int p = 0; p < kNumPlayers; ++p)
        for (int t = 0; t < kMaxTreesPerPlayer; ++t) { h.add(fid); h.add(p); h.add(t); h.add(d.slot_top_count[at(p)][at(t)] + 31); }
      return;
    case kSlotTopCards:
      for (int p = 0; p < kNumPlayers; ++p)
        for (int t = 0; t < kMaxTreesPerPlayer; ++t)
          for (int k = 0; k < kMaxTopStack; ++k) {
            h.add(fid); h.add(p); h.add(t); h.add(k); h.add(d.slot_top_cards[at(p)][at(t)][at(k)] + 37);
          }
      return;
    case kSlotBotCount:
      for (int p = 0; p < kNumPlayers; ++p)
        for (int t = 0; t < kMaxTreesPerPlayer; ++t) { h.add(fid); h.add(p); h.add(t); h.add(d.slot_bot_count[at(p)][at(t)] + 41); }
      return;
    case kSlotBotCards:
      for (int p = 0; p < kNumPlayers; ++p)
        for (int t = 0; t < kMaxTreesPerPlayer; ++t)
          for (int k = 0; k < kMaxToadsPerSlot; ++k) {
            h.add(fid); h.add(p); h.add(t); h.add(k); h.add(d.slot_bot_cards[at(p)][at(t)][at(k)] + 43);
          }
      return;
    case kSlotLeftCount:
      for (int p = 0; p < kNumPlayers; ++p)
        for (int t = 0; t < kMaxTreesPerPlayer; ++t) { h.add(fid); h.add(p); h.add(t); h.add(d.slot_left_count[at(p)][at(t)] + 47); }
      return;
    case kSlotLeftCards:
      for (int p = 0; p < kNumPlayers; ++p)
        for (int t = 0; t < kMaxTreesPerPlayer; ++t)
          for (int k = 0; k < kMaxHaresPerSlot; ++k) {
            h.add(fid); h.add(p); h.add(t); h.add(k); h.add(d.slot_left_cards[at(p)][at(t)][at(k)] + 53);
          }
      return;
    case kSlotRightCount:
      for (int p = 0; p < kNumPlayers; ++p)
        for (int t = 0; t < kMaxTreesPerPlayer; ++t) { h.add(fid); h.add(p); h.add(t); h.add(d.slot_right_count[at(p)][at(t)] + 59); }
      return;
    case kSlotRightCards:
      for (int p = 0; p < kNumPlayers; ++p)
        for (int t = 0; t < kMaxTreesPerPlayer; ++t)
          for (int k = 0; k < kMaxHaresPerSlot; ++k) {
            h.add(fid); h.add(p); h.add(t); h.add(k); h.add(d.slot_right_cards[at(p)][at(t)][at(k)] + 61);
          }
      return;
    case kHandCards:
      for (int p = 0; p < kNumPlayers; ++p)
        for (int c = 0; c < kNumCards; ++c) {
          h.add(fid); h.add(p); h.add(c);
          if (p == perspective) h.add(d.hand_cards[at(p)][at(c)] + 67);
          else h.combine(kHiddenHashSentinel);
        }
      return;
    case kTreeSaplingCard:
      for (int p = 0; p < kNumPlayers; ++p)
        for (int t = 0; t < kMaxTreesPerPlayer; ++t) {
          h.add(fid); h.add(p); h.add(t);
          if (p == perspective) h.add(d.tree_sapling_card[at(p)][at(t)] + 71);
          else h.combine(kHiddenHashSentinel);
        }
      return;
    case kCaveSecret:
      for (int p = 0; p < kNumPlayers; ++p)
        for (int c = 0; c < kNumCards; ++c) {
          h.add(fid); h.add(p); h.add(c);
          if (p == perspective) h.add(d.cave_secret[at(p)][at(c)] + 73);
          else h.combine(kHiddenHashSentinel);
        }
      return;
    case kRaccoonMinKind:
      for (int p = 0; p < kNumPlayers; ++p) {
        h.add(fid); h.add(p);
        if (p == perspective) h.add(d.raccoon_min_kind[at(p)] + 79);
        else h.combine(kHiddenHashSentinel);
      }
      return;
    case kVoleAllowed:
      for (int p = 0; p < kNumPlayers; ++p)
        for (int c = 0; c < kNumCards; ++c) {
          h.add(fid); h.add(p); h.add(c);
          if (p == perspective) h.add(d.vole_allowed[at(p)][at(c)] + 83);
          else h.combine(kHiddenHashSentinel);
        }
      return;
    case kDeck:
      for (int i = 0; i < kDeckInitSize; ++i) { h.add(fid); h.add(i); h.combine(kHiddenHashSentinel); }
      return;
    case kInitialRemoved:
      for (int c = 0; c < kNumCards; ++c) { h.add(fid); h.add(c); h.combine(kHiddenHashSentinel); }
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
