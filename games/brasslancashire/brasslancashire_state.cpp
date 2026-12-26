#include "brasslancashire_state.h"

#include <algorithm>
#include <random>

#include "../../engine/core/masked_state.h"
#include "../../engine/core/schema_hash.h"
#include "../../engine/core/viz_runtime.h"

namespace board_ai::brasslancashire {

namespace {

enum : viz::FieldId {
  kEra = 0,
  kRound,
  kTurnOrder,
  kTurnIdx,
  kActionsLeft,
  kCurrentPlayer,
  kRoundSpent,
  kGameOver,
  kWinner,
  kVirtualLinkEnabled,
  kPly,
  kDeckAtRoundStart,
  kPhase,
  kResumeKind,
  kPendingAction,
  kPendingCard1,
  kPendingCard2,
  kPendingSlot,
  kPendingInd,
  kPendingLink1,
  kPendingLink2,
  kPendingCoalLeft,
  kPendingIronLeft,
  kPendingSellCount,
  kPendingDevelopCount,
  kPendingShortfallPlayer,
  kPendingShortfallOwed,
  kPendingShortfallNext,
  kCoalMarket,
  kIronMarket,
  kDistantMarketPos,
  kDistantDiscardCount,
  kDistantDiscards,
  kSlotOwner,
  kSlotIndustry,
  kSlotLevel,
  kSlotFlipped,
  kSlotCubes,
  kLinkOwner,
  kMoney,
  kIncomeSpace,
  kVp,
  kLinksLeft,
  kHandSizeField,
  kPublicDiscardCount,
  kPublicDiscard,
  kMatCounts,
  kScoreBreakdown,
  kDeckSizeField,
  kUnderDeckSizeField,
  kDistantDeckSizeField,
  kHandCards,
  kDeck,
  kUnderDeck,
  kDistantDeck,
};

inline std::size_t at(int i) { return static_cast<std::size_t>(i); }

template <int NPlayers>
void init_empty_data(BrassLancashireData<NPlayers>& d) {
  using Cfg = BrassLancashireConfig<NPlayers>;
  d = BrassLancashireData<NPlayers>{};
  for (int p = 0; p < Cfg::kPlayers; ++p) {
    d.turn_order[at(p)] = static_cast<std::int8_t>(p);
    d.round_spent[at(p)] = 0;
    d.money[at(p)] = kInitialMoney;
    d.income_space[at(p)] = kInitialIncomeSpace;
    d.vp[at(p)] = 0;
    d.links_left[at(p)] = kLinksPerPlayer;
    d.hand_size[at(p)] = 0;
    d.public_discard_count[at(p)] = 0;
    d.public_discard[at(p)].fill(-1);
    d.hand_cards[at(p)].fill(0);
    d.score_breakdown[at(p)].fill(0);
    for (int ind = 0; ind < kNumIndustries; ++ind) {
      for (int lv = 0; lv < kNumTileLevelSlots; ++lv) {
        d.mat_counts[at(p)][at(ind)][at(lv)] = tile_spec(ind, lv).count;
      }
    }
  }
  d.distant_discards.fill(kDcmEmptySlot);
  d.slot_owner.fill(-1);
  d.slot_industry.fill(-1);
  d.slot_level.fill(0);
  d.slot_flipped.fill(0);
  d.slot_cubes.fill(0);
  d.link_owner.fill(-1);
  d.deck.fill(-1);
  d.under_deck.fill(-1);
  d.distant_deck.fill(kDcmEmptySlot);
}

}  // namespace

template <int NPlayers>
const viz::VisibilitySchema& BrassLancashireState<NPlayers>::schema() {
  static const viz::VisibilitySchema s = []() {
    viz::VisibilitySchema sc;
    sc.n_players = Cfg::kPlayers;
    viz::declare_field(sc, "era", viz::all_public({}, Cfg::kPlayers));
    viz::declare_field(sc, "round", viz::all_public({}, Cfg::kPlayers));
    viz::declare_field(sc, "turn_order", viz::all_public({Cfg::kPlayers}, Cfg::kPlayers));
    viz::declare_field(sc, "turn_idx", viz::all_public({}, Cfg::kPlayers));
    viz::declare_field(sc, "actions_left", viz::all_public({}, Cfg::kPlayers));
    viz::declare_field(sc, "current_player", viz::all_public({}, Cfg::kPlayers));
    viz::declare_field(sc, "round_spent", viz::all_public({Cfg::kPlayers}, Cfg::kPlayers));
    viz::declare_field(sc, "game_over", viz::all_public({}, Cfg::kPlayers));
    viz::declare_field(sc, "winner", viz::all_public({}, Cfg::kPlayers));
    viz::declare_field(sc, "virtual_link_enabled", viz::all_public({}, Cfg::kPlayers));
    viz::declare_field(sc, "ply", viz::all_public({}, Cfg::kPlayers));
    viz::declare_field(sc, "deck_at_round_start", viz::all_public({}, Cfg::kPlayers));
    viz::declare_field(sc, "phase", viz::all_public({}, Cfg::kPlayers));
    viz::declare_field(sc, "resume_kind", viz::all_public({}, Cfg::kPlayers));
    viz::declare_field(sc, "pending_action", viz::all_public({}, Cfg::kPlayers));
    viz::declare_field(sc, "pending_card1", viz::all_public({}, Cfg::kPlayers));
    viz::declare_field(sc, "pending_card2", viz::all_public({}, Cfg::kPlayers));
    viz::declare_field(sc, "pending_slot", viz::all_public({}, Cfg::kPlayers));
    viz::declare_field(sc, "pending_ind", viz::all_public({}, Cfg::kPlayers));
    viz::declare_field(sc, "pending_link1", viz::all_public({}, Cfg::kPlayers));
    viz::declare_field(sc, "pending_link2", viz::all_public({}, Cfg::kPlayers));
    viz::declare_field(sc, "pending_coal_left", viz::all_public({}, Cfg::kPlayers));
    viz::declare_field(sc, "pending_iron_left", viz::all_public({}, Cfg::kPlayers));
    viz::declare_field(sc, "pending_sell_count", viz::all_public({}, Cfg::kPlayers));
    viz::declare_field(sc, "pending_develop_count", viz::all_public({}, Cfg::kPlayers));
    viz::declare_field(sc, "pending_shortfall_player", viz::all_public({}, Cfg::kPlayers));
    viz::declare_field(sc, "pending_shortfall_owed", viz::all_public({}, Cfg::kPlayers));
    viz::declare_field(sc, "pending_shortfall_next", viz::all_public({}, Cfg::kPlayers));
    viz::declare_field(sc, "coal_market", viz::all_public({}, Cfg::kPlayers));
    viz::declare_field(sc, "iron_market", viz::all_public({}, Cfg::kPlayers));
    viz::declare_field(sc, "distant_market_pos", viz::all_public({}, Cfg::kPlayers));
    viz::declare_field(sc, "distant_discard_count", viz::all_public({}, Cfg::kPlayers));
    viz::declare_field(sc, "distant_discards", viz::all_public({Cfg::kNumDcmTiles}, Cfg::kPlayers));
    viz::declare_field(sc, "slot_owner", viz::all_public({kNumBoardSlots}, Cfg::kPlayers));
    viz::declare_field(sc, "slot_industry", viz::all_public({kNumBoardSlots}, Cfg::kPlayers));
    viz::declare_field(sc, "slot_level", viz::all_public({kNumBoardSlots}, Cfg::kPlayers));
    viz::declare_field(sc, "slot_flipped", viz::all_public({kNumBoardSlots}, Cfg::kPlayers));
    viz::declare_field(sc, "slot_cubes", viz::all_public({kNumBoardSlots}, Cfg::kPlayers));
    viz::declare_field(sc, "link_owner", viz::all_public({kNumLinks}, Cfg::kPlayers));
    viz::declare_field(sc, "money", viz::all_public({Cfg::kPlayers}, Cfg::kPlayers));
    viz::declare_field(sc, "income_space", viz::all_public({Cfg::kPlayers}, Cfg::kPlayers));
    viz::declare_field(sc, "vp", viz::all_public({Cfg::kPlayers}, Cfg::kPlayers));
    viz::declare_field(sc, "links_left", viz::all_public({Cfg::kPlayers}, Cfg::kPlayers));
    viz::declare_field(sc, "hand_size", viz::all_public({Cfg::kPlayers}, Cfg::kPlayers));
    viz::declare_field(sc, "public_discard_count", viz::all_public({Cfg::kPlayers}, Cfg::kPlayers));
    viz::declare_field(
        sc, "public_discard",
        viz::all_public({Cfg::kPlayers, BrassLancashireData<NPlayers>::kMaxPlayerDiscards},
                        Cfg::kPlayers));
    viz::declare_field(sc, "mat_counts",
                       viz::all_public({Cfg::kPlayers, kNumIndustries, kNumTileLevelSlots}, Cfg::kPlayers));
    viz::declare_field(sc, "score_breakdown",
                       viz::all_public({Cfg::kPlayers, kNumScoreCategories}, Cfg::kPlayers));
    viz::declare_field(sc, "deck_size", viz::all_public({}, Cfg::kPlayers));
    viz::declare_field(sc, "under_deck_size", viz::all_public({}, Cfg::kPlayers));
    viz::declare_field(sc, "distant_deck_size", viz::all_public({}, Cfg::kPlayers));
    viz::declare_field(sc, "hand_cards",
                       viz::owner_only_first_axis({Cfg::kPlayers, Cfg::kDeckSize}, Cfg::kPlayers));
    viz::declare_field(sc, "deck", viz::all_hidden({Cfg::kDeckSize}, Cfg::kPlayers));
    viz::declare_field(sc, "under_deck", viz::all_hidden({Cfg::kRailRothschildCount}, Cfg::kPlayers));
    viz::declare_field(sc, "distant_deck", viz::all_hidden({Cfg::kNumDcmTiles}, Cfg::kPlayers));
    return sc;
  }();
  return s;
}

template <int NPlayers>
BrassLancashireState<NPlayers>::BrassLancashireState() {
  reset_with_seed(0xB8A51A00ULL + static_cast<std::uint64_t>(NPlayers));
}

template <int NPlayers>
void BrassLancashireState<NPlayers>::reset_with_seed(std::uint64_t seed) {
  this->reset_step_count_base();
  std::mt19937_64 rng(seed);
  auto fy_shuffle = [&rng](auto& arr) {
    for (int i = static_cast<int>(arr.size()) - 1; i > 0; --i) {
      const int j = static_cast<int>(rng() % static_cast<std::uint64_t>(i + 1));
      std::swap(arr[at(i)], arr[at(j)]);
    }
  };

  std::array<std::int8_t, Cfg::kDeckSize> deck_order{};
  for (int i = 0; i < Cfg::kDeckSize; ++i) deck_order[at(i)] = static_cast<std::int8_t>(i);
  fy_shuffle(deck_order);

  auto dcm_order = initial_dcm_tiles<NPlayers>();
  fy_shuffle(dcm_order);

  std::array<std::int8_t, Cfg::kPlayers> order{};
  for (int p = 0; p < Cfg::kPlayers; ++p) order[at(p)] = static_cast<std::int8_t>(p);
  fy_shuffle(order);

  reset_from_setup(deck_order, dcm_order, order, rng(), false);
}

template <int NPlayers>
void BrassLancashireState<NPlayers>::reset_from_setup(
    const std::array<std::int8_t, Cfg::kDeckSize>& deck_order,
    const std::array<std::int8_t, Cfg::kNumDcmTiles>& dcm_order,
    const std::array<std::int8_t, Cfg::kPlayers>& turn_order_init,
    std::uint64_t reshuffle_seed,
    bool virtual_link) {
  this->reset_step_count_base();
  init_empty_data<NPlayers>(data);
  data.reshuffle_seed = reshuffle_seed;
  data.virtual_link_enabled = virtual_link;
  data.turn_order = turn_order_init;
  data.turn_idx = 0;
  data.current_player = data.turn_order[0];
  data.actions_left = 1;  // Canal Era Round 1: 1 action per player

  // Bottom NPlayers cards go under the Canal Era Deck tile (unused during Canal Era).
  for (int i = 0; i < Cfg::kCanalUnderDeckCount; ++i) {
    data.under_deck[at(i)] = deck_order[at(i)];
  }
  data.under_deck_size = Cfg::kCanalUnderDeckCount;

  // Deal 8 cards per player in turn order from the top (back) of deck_order.
  int top = Cfg::kDeckSize;
  for (int idx = 0; idx < Cfg::kPlayers; ++idx) {
    const int p = data.turn_order[at(idx)];
    for (int k = 0; k < kHandSize; ++k) {
      const int c = deck_order[at(--top)];
      data.hand_cards[at(p)][at(c)] = 1;
    }
    data.hand_size[at(p)] = kHandSize;
  }

  const int rem = top - Cfg::kCanalUnderDeckCount;
  data.deck_size = static_cast<std::int8_t>(rem);
  data.deck_at_round_start = data.deck_size;
  for (int i = 0; i < rem; ++i) {
    data.deck[at(i)] = deck_order[at(Cfg::kCanalUnderDeckCount + i)];
  }

  data.distant_deck = dcm_order;
  data.distant_deck_size = Cfg::kNumDcmTiles;

  viz::init_viz(*this, schema());
}

template <int NPlayers>
void BrassLancashireState<NPlayers>::reinit_viz() {
  viz::init_viz(*this, schema());
}

template <int NPlayers>
StateHash64 BrassLancashireState<NPlayers>::state_hash() const {
  return this->state_hash_for_perspective(data.current_player);
}

template <int NPlayers>
void BrassLancashireState<NPlayers>::hash_field_bulk(
    Hasher& h, viz::FieldId fid, const viz::VizTensor& v, int perspective) const {
  const auto& d = data;
  switch (fid) {
    case kDistantDiscards:
      for (int i = 0; i < Cfg::kNumDcmTiles; ++i) {
        h.add(static_cast<std::size_t>(fid));
        h.add(i);
        h.add(d.distant_discards[at(i)] + 13);
      }
      return;
    case kSlotOwner:
      for (int s = 0; s < kNumBoardSlots; ++s) {
        h.add(static_cast<std::size_t>(fid));
        h.add(s);
        h.add(d.slot_owner[at(s)] + 17);
      }
      return;
    case kSlotIndustry:
      for (int s = 0; s < kNumBoardSlots; ++s) {
        h.add(static_cast<std::size_t>(fid));
        h.add(s);
        h.add(d.slot_industry[at(s)] + 19);
      }
      return;
    case kSlotLevel:
      for (int s = 0; s < kNumBoardSlots; ++s) {
        h.add(static_cast<std::size_t>(fid));
        h.add(s);
        h.add(d.slot_level[at(s)] + 23);
      }
      return;
    case kSlotFlipped:
      for (int s = 0; s < kNumBoardSlots; ++s) {
        h.add(static_cast<std::size_t>(fid));
        h.add(s);
        h.add(d.slot_flipped[at(s)] + 29);
      }
      return;
    case kSlotCubes:
      for (int s = 0; s < kNumBoardSlots; ++s) {
        h.add(static_cast<std::size_t>(fid));
        h.add(s);
        h.add(d.slot_cubes[at(s)] + 31);
      }
      return;
    case kLinkOwner:
      for (int l = 0; l < kNumLinks; ++l) {
        h.add(static_cast<std::size_t>(fid));
        h.add(l);
        h.add(d.link_owner[at(l)] + 37);
      }
      return;
    case kPublicDiscard:
      for (int p = 0; p < Cfg::kPlayers; ++p) {
        for (int i = 0; i < BrassLancashireData<NPlayers>::kMaxPlayerDiscards; ++i) {
          h.add(static_cast<std::size_t>(fid));
          h.add(p);
          h.add(i);
          h.add(d.public_discard[at(p)][at(i)] + 41);
        }
      }
      return;
    case kMatCounts:
      for (int p = 0; p < Cfg::kPlayers; ++p) {
        for (int ind = 0; ind < kNumIndustries; ++ind) {
          for (int lv = 0; lv < kNumTileLevelSlots; ++lv) {
            h.add(static_cast<std::size_t>(fid));
            h.add(p);
            h.add(ind);
            h.add(lv);
            h.add(d.mat_counts[at(p)][at(ind)][at(lv)] + 11);
          }
        }
      }
      return;
    case kScoreBreakdown:
      for (int p = 0; p < Cfg::kPlayers; ++p) {
        for (int c = 0; c < kNumScoreCategories; ++c) {
          h.add(static_cast<std::size_t>(fid));
          h.add(p);
          h.add(c);
          h.add(d.score_breakdown[at(p)][at(c)] + 47);
        }
      }
      return;
    case kHandCards:
      for (int p = 0; p < Cfg::kPlayers; ++p) {
        for (int c = 0; c < Cfg::kDeckSize; ++c) {
          h.add(static_cast<std::size_t>(fid));
          h.add(p);
          h.add(c);
          if (p == perspective) {
            h.add(d.hand_cards[at(p)][at(c)] + 43);
          } else {
            h.combine(kHiddenHashSentinel);
          }
        }
      }
      return;
    case kDeck:
      for (int i = 0; i < Cfg::kDeckSize; ++i) {
        h.add(static_cast<std::size_t>(fid));
        h.add(i);
        h.combine(kHiddenHashSentinel);
      }
      return;
    case kUnderDeck:
      for (int i = 0; i < Cfg::kRailRothschildCount; ++i) {
        h.add(static_cast<std::size_t>(fid));
        h.add(i);
        h.combine(kHiddenHashSentinel);
      }
      return;
    case kDistantDeck:
      for (int i = 0; i < Cfg::kNumDcmTiles; ++i) {
        h.add(static_cast<std::size_t>(fid));
        h.add(i);
        h.combine(kHiddenHashSentinel);
      }
      return;
    default:
      IGameState::hash_field_bulk(h, fid, v, perspective);
      return;
  }
}

template <int NPlayers>
void BrassLancashireState<NPlayers>::hash_field_slot(
    Hasher& h, viz::FieldId fid, const std::vector<int>& idx) const {
  const auto& d = data;
  switch (fid) {
    case kEra:                    h.add(d.era + 3); return;
    case kRound:                  h.add(d.round + 5); return;
    case kTurnOrder:              h.add(d.turn_order[at(idx[0])] + 7); return;
    case kTurnIdx:                h.add(d.turn_idx + 11); return;
    case kActionsLeft:            h.add(d.actions_left + 13); return;
    case kCurrentPlayer:          h.add(d.current_player + 17); return;
    case kRoundSpent:             h.add(d.round_spent[at(idx[0])] + 19); return;
    case kGameOver:               h.add(d.game_over ? 1 : 0); return;
    case kWinner:                 h.add(d.winner + 23); return;
    case kVirtualLinkEnabled:     h.add(d.virtual_link_enabled ? 1 : 0); return;
    case kPly:                    h.add(d.ply + 29); return;
    case kDeckAtRoundStart:       h.add(d.deck_at_round_start + 31); return;
    case kPhase:                  h.add(d.phase + 37); return;
    case kResumeKind:             h.add(d.resume_kind + 41); return;
    case kPendingAction:          h.add(d.pending_action + 43); return;
    case kPendingCard1:           h.add(d.pending_card1 + 47); return;
    case kPendingCard2:           h.add(d.pending_card2 + 53); return;
    case kPendingSlot:            h.add(d.pending_slot + 59); return;
    case kPendingInd:             h.add(d.pending_ind + 61); return;
    case kPendingLink1:           h.add(d.pending_link1 + 67); return;
    case kPendingLink2:           h.add(d.pending_link2 + 71); return;
    case kPendingCoalLeft:        h.add(d.pending_coal_left + 73); return;
    case kPendingIronLeft:        h.add(d.pending_iron_left + 79); return;
    case kPendingSellCount:       h.add(d.pending_sell_count + 83); return;
    case kPendingDevelopCount:    h.add(d.pending_develop_count + 89); return;
    case kPendingShortfallPlayer: h.add(d.pending_shortfall_player + 97); return;
    case kPendingShortfallOwed:   h.add(d.pending_shortfall_owed + 101); return;
    case kPendingShortfallNext:   h.add(d.pending_shortfall_next + 103); return;
    case kCoalMarket:             h.add(d.coal_market + 107); return;
    case kIronMarket:             h.add(d.iron_market + 109); return;
    case kDistantMarketPos:       h.add(d.distant_market_pos + 113); return;
    case kDistantDiscardCount:    h.add(d.distant_discard_count + 127); return;
    case kDistantDiscards:        h.add(d.distant_discards[at(idx[0])] + 13); return;
    case kSlotOwner:              h.add(d.slot_owner[at(idx[0])] + 17); return;
    case kSlotIndustry:           h.add(d.slot_industry[at(idx[0])] + 19); return;
    case kSlotLevel:              h.add(d.slot_level[at(idx[0])] + 23); return;
    case kSlotFlipped:            h.add(d.slot_flipped[at(idx[0])] + 29); return;
    case kSlotCubes:              h.add(d.slot_cubes[at(idx[0])] + 31); return;
    case kLinkOwner:              h.add(d.link_owner[at(idx[0])] + 37); return;
    case kMoney:                  h.add(d.money[at(idx[0])] + 131); return;
    case kIncomeSpace:            h.add(d.income_space[at(idx[0])] + 137); return;
    case kVp:                     h.add(d.vp[at(idx[0])] + 139); return;
    case kLinksLeft:              h.add(d.links_left[at(idx[0])] + 149); return;
    case kHandSizeField:          h.add(d.hand_size[at(idx[0])] + 151); return;
    case kPublicDiscardCount:     h.add(d.public_discard_count[at(idx[0])] + 157); return;
    case kPublicDiscard:          h.add(d.public_discard[at(idx[0])][at(idx[1])] + 41); return;
    case kMatCounts:              h.add(d.mat_counts[at(idx[0])][at(idx[1])][at(idx[2])] + 11); return;
    case kScoreBreakdown:         h.add(d.score_breakdown[at(idx[0])][at(idx[1])] + 47); return;
    case kDeckSizeField:          h.add(d.deck_size + 163); return;
    case kUnderDeckSizeField:     h.add(d.under_deck_size + 167); return;
    case kDistantDeckSizeField:   h.add(d.distant_deck_size + 173); return;
    case kHandCards:              h.add(d.hand_cards[at(idx[0])][at(idx[1])] + 43); return;
    case kDeck:                   h.add(d.deck[at(idx[0])] + 179); return;
    case kUnderDeck:              h.add(d.under_deck[at(idx[0])] + 181); return;
    case kDistantDeck:            h.add(d.distant_deck[at(idx[0])] + 191); return;
  }
}

template <int NPlayers>
std::any BrassLancashireState<NPlayers>::read_field_slot(
    viz::FieldId fid, const std::vector<int>& idx) const {
  const auto& d = data;
  switch (fid) {
    case kEra:                    return std::any(static_cast<int>(d.era));
    case kRound:                  return std::any(static_cast<int>(d.round));
    case kTurnOrder:              return std::any(static_cast<int>(d.turn_order[at(idx[0])]));
    case kTurnIdx:                return std::any(static_cast<int>(d.turn_idx));
    case kActionsLeft:            return std::any(static_cast<int>(d.actions_left));
    case kCurrentPlayer:          return std::any(static_cast<int>(d.current_player));
    case kRoundSpent:             return std::any(static_cast<int>(d.round_spent[at(idx[0])]));
    case kGameOver:               return std::any(static_cast<bool>(d.game_over));
    case kWinner:                 return std::any(static_cast<int>(d.winner));
    case kVirtualLinkEnabled:     return std::any(static_cast<bool>(d.virtual_link_enabled));
    case kPly:                    return std::any(static_cast<int>(d.ply));
    case kDeckAtRoundStart:       return std::any(static_cast<int>(d.deck_at_round_start));
    case kPhase:                  return std::any(static_cast<int>(d.phase));
    case kResumeKind:             return std::any(static_cast<int>(d.resume_kind));
    case kPendingAction:          return std::any(static_cast<int>(d.pending_action));
    case kPendingCard1:           return std::any(static_cast<int>(d.pending_card1));
    case kPendingCard2:           return std::any(static_cast<int>(d.pending_card2));
    case kPendingSlot:            return std::any(static_cast<int>(d.pending_slot));
    case kPendingInd:             return std::any(static_cast<int>(d.pending_ind));
    case kPendingLink1:           return std::any(static_cast<int>(d.pending_link1));
    case kPendingLink2:           return std::any(static_cast<int>(d.pending_link2));
    case kPendingCoalLeft:        return std::any(static_cast<int>(d.pending_coal_left));
    case kPendingIronLeft:        return std::any(static_cast<int>(d.pending_iron_left));
    case kPendingSellCount:       return std::any(static_cast<int>(d.pending_sell_count));
    case kPendingDevelopCount:    return std::any(static_cast<int>(d.pending_develop_count));
    case kPendingShortfallPlayer: return std::any(static_cast<int>(d.pending_shortfall_player));
    case kPendingShortfallOwed:   return std::any(static_cast<int>(d.pending_shortfall_owed));
    case kPendingShortfallNext:   return std::any(static_cast<int>(d.pending_shortfall_next));
    case kCoalMarket:             return std::any(static_cast<int>(d.coal_market));
    case kIronMarket:             return std::any(static_cast<int>(d.iron_market));
    case kDistantMarketPos:       return std::any(static_cast<int>(d.distant_market_pos));
    case kDistantDiscardCount:    return std::any(static_cast<int>(d.distant_discard_count));
    case kDistantDiscards:        return std::any(static_cast<int>(d.distant_discards[at(idx[0])]));
    case kSlotOwner:              return std::any(static_cast<int>(d.slot_owner[at(idx[0])]));
    case kSlotIndustry:           return std::any(static_cast<int>(d.slot_industry[at(idx[0])]));
    case kSlotLevel:              return std::any(static_cast<int>(d.slot_level[at(idx[0])]));
    case kSlotFlipped:            return std::any(static_cast<int>(d.slot_flipped[at(idx[0])]));
    case kSlotCubes:              return std::any(static_cast<int>(d.slot_cubes[at(idx[0])]));
    case kLinkOwner:              return std::any(static_cast<int>(d.link_owner[at(idx[0])]));
    case kMoney:                  return std::any(static_cast<int>(d.money[at(idx[0])]));
    case kIncomeSpace:            return std::any(static_cast<int>(d.income_space[at(idx[0])]));
    case kVp:                     return std::any(static_cast<int>(d.vp[at(idx[0])]));
    case kLinksLeft:              return std::any(static_cast<int>(d.links_left[at(idx[0])]));
    case kHandSizeField:          return std::any(static_cast<int>(d.hand_size[at(idx[0])]));
    case kPublicDiscardCount:     return std::any(static_cast<int>(d.public_discard_count[at(idx[0])]));
    case kPublicDiscard:          return std::any(static_cast<int>(d.public_discard[at(idx[0])][at(idx[1])]));
    case kMatCounts:              return std::any(static_cast<int>(d.mat_counts[at(idx[0])][at(idx[1])][at(idx[2])]));
    case kScoreBreakdown:         return std::any(static_cast<int>(d.score_breakdown[at(idx[0])][at(idx[1])]));
    case kDeckSizeField:          return std::any(static_cast<int>(d.deck_size));
    case kUnderDeckSizeField:     return std::any(static_cast<int>(d.under_deck_size));
    case kDistantDeckSizeField:   return std::any(static_cast<int>(d.distant_deck_size));
    case kHandCards:              return std::any(static_cast<int>(d.hand_cards[at(idx[0])][at(idx[1])]));
    case kDeck:                   return std::any(static_cast<int>(d.deck[at(idx[0])]));
    case kUnderDeck:              return std::any(static_cast<int>(d.under_deck[at(idx[0])]));
    case kDistantDeck:            return std::any(static_cast<int>(d.distant_deck[at(idx[0])]));
  }
  return {};
}

template <int NPlayers>
void BrassLancashireState<NPlayers>::write_field_slot(
    viz::FieldId fid, const std::vector<int>& idx, const std::any& value) {
  auto& d = data;
  auto as_int = [&]() -> int {
    if (value.type() == typeid(int)) return std::any_cast<int>(value);
    if (value.type() == typeid(bool)) return std::any_cast<bool>(value) ? 1 : 0;
    return 0;
  };
  auto as_i8 = [&]() { return static_cast<std::int8_t>(as_int()); };
  switch (fid) {
    case kEra:                    d.era = as_i8(); return;
    case kRound:                  d.round = as_i8(); return;
    case kTurnOrder:              d.turn_order[at(idx[0])] = as_i8(); return;
    case kTurnIdx:                d.turn_idx = as_i8(); return;
    case kActionsLeft:            d.actions_left = as_i8(); return;
    case kCurrentPlayer:          d.current_player = as_i8(); return;
    case kRoundSpent:             d.round_spent[at(idx[0])] = as_int(); return;
    case kGameOver:               d.game_over = as_int() != 0; return;
    case kWinner:                 d.winner = as_i8(); return;
    case kVirtualLinkEnabled:     d.virtual_link_enabled = as_int() != 0; return;
    case kPly:                    d.ply = as_int(); return;
    case kDeckAtRoundStart:       d.deck_at_round_start = as_i8(); return;
    case kPhase:                  d.phase = as_i8(); return;
    case kResumeKind:             d.resume_kind = as_i8(); return;
    case kPendingAction:          d.pending_action = as_i8(); return;
    case kPendingCard1:           d.pending_card1 = as_i8(); return;
    case kPendingCard2:           d.pending_card2 = as_i8(); return;
    case kPendingSlot:            d.pending_slot = as_i8(); return;
    case kPendingInd:             d.pending_ind = as_i8(); return;
    case kPendingLink1:           d.pending_link1 = as_i8(); return;
    case kPendingLink2:           d.pending_link2 = as_i8(); return;
    case kPendingCoalLeft:        d.pending_coal_left = as_i8(); return;
    case kPendingIronLeft:        d.pending_iron_left = as_i8(); return;
    case kPendingSellCount:       d.pending_sell_count = as_i8(); return;
    case kPendingDevelopCount:    d.pending_develop_count = as_i8(); return;
    case kPendingShortfallPlayer: d.pending_shortfall_player = as_i8(); return;
    case kPendingShortfallOwed:   d.pending_shortfall_owed = as_int(); return;
    case kPendingShortfallNext:   d.pending_shortfall_next = as_i8(); return;
    case kCoalMarket:             d.coal_market = as_i8(); return;
    case kIronMarket:             d.iron_market = as_i8(); return;
    case kDistantMarketPos:       d.distant_market_pos = as_i8(); return;
    case kDistantDiscardCount:    d.distant_discard_count = as_i8(); return;
    case kDistantDiscards:        d.distant_discards[at(idx[0])] = as_i8(); return;
    case kSlotOwner:              d.slot_owner[at(idx[0])] = as_i8(); return;
    case kSlotIndustry:           d.slot_industry[at(idx[0])] = as_i8(); return;
    case kSlotLevel:              d.slot_level[at(idx[0])] = as_i8(); return;
    case kSlotFlipped:            d.slot_flipped[at(idx[0])] = as_i8(); return;
    case kSlotCubes:              d.slot_cubes[at(idx[0])] = as_i8(); return;
    case kLinkOwner:              d.link_owner[at(idx[0])] = as_i8(); return;
    case kMoney:                  d.money[at(idx[0])] = as_int(); return;
    case kIncomeSpace:            d.income_space[at(idx[0])] = as_i8(); return;
    case kVp:                     d.vp[at(idx[0])] = as_int(); return;
    case kLinksLeft:              d.links_left[at(idx[0])] = as_i8(); return;
    case kHandSizeField:          d.hand_size[at(idx[0])] = as_i8(); return;
    case kPublicDiscardCount:     d.public_discard_count[at(idx[0])] = as_i8(); return;
    case kPublicDiscard:          d.public_discard[at(idx[0])][at(idx[1])] = as_i8(); return;
    case kMatCounts:              d.mat_counts[at(idx[0])][at(idx[1])][at(idx[2])] = as_i8(); return;
    case kScoreBreakdown:         d.score_breakdown[at(idx[0])][at(idx[1])] = as_int(); return;
    case kDeckSizeField:          d.deck_size = as_i8(); return;
    case kUnderDeckSizeField:     d.under_deck_size = as_i8(); return;
    case kDistantDeckSizeField:   d.distant_deck_size = as_i8(); return;
    case kHandCards:              d.hand_cards[at(idx[0])][at(idx[1])] = as_i8(); return;
    case kDeck:                   d.deck[at(idx[0])] = as_i8(); return;
    case kUnderDeck:              d.under_deck[at(idx[0])] = as_i8(); return;
    case kDistantDeck:            d.distant_deck[at(idx[0])] = as_i8(); return;
  }
}

template <int NPlayers>
void BrassLancashireState<NPlayers>::mask_field_slot(
    viz::FieldId fid, const std::vector<int>& idx) {
  switch (fid) {
    case kHandCards:
      data.hand_cards[at(idx[0])][at(idx[1])] = kPlaceholderInt8;
      return;
    case kDeck:
      data.deck[at(idx[0])] = kPlaceholderInt8;
      return;
    case kUnderDeck:
      data.under_deck[at(idx[0])] = kPlaceholderInt8;
      return;
    case kDistantDeck:
      data.distant_deck[at(idx[0])] = kPlaceholderInt8;
      return;
    default:
      return;
  }
}

template <int NPlayers>
void BrassLancashireState<NPlayers>::mask_field_bulk(
    viz::FieldId fid, const viz::VizTensor& v, int perspective) {
  switch (fid) {
    case kHandCards:
      for (int p = 0; p < Cfg::kPlayers; ++p) {
        if (p != perspective) {
          data.hand_cards[at(p)].fill(kPlaceholderInt8);
        }
      }
      return;
    case kDeck:
      data.deck.fill(kPlaceholderInt8);
      return;
    case kUnderDeck:
      data.under_deck.fill(kPlaceholderInt8);
      return;
    case kDistantDeck:
      data.distant_deck.fill(kPlaceholderInt8);
      return;
    default:
      IGameState::mask_field_bulk(fid, v, perspective);
      return;
  }
}

template class BrassLancashireState<2>;
template class BrassLancashireState<3>;
template class BrassLancashireState<4>;

}  // namespace board_ai::brasslancashire
