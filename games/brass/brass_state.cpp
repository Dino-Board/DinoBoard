#include "brass_state.h"

#include <algorithm>
#include <numeric>
#include <random>
#include <stdexcept>

#include "../../engine/core/masked_state.h"
#include "../../engine/core/schema_hash.h"
#include "../../engine/core/viz_runtime.h"

namespace board_ai::brass {

namespace {

enum : viz::FieldId {
  kEra = 0,
  kRound,
  kTurnOrder,
  kTurnPos,
  kActionsLeft,
  kCurrentPlayer,
  kTerminal,
  kWinner,
  kPly,
  kPhase,
  kResumeKind,
  kPendingAction,
  kPendingCardKind,
  kPendingSlot,
  kPendingInd,
  kPendingLink,
  kPendingMslot,
  kPendingResLeft,
  kPendingIronAfterCoal,
  kPendingMerchantBeerUsed,
  kPendingSellCount,
  kPendingScoutCount,
  kPendingScoutMinKind,
  kPendingScoutKinds,
  kPendingShortfallPlayer,
  kPendingShortfallOwed,
  kPendingShortfallNext,
  kMoney,
  kSpent,
  kIncomeSpace,
  kVp,
  kLinksLeft,
  kHandCount,
  kWildLocInHand,
  kWildIndInHand,
  kMatCounts,
  kScoreCanalLink,
  kScoreCanalInd,
  kScoreRailLink,
  kScoreRailInd,
  kScoreMerchantVp,
  kScoreDebtPenalty,
  kSlotOwner,
  kSlotIndustry,
  kSlotLevel,
  kSlotFlipped,
  kSlotResources,
  kLinkOwner,
  kMerchantKind,
  kMerchantBeer,
  kCoalMarket,
  kIronMarket,
  kWildLocPool,
  kWildIndPool,
  kDeckSizeField,
  kHasFaceDownDiscard,
  kPublicDiscard,
  kHandCards,
  kDeck,
  kFaceDownDiscard,
};

inline std::size_t at(int i) { return static_cast<std::size_t>(i); }

void init_empty_data(BrassData& d) {
  d = BrassData{};
  d.slot_owner.fill(-1);
  d.slot_industry.fill(-1);
  d.slot_level.fill(0);
  d.slot_flipped.fill(0);
  d.slot_resources.fill(0);
  d.link_owner.fill(-1);
  d.merchant_kind.fill(kMerchBlank);
  d.merchant_beer.fill(0);
  d.public_discard.fill(0);
  for (int p = 0; p < kNumPlayers; ++p) {
    d.hand_cards[at(p)].fill(0);
    for (int ind = 0; ind < kNumIndustries; ++ind) {
      d.mat_counts[at(p)][at(ind)].fill(0);
      const int max_lv = kIndustryMaxLevel[at(ind)];
      for (int lv = 1; lv <= max_lv; ++lv) {
        d.mat_counts[at(p)][at(ind)][at(lv - 1)] = tile_spec(ind, lv).count;
      }
    }
  }
  d.deck.fill(-1);
  d.face_down_discard.fill(-1);
}

}  // namespace

const viz::VisibilitySchema& BrassState::schema() {
  static const viz::VisibilitySchema s = []() {
    viz::VisibilitySchema sc;
    sc.n_players = kNumPlayers;
    viz::declare_field(sc, "era", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "round", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "turn_order", viz::all_public({kNumPlayers}, kNumPlayers));
    viz::declare_field(sc, "turn_pos", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "actions_left", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "current_player", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "terminal", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "winner", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "ply", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "phase", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "resume_kind", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "pending_action", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "pending_card_kind", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "pending_slot", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "pending_ind", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "pending_link", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "pending_mslot", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "pending_res_left", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "pending_iron_after_coal", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "pending_merchant_beer_used", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "pending_sell_count", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "pending_scout_count", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "pending_scout_min_kind", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "pending_scout_kinds", viz::all_public({3}, kNumPlayers));
    viz::declare_field(sc, "pending_shortfall_player", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "pending_shortfall_owed", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "pending_shortfall_next", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "money", viz::all_public({kNumPlayers}, kNumPlayers));
    viz::declare_field(sc, "spent", viz::all_public({kNumPlayers}, kNumPlayers));
    viz::declare_field(sc, "income_space", viz::all_public({kNumPlayers}, kNumPlayers));
    viz::declare_field(sc, "vp", viz::all_public({kNumPlayers}, kNumPlayers));
    viz::declare_field(sc, "links_left", viz::all_public({kNumPlayers}, kNumPlayers));
    viz::declare_field(sc, "hand_count", viz::all_public({kNumPlayers}, kNumPlayers));
    viz::declare_field(sc, "wild_loc_in_hand", viz::all_public({kNumPlayers}, kNumPlayers));
    viz::declare_field(sc, "wild_ind_in_hand", viz::all_public({kNumPlayers}, kNumPlayers));
    viz::declare_field(sc, "mat_counts", viz::all_public({kNumPlayers, kNumIndustries, 8}, kNumPlayers));
    viz::declare_field(sc, "score_canal_link", viz::all_public({kNumPlayers}, kNumPlayers));
    viz::declare_field(sc, "score_canal_ind", viz::all_public({kNumPlayers}, kNumPlayers));
    viz::declare_field(sc, "score_rail_link", viz::all_public({kNumPlayers}, kNumPlayers));
    viz::declare_field(sc, "score_rail_ind", viz::all_public({kNumPlayers}, kNumPlayers));
    viz::declare_field(sc, "score_merchant_vp", viz::all_public({kNumPlayers}, kNumPlayers));
    viz::declare_field(sc, "score_debt_penalty", viz::all_public({kNumPlayers}, kNumPlayers));
    viz::declare_field(sc, "slot_owner", viz::all_public({kNumBoardSlots}, kNumPlayers));
    viz::declare_field(sc, "slot_industry", viz::all_public({kNumBoardSlots}, kNumPlayers));
    viz::declare_field(sc, "slot_level", viz::all_public({kNumBoardSlots}, kNumPlayers));
    viz::declare_field(sc, "slot_flipped", viz::all_public({kNumBoardSlots}, kNumPlayers));
    viz::declare_field(sc, "slot_resources", viz::all_public({kNumBoardSlots}, kNumPlayers));
    viz::declare_field(sc, "link_owner", viz::all_public({kNumLinks}, kNumPlayers));
    viz::declare_field(sc, "merchant_kind", viz::all_public({kNumMerchantSlots}, kNumPlayers));
    viz::declare_field(sc, "merchant_beer", viz::all_public({kNumMerchantSlots}, kNumPlayers));
    viz::declare_field(sc, "coal_market", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "iron_market", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "wild_loc_pool", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "wild_ind_pool", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "deck_size", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "has_face_down_discard", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "public_discard", viz::all_public({kDeckSize}, kNumPlayers));
    viz::declare_field(sc, "hand_cards", viz::owner_only_first_axis({kNumPlayers, kDeckSize}, kNumPlayers));
    viz::declare_field(sc, "deck", viz::all_hidden({kDeckSize}, kNumPlayers));
    viz::declare_field(sc, "face_down_discard", viz::all_hidden({kNumPlayers}, kNumPlayers));
    return sc;
  }();
  return s;
}

BrassState::BrassState() { reset_with_seed(0xB8A55001ULL); }

void BrassState::reset_with_seed(std::uint64_t seed) {
  IGameState::reset_step_count_base();
  std::mt19937_64 rng;
  rng.seed(seed);
  auto fy_shuffle = [&rng](auto& arr) {
    for (int i = static_cast<int>(arr.size()) - 1; i > 0; --i) {
      const int j = static_cast<int>(rng() % static_cast<std::uint64_t>(i + 1));
      std::swap(arr[at(i)], arr[at(j)]);
    }
  };
  std::array<std::int8_t, kDeckSize> deck_order{};
  for (int i = 0; i < kDeckSize; ++i) deck_order[at(i)] = static_cast<std::int8_t>(i);
  fy_shuffle(deck_order);

  std::array<std::int8_t, kNumMerchantSlots> mk{};
  for (int i = 0; i < kNumMerchantSlots; ++i) mk[at(i)] = kInitialMerchantTileMix2p[at(i)];
  fy_shuffle(mk);

  std::array<std::int8_t, kNumPlayers> order = {0, 1};
  if (rng() & 1ULL) std::swap(order[0], order[1]);

  reset_from_setup(deck_order, mk, order, rng());
}

void BrassState::reset_from_setup(const std::array<std::int8_t, kDeckSize>& deck_order,
                                  const std::array<std::int8_t, kNumMerchantSlots>& merchant_kinds,
                                  const std::array<std::int8_t, kNumPlayers>& turn_order_init,
                                  std::uint64_t reshuffle_seed) {
  IGameState::reset_step_count_base();
  init_empty_data(data);
  data.reshuffle_seed = reshuffle_seed;
  data.turn_order = turn_order_init;
  data.turn_pos = 0;
  data.current_player = data.turn_order[0];
  data.actions_left = 1;  // Canal Era Round 1: 1 action per player

  for (int i = 0; i < kNumMerchantSlots; ++i) {
    data.merchant_kind[at(i)] = merchant_kinds[at(i)];
    data.merchant_beer[at(i)] = (merchant_kinds[at(i)] != kMerchBlank) ? 1 : 0;
  }

  // Deal from the back of deck_order (matching BrassBot's deck.pop()):
  // For each player p = 0, 1: 8 cards to hand, 1 card face-down to discard pile.
  int top = kDeckSize;
  for (int p = 0; p < kNumPlayers; ++p) {
    for (int k = 0; k < kHandSize; ++k) {
      const int c = deck_order[at(--top)];
      data.hand_cards[at(p)][at(c)] = 1;
    }
    data.hand_count[at(p)] = kHandSize;
    data.face_down_discard[at(p)] = deck_order[at(--top)];
  }
  data.deck_size = static_cast<std::int8_t>(top);
  for (int i = 0; i < top; ++i) data.deck[at(i)] = deck_order[at(i)];
  data.has_face_down_discard = 1;

  viz::init_viz(*this, schema());
}

StateHash64 BrassState::state_hash() const {
  return state_hash_for_perspective(data.current_player);
}

void BrassState::hash_field_bulk(Hasher& h, viz::FieldId fid, const viz::VizTensor& v, int perspective) const {
  const auto& d = data;
  switch (fid) {
    case kMatCounts:
      for (int p = 0; p < kNumPlayers; ++p)
        for (int ind = 0; ind < kNumIndustries; ++ind)
          for (int lv = 0; lv < 8; ++lv) {
            h.add(static_cast<std::size_t>(fid));
            h.add(p);
            h.add(ind);
            h.add(lv);
            h.add(d.mat_counts[at(p)][at(ind)][at(lv)] + 11);
          }
      return;
    case kSlotOwner:
      for (int s = 0; s < kNumBoardSlots; ++s) {
        h.add(static_cast<std::size_t>(fid)); h.add(s); h.add(d.slot_owner[at(s)] + 17);
      }
      return;
    case kSlotIndustry:
      for (int s = 0; s < kNumBoardSlots; ++s) {
        h.add(static_cast<std::size_t>(fid)); h.add(s); h.add(d.slot_industry[at(s)] + 19);
      }
      return;
    case kSlotLevel:
      for (int s = 0; s < kNumBoardSlots; ++s) {
        h.add(static_cast<std::size_t>(fid)); h.add(s); h.add(d.slot_level[at(s)] + 23);
      }
      return;
    case kSlotFlipped:
      for (int s = 0; s < kNumBoardSlots; ++s) {
        h.add(static_cast<std::size_t>(fid)); h.add(s); h.add(d.slot_flipped[at(s)] + 29);
      }
      return;
    case kSlotResources:
      for (int s = 0; s < kNumBoardSlots; ++s) {
        h.add(static_cast<std::size_t>(fid)); h.add(s); h.add(d.slot_resources[at(s)] + 31);
      }
      return;
    case kLinkOwner:
      for (int l = 0; l < kNumLinks; ++l) {
        h.add(static_cast<std::size_t>(fid)); h.add(l); h.add(d.link_owner[at(l)] + 37);
      }
      return;
    case kPublicDiscard:
      for (int c = 0; c < kDeckSize; ++c) {
        h.add(static_cast<std::size_t>(fid)); h.add(c); h.add(d.public_discard[at(c)] + 41);
      }
      return;
    case kHandCards:
      for (int p = 0; p < kNumPlayers; ++p) {
        for (int c = 0; c < kDeckSize; ++c) {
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
      for (int i = 0; i < kDeckSize; ++i) {
        h.add(static_cast<std::size_t>(fid));
        h.add(i);
        h.combine(kHiddenHashSentinel);
      }
      return;
    case kFaceDownDiscard:
      for (int p = 0; p < kNumPlayers; ++p) {
        h.add(static_cast<std::size_t>(fid));
        h.add(p);
        h.combine(kHiddenHashSentinel);
      }
      return;
    default:
      IGameState::hash_field_bulk(h, fid, v, perspective);
      return;
  }
}

void BrassState::hash_field_slot(Hasher& h, viz::FieldId fid, const std::vector<int>& idx) const {
  const auto& d = data;
  switch (fid) {
    case kEra:                     h.add(d.era + 3); return;
    case kRound:                   h.add(d.round + 5); return;
    case kTurnOrder:               h.add(d.turn_order[at(idx[0])] + 7); return;
    case kTurnPos:                 h.add(d.turn_pos + 11); return;
    case kActionsLeft:             h.add(d.actions_left + 13); return;
    case kCurrentPlayer:           h.add(d.current_player + 17); return;
    case kTerminal:                h.add(d.terminal ? 1 : 0); return;
    case kWinner:                  h.add(d.winner + 19); return;
    case kPly:                     h.add(d.ply + 23); return;
    case kPhase:                   h.add(d.phase + 29); return;
    case kResumeKind:              h.add(d.resume_kind + 31); return;
    case kPendingAction:           h.add(d.pending_action + 37); return;
    case kPendingCardKind:         h.add(d.pending_card_kind + 41); return;
    case kPendingSlot:             h.add(d.pending_slot + 43); return;
    case kPendingInd:              h.add(d.pending_ind + 47); return;
    case kPendingLink:             h.add(d.pending_link + 53); return;
    case kPendingMslot:            h.add(d.pending_mslot + 59); return;
    case kPendingResLeft:          h.add(d.pending_res_left + 61); return;
    case kPendingIronAfterCoal:    h.add(d.pending_iron_after_coal + 67); return;
    case kPendingMerchantBeerUsed: h.add(d.pending_merchant_beer_used + 71); return;
    case kPendingSellCount:        h.add(d.pending_sell_count + 73); return;
    case kPendingScoutCount:       h.add(d.pending_scout_count + 79); return;
    case kPendingScoutMinKind:     h.add(d.pending_scout_min_kind + 83); return;
    case kPendingScoutKinds:       h.add(d.pending_scout_kinds[at(idx[0])] + 89); return;
    case kPendingShortfallPlayer:  h.add(d.pending_shortfall_player + 97); return;
    case kPendingShortfallOwed:    h.add(d.pending_shortfall_owed + 101); return;
    case kPendingShortfallNext:    h.add(d.pending_shortfall_next + 103); return;
    case kMoney:                   h.add(d.money[at(idx[0])] + 107); return;
    case kSpent:                   h.add(d.spent[at(idx[0])] + 109); return;
    case kIncomeSpace:             h.add(d.income_space[at(idx[0])] + 113); return;
    case kVp:                      h.add(d.vp[at(idx[0])] + 127); return;
    case kLinksLeft:               h.add(d.links_left[at(idx[0])] + 131); return;
    case kHandCount:               h.add(d.hand_count[at(idx[0])] + 137); return;
    case kWildLocInHand:           h.add(d.wild_loc_in_hand[at(idx[0])] + 139); return;
    case kWildIndInHand:           h.add(d.wild_ind_in_hand[at(idx[0])] + 149); return;
    case kMatCounts:               h.add(d.mat_counts[at(idx[0])][at(idx[1])][at(idx[2])] + 11); return;
    case kScoreCanalLink:          h.add(d.score_canal_link[at(idx[0])] + 151); return;
    case kScoreCanalInd:           h.add(d.score_canal_ind[at(idx[0])] + 157); return;
    case kScoreRailLink:           h.add(d.score_rail_link[at(idx[0])] + 163); return;
    case kScoreRailInd:            h.add(d.score_rail_ind[at(idx[0])] + 167); return;
    case kScoreMerchantVp:         h.add(d.score_merchant_vp[at(idx[0])] + 173); return;
    case kScoreDebtPenalty:        h.add(d.score_debt_penalty[at(idx[0])] + 179); return;
    case kSlotOwner:               h.add(d.slot_owner[at(idx[0])] + 17); return;
    case kSlotIndustry:            h.add(d.slot_industry[at(idx[0])] + 19); return;
    case kSlotLevel:               h.add(d.slot_level[at(idx[0])] + 23); return;
    case kSlotFlipped:             h.add(d.slot_flipped[at(idx[0])] + 29); return;
    case kSlotResources:           h.add(d.slot_resources[at(idx[0])] + 31); return;
    case kLinkOwner:               h.add(d.link_owner[at(idx[0])] + 37); return;
    case kMerchantKind:            h.add(d.merchant_kind[at(idx[0])] + 181); return;
    case kMerchantBeer:            h.add(d.merchant_beer[at(idx[0])] + 191); return;
    case kCoalMarket:              h.add(d.coal_market + 193); return;
    case kIronMarket:              h.add(d.iron_market + 197); return;
    case kWildLocPool:             h.add(d.wild_loc_pool + 199); return;
    case kWildIndPool:             h.add(d.wild_ind_pool + 211); return;
    case kDeckSizeField:           h.add(d.deck_size + 223); return;
    case kHasFaceDownDiscard:      h.add(d.has_face_down_discard + 227); return;
    case kPublicDiscard:           h.add(d.public_discard[at(idx[0])] + 41); return;
    case kHandCards:               h.add(d.hand_cards[at(idx[0])][at(idx[1])] + 43); return;
    case kDeck:                    h.add(d.deck[at(idx[0])] + 229); return;
    case kFaceDownDiscard:         h.add(d.face_down_discard[at(idx[0])] + 233); return;
  }
}

std::any BrassState::read_field_slot(viz::FieldId fid, const std::vector<int>& idx) const {
  const auto& d = data;
  switch (fid) {
    case kEra:                     return std::any(static_cast<int>(d.era));
    case kRound:                   return std::any(static_cast<int>(d.round));
    case kTurnOrder:               return std::any(static_cast<int>(d.turn_order[at(idx[0])]));
    case kTurnPos:                 return std::any(static_cast<int>(d.turn_pos));
    case kActionsLeft:             return std::any(static_cast<int>(d.actions_left));
    case kCurrentPlayer:           return std::any(static_cast<int>(d.current_player));
    case kTerminal:                return std::any(static_cast<bool>(d.terminal));
    case kWinner:                  return std::any(static_cast<int>(d.winner));
    case kPly:                     return std::any(static_cast<int>(d.ply));
    case kPhase:                   return std::any(static_cast<int>(d.phase));
    case kResumeKind:              return std::any(static_cast<int>(d.resume_kind));
    case kPendingAction:           return std::any(static_cast<int>(d.pending_action));
    case kPendingCardKind:         return std::any(static_cast<int>(d.pending_card_kind));
    case kPendingSlot:             return std::any(static_cast<int>(d.pending_slot));
    case kPendingInd:              return std::any(static_cast<int>(d.pending_ind));
    case kPendingLink:             return std::any(static_cast<int>(d.pending_link));
    case kPendingMslot:            return std::any(static_cast<int>(d.pending_mslot));
    case kPendingResLeft:          return std::any(static_cast<int>(d.pending_res_left));
    case kPendingIronAfterCoal:    return std::any(static_cast<int>(d.pending_iron_after_coal));
    case kPendingMerchantBeerUsed: return std::any(static_cast<int>(d.pending_merchant_beer_used));
    case kPendingSellCount:        return std::any(static_cast<int>(d.pending_sell_count));
    case kPendingScoutCount:       return std::any(static_cast<int>(d.pending_scout_count));
    case kPendingScoutMinKind:     return std::any(static_cast<int>(d.pending_scout_min_kind));
    case kPendingScoutKinds:       return std::any(static_cast<int>(d.pending_scout_kinds[at(idx[0])]));
    case kPendingShortfallPlayer:  return std::any(static_cast<int>(d.pending_shortfall_player));
    case kPendingShortfallOwed:    return std::any(static_cast<int>(d.pending_shortfall_owed));
    case kPendingShortfallNext:    return std::any(static_cast<int>(d.pending_shortfall_next));
    case kMoney:                   return std::any(static_cast<int>(d.money[at(idx[0])]));
    case kSpent:                   return std::any(static_cast<int>(d.spent[at(idx[0])]));
    case kIncomeSpace:             return std::any(static_cast<int>(d.income_space[at(idx[0])]));
    case kVp:                      return std::any(static_cast<int>(d.vp[at(idx[0])]));
    case kLinksLeft:               return std::any(static_cast<int>(d.links_left[at(idx[0])]));
    case kHandCount:               return std::any(static_cast<int>(d.hand_count[at(idx[0])]));
    case kWildLocInHand:           return std::any(static_cast<int>(d.wild_loc_in_hand[at(idx[0])]));
    case kWildIndInHand:           return std::any(static_cast<int>(d.wild_ind_in_hand[at(idx[0])]));
    case kMatCounts:               return std::any(static_cast<int>(d.mat_counts[at(idx[0])][at(idx[1])][at(idx[2])]));
    case kScoreCanalLink:          return std::any(static_cast<int>(d.score_canal_link[at(idx[0])]));
    case kScoreCanalInd:           return std::any(static_cast<int>(d.score_canal_ind[at(idx[0])]));
    case kScoreRailLink:           return std::any(static_cast<int>(d.score_rail_link[at(idx[0])]));
    case kScoreRailInd:            return std::any(static_cast<int>(d.score_rail_ind[at(idx[0])]));
    case kScoreMerchantVp:         return std::any(static_cast<int>(d.score_merchant_vp[at(idx[0])]));
    case kScoreDebtPenalty:        return std::any(static_cast<int>(d.score_debt_penalty[at(idx[0])]));
    case kSlotOwner:               return std::any(static_cast<int>(d.slot_owner[at(idx[0])]));
    case kSlotIndustry:            return std::any(static_cast<int>(d.slot_industry[at(idx[0])]));
    case kSlotLevel:               return std::any(static_cast<int>(d.slot_level[at(idx[0])]));
    case kSlotFlipped:             return std::any(static_cast<int>(d.slot_flipped[at(idx[0])]));
    case kSlotResources:           return std::any(static_cast<int>(d.slot_resources[at(idx[0])]));
    case kLinkOwner:               return std::any(static_cast<int>(d.link_owner[at(idx[0])]));
    case kMerchantKind:            return std::any(static_cast<int>(d.merchant_kind[at(idx[0])]));
    case kMerchantBeer:            return std::any(static_cast<int>(d.merchant_beer[at(idx[0])]));
    case kCoalMarket:              return std::any(static_cast<int>(d.coal_market));
    case kIronMarket:              return std::any(static_cast<int>(d.iron_market));
    case kWildLocPool:             return std::any(static_cast<int>(d.wild_loc_pool));
    case kWildIndPool:             return std::any(static_cast<int>(d.wild_ind_pool));
    case kDeckSizeField:           return std::any(static_cast<int>(d.deck_size));
    case kHasFaceDownDiscard:      return std::any(static_cast<int>(d.has_face_down_discard));
    case kPublicDiscard:           return std::any(static_cast<int>(d.public_discard[at(idx[0])]));
    case kHandCards:               return std::any(static_cast<int>(d.hand_cards[at(idx[0])][at(idx[1])]));
    case kDeck:                    return std::any(static_cast<int>(d.deck[at(idx[0])]));
    case kFaceDownDiscard:         return std::any(static_cast<int>(d.face_down_discard[at(idx[0])]));
  }
  return {};
}

void BrassState::write_field_slot(viz::FieldId fid, const std::vector<int>& idx, const std::any& value) {
  auto& d = data;
  auto as_int = [&]() -> int {
    if (value.type() == typeid(int)) return std::any_cast<int>(value);
    if (value.type() == typeid(bool)) return std::any_cast<bool>(value) ? 1 : 0;
    return 0;
  };
  auto as_i8 = [&]() { return static_cast<std::int8_t>(as_int()); };
  switch (fid) {
    case kEra:                     d.era = as_i8(); return;
    case kRound:                   d.round = as_i8(); return;
    case kTurnOrder:               d.turn_order[at(idx[0])] = as_i8(); return;
    case kTurnPos:                 d.turn_pos = as_i8(); return;
    case kActionsLeft:             d.actions_left = as_i8(); return;
    case kCurrentPlayer:           d.current_player = as_i8(); return;
    case kTerminal:                d.terminal = as_int() != 0; return;
    case kWinner:                  d.winner = as_i8(); return;
    case kPly:                     d.ply = as_int(); return;
    case kPhase:                   d.phase = as_i8(); return;
    case kResumeKind:              d.resume_kind = as_i8(); return;
    case kPendingAction:           d.pending_action = as_i8(); return;
    case kPendingCardKind:         d.pending_card_kind = as_i8(); return;
    case kPendingSlot:             d.pending_slot = as_i8(); return;
    case kPendingInd:              d.pending_ind = as_i8(); return;
    case kPendingLink:             d.pending_link = as_i8(); return;
    case kPendingMslot:            d.pending_mslot = as_i8(); return;
    case kPendingResLeft:          d.pending_res_left = as_i8(); return;
    case kPendingIronAfterCoal:    d.pending_iron_after_coal = as_i8(); return;
    case kPendingMerchantBeerUsed: d.pending_merchant_beer_used = as_i8(); return;
    case kPendingSellCount:        d.pending_sell_count = as_i8(); return;
    case kPendingScoutCount:       d.pending_scout_count = as_i8(); return;
    case kPendingScoutMinKind:     d.pending_scout_min_kind = as_i8(); return;
    case kPendingScoutKinds:       d.pending_scout_kinds[at(idx[0])] = as_i8(); return;
    case kPendingShortfallPlayer:  d.pending_shortfall_player = as_i8(); return;
    case kPendingShortfallOwed:    d.pending_shortfall_owed = as_i8(); return;
    case kPendingShortfallNext:    d.pending_shortfall_next = as_i8(); return;
    case kMoney:                   d.money[at(idx[0])] = as_int(); return;
    case kSpent:                   d.spent[at(idx[0])] = as_int(); return;
    case kIncomeSpace:             d.income_space[at(idx[0])] = as_i8(); return;
    case kVp:                      d.vp[at(idx[0])] = as_int(); return;
    case kLinksLeft:               d.links_left[at(idx[0])] = as_i8(); return;
    case kHandCount:               d.hand_count[at(idx[0])] = as_i8(); return;
    case kWildLocInHand:           d.wild_loc_in_hand[at(idx[0])] = as_i8(); return;
    case kWildIndInHand:           d.wild_ind_in_hand[at(idx[0])] = as_i8(); return;
    case kMatCounts:               d.mat_counts[at(idx[0])][at(idx[1])][at(idx[2])] = as_i8(); return;
    case kScoreCanalLink:          d.score_canal_link[at(idx[0])] = as_int(); return;
    case kScoreCanalInd:           d.score_canal_ind[at(idx[0])] = as_int(); return;
    case kScoreRailLink:           d.score_rail_link[at(idx[0])] = as_int(); return;
    case kScoreRailInd:            d.score_rail_ind[at(idx[0])] = as_int(); return;
    case kScoreMerchantVp:         d.score_merchant_vp[at(idx[0])] = as_int(); return;
    case kScoreDebtPenalty:        d.score_debt_penalty[at(idx[0])] = as_int(); return;
    case kSlotOwner:               d.slot_owner[at(idx[0])] = as_i8(); return;
    case kSlotIndustry:            d.slot_industry[at(idx[0])] = as_i8(); return;
    case kSlotLevel:               d.slot_level[at(idx[0])] = as_i8(); return;
    case kSlotFlipped:             d.slot_flipped[at(idx[0])] = as_i8(); return;
    case kSlotResources:           d.slot_resources[at(idx[0])] = as_i8(); return;
    case kLinkOwner:               d.link_owner[at(idx[0])] = as_i8(); return;
    case kMerchantKind:            d.merchant_kind[at(idx[0])] = as_i8(); return;
    case kMerchantBeer:            d.merchant_beer[at(idx[0])] = as_i8(); return;
    case kCoalMarket:              d.coal_market = as_i8(); return;
    case kIronMarket:              d.iron_market = as_i8(); return;
    case kWildLocPool:             d.wild_loc_pool = as_i8(); return;
    case kWildIndPool:             d.wild_ind_pool = as_i8(); return;
    case kDeckSizeField:           d.deck_size = as_i8(); return;
    case kHasFaceDownDiscard:      d.has_face_down_discard = as_i8(); return;
    case kPublicDiscard:           d.public_discard[at(idx[0])] = as_i8(); return;
    case kHandCards:               d.hand_cards[at(idx[0])][at(idx[1])] = as_i8(); return;
    case kDeck:                    d.deck[at(idx[0])] = as_i8(); return;
    case kFaceDownDiscard:         d.face_down_discard[at(idx[0])] = as_i8(); return;
  }
}

void BrassState::mask_field_slot(viz::FieldId fid, const std::vector<int>& idx) {
  switch (fid) {
    case kHandCards:
      data.hand_cards[at(idx[0])][at(idx[1])] = kPlaceholderInt8;
      return;
    case kDeck:
      data.deck[at(idx[0])] = kPlaceholderInt8;
      return;
    case kFaceDownDiscard:
      data.face_down_discard[at(idx[0])] = kPlaceholderInt8;
      return;
    default:
      return;
  }
}

}  // namespace board_ai::brass
