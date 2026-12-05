#pragma once

#include <any>
#include <array>
#include <cstdint>
#include <random>
#include <vector>

#include "../../engine/core/game_interfaces.h"
#include "../../engine/core/visibility_schema.h"
#include "brass_data.h"

namespace board_ai::brass {

// Multi-step atomic decision phase within a single Brass action (or end-of-round shortfall).
enum Phase : std::int8_t {
  kPhaseChooseAction = 0,       // Pick top-level action: Build/Network/Develop/Sell/Loan/Scout/Pass
  kPhaseBuildPickCard = 1,      // Pick card kind (0..19) for Build
  kPhaseBuildPickSlot = 2,      // Pick board slot (0..48) for Build
  kPhaseBuildPickIndustry = 3,  // Pick industry (0..5) on a dual-industry empty slot
  kPhaseNetworkPickLink1 = 4,   // Pick 1st link (0..38)
  kPhaseNetworkPickLink2 = 5,   // Pick 2nd rail link (0..38) or Done (127)
  kPhaseDevelopPick1 = 6,       // Pick 1st industry (0..5) to develop
  kPhaseDevelopPick2 = 7,       // Pick 2nd industry (0..5) to develop or Done (127)
  kPhaseSellPickTile = 8,       // Pick sellable tile slot (0..48) [or Done (127) if >=1 sold]
  kPhaseSellPickMerchant = 9,   // Pick merchant slot (0..4) for selected sellable tile
  kPhaseScoutPickCard = 10,     // Pick 3 cards (non-decreasing kind) for Scout
  kPhaseDiscardFuelCard = 11,   // Pick fuel card kind (0..19) to discard for Network/Dev/Sell/Loan/Pass
  kPhasePickCoalSource = 12,    // Break tie among equidistant coal mines (pick board slot)
  kPhasePickIronSource = 13,    // Choose among multiple unflipped iron works (pick board slot)
  kPhasePickBeerSource = 14,    // Choose beer source (merchant beer 126 or brewery board slot)
  kPhaseMerchantFreeDev = 15,   // Gloucester merchant beer bonus: choose 1 industry to develop for free
  kPhaseShortfallSell = 16,     // Negative income shortfall: choose own tile (cost >= 2) to sell for half cost
};

// Context tag for sub-phases (Coal / Iron / Beer sourcing) so the state machine knows where to resume.
enum ResumeKind : std::int8_t {
  kResumeNone = 0,
  kResumeBuild = 1,
  kResumeNetworkLink1 = 2,
  kResumeNetworkLink2 = 3,
  kResumeDevelop1 = 4,
  kResumeDevelop2 = 5,
  kResumeSellTile = 6,
};

struct BrassData {
  // Core public game flow
  std::int8_t era = kEraCanal;
  std::int8_t round = 1;                // 1..10
  std::array<std::int8_t, kNumPlayers> turn_order = {0, 1};
  std::int8_t turn_pos = 0;             // 0..1 index into turn_order
  std::int8_t actions_left = 1;         // 1 in Canal R1, else 2 (capped by hand size)
  std::int8_t current_player = 0;       // actor for current atomic decision (may differ during Shortfall)
  bool terminal = false;
  std::int8_t winner = -1;
  int ply = 0;

  // Multi-step atomic action state (all public)
  std::int8_t phase = kPhaseChooseAction;
  std::int8_t resume_kind = kResumeNone;
  std::int8_t pending_action = -1;       // 0..6 top-level action in progress
  std::int8_t pending_card_kind = -1;    // chosen card kind (Build)
  std::int8_t pending_slot = -1;         // chosen board slot (Build or Sell tile)
  std::int8_t pending_ind = -1;          // chosen industry (Build / Develop)
  std::int8_t pending_link = -1;         // chosen link (Network link 1 or 2)
  std::int8_t pending_mslot = -1;        // chosen merchant slot (Sell)
  std::int8_t pending_res_left = 0;      // remaining coal / iron / beer units to source
  std::int8_t pending_iron_after_coal = 0;  // for Build requiring both coal and iron
  std::int8_t pending_merchant_beer_used = 0;  // whether merchant beer already spent on current tile sale
  std::int8_t pending_sell_count = 0;    // tiles sold so far in current Sell action
  std::int8_t pending_scout_count = 0;   // 0..2 cards picked so far in Scout
  std::int8_t pending_scout_min_kind = 0;  // canonical non-decreasing kind bound for Scout
  std::array<std::int8_t, 3> pending_scout_kinds = {-1, -1, -1};
  std::int8_t pending_shortfall_player = -1;  // player index currently paying shortfall
  std::int8_t pending_shortfall_owed = 0;     // remaining pounds owed
  std::int8_t pending_shortfall_next = 0;     // next player index to process income for (0..2)

  // Public per-player state
  std::array<int, kNumPlayers> money = {kInitialMoney, kInitialMoney};
  std::array<int, kNumPlayers> spent = {0, 0};
  std::array<std::int8_t, kNumPlayers> income_space = {kInitialIncomeSpace, kInitialIncomeSpace};
  std::array<int, kNumPlayers> vp = {0, 0};
  std::array<std::int8_t, kNumPlayers> links_left = {kLinksPerPlayer, kLinksPerPlayer};
  std::array<std::int8_t, kNumPlayers> hand_count = {0, 0};        // total cards in hand (incl. wilds)
  std::array<std::int8_t, kNumPlayers> wild_loc_in_hand = {0, 0};  // 0 or 1 (public via Scout!)
  std::array<std::int8_t, kNumPlayers> wild_ind_in_hand = {0, 0};  // 0 or 1 (public via Scout!)
  std::array<std::array<std::array<std::int8_t, 8>, kNumIndustries>, kNumPlayers> mat_counts{};

  // Score breakdown (public, for score_breakdown_head & diagnostics)
  std::array<int, kNumPlayers> score_canal_link = {0, 0};
  std::array<int, kNumPlayers> score_canal_ind = {0, 0};
  std::array<int, kNumPlayers> score_rail_link = {0, 0};
  std::array<int, kNumPlayers> score_rail_ind = {0, 0};
  std::array<int, kNumPlayers> score_merchant_vp = {0, 0};
  std::array<int, kNumPlayers> score_debt_penalty = {0, 0};

  // Public board state
  std::array<std::int8_t, kNumBoardSlots> slot_owner{};      // -1 = empty, 0/1 = player
  std::array<std::int8_t, kNumBoardSlots> slot_industry{};   // -1 = empty, 0..5
  std::array<std::int8_t, kNumBoardSlots> slot_level{};      // 0 = empty, 1..8
  std::array<std::int8_t, kNumBoardSlots> slot_flipped{};    // 0/1
  std::array<std::int8_t, kNumBoardSlots> slot_resources{};  // 0..6 cubes/barrels
  std::array<std::int8_t, kNumLinks> link_owner{};           // -1 = empty, 0/1 = player
  std::array<std::int8_t, kNumMerchantSlots> merchant_kind{};  // MerchantTileKind
  std::array<std::int8_t, kNumMerchantSlots> merchant_beer{};  // 0 or 1
  std::int8_t coal_market = kCoalMarketInit;
  std::int8_t iron_market = kIronMarketInit;
  std::int8_t wild_loc_pool = kWildPoolInit;
  std::int8_t wild_ind_pool = kWildPoolInit;
  std::int8_t deck_size = 0;
  std::int8_t has_face_down_discard = 1;  // 1 during Canal Era (2 hidden initial discards), 0 during Rail Era

  // Public face-up discard pile: 1 if physical card id c (0..39) has been publicly discarded this era.
  std::array<std::int8_t, kDeckSize> public_discard{};

  // Owner-only private hands: hand_cards[p][c] = 1 iff player p holds physical card c (0..39).
  std::array<std::array<std::int8_t, kDeckSize>, kNumPlayers> hand_cards{};

  // All-hidden fields: remaining deck order (deck[0..deck_size-1], top is deck[deck_size-1]) and
  // Canal-era face-down initial discard card ids (-1 in Rail Era).
  std::array<std::int8_t, kDeckSize> deck{};
  std::array<std::int8_t, kNumPlayers> face_down_discard = {-1, -1};

  // Hidden RNG state for Canal -> Rail reshuffle (not exposed in perspective hash or features).
  std::uint64_t reshuffle_seed = 0;

  // Helpers
  int lowest_level(int p, int ind) const {
    const int max_lv = kIndustryMaxLevel[static_cast<std::size_t>(ind)];
    for (int lv = 1; lv <= max_lv; ++lv) {
      if (mat_counts[static_cast<std::size_t>(p)][static_cast<std::size_t>(ind)][static_cast<std::size_t>(lv - 1)] > 0) {
        return lv;
      }
    }
    return 0;  // 0 = none remaining
  }

  int count_card_kind_in_hand(int p, int kind) const {
    if (kind == kCardKindWildLoc) return wild_loc_in_hand[static_cast<std::size_t>(p)];
    if (kind == kCardKindWildInd) return wild_ind_in_hand[static_cast<std::size_t>(p)];
    const auto& spec = kCardKindSpecs[static_cast<std::size_t>(kind)];
    int cnt = 0;
    for (int i = 0; i < spec.deck_count; ++i) {
      if (hand_cards[static_cast<std::size_t>(p)][static_cast<std::size_t>(spec.first_card_id + i)] == 1) ++cnt;
    }
    return cnt;
  }

  bool has_wild_in_hand(int p) const {
    return wild_loc_in_hand[static_cast<std::size_t>(p)] > 0 || wild_ind_in_hand[static_cast<std::size_t>(p)] > 0;
  }

  int non_wild_hand_count(int p) const {
    return hand_count[static_cast<std::size_t>(p)] -
           wild_loc_in_hand[static_cast<std::size_t>(p)] -
           wild_ind_in_hand[static_cast<std::size_t>(p)];
  }
};

struct BrassState final : public CloneableState<BrassState> {
  BrassData data;
  std::vector<BrassData> undo_stack_;

  BrassState();

  static const viz::VisibilitySchema& schema();

  void reset_with_seed(std::uint64_t seed) override;

  // Deterministic setup injection (used by differential testing against BrassBot).
  // deck_order: 40 physical card ids (popped from back, matching BrassBot deck.pop()).
  // merchant_kinds: 5 MerchantTileKind values for Shrewsbury0, Gloucester0..1, Oxford0..1.
  // turn_order_init: {first_player, second_player}.
  void reset_from_setup(const std::array<std::int8_t, kDeckSize>& deck_order,
                        const std::array<std::int8_t, kNumMerchantSlots>& merchant_kinds,
                        const std::array<std::int8_t, kNumPlayers>& turn_order_init,
                        std::uint64_t reshuffle_seed);

  StateHash64 state_hash() const override;
  void hash_field_slot(Hasher& h, viz::FieldId fid, const std::vector<int>& idx) const override;
  void hash_field_bulk(Hasher& h, viz::FieldId fid, const viz::VizTensor& v, int perspective) const override;
  void mask_field_slot(viz::FieldId fid, const std::vector<int>& idx) override;
  std::any read_field_slot(viz::FieldId fid, const std::vector<int>& idx) const override;
  void write_field_slot(viz::FieldId fid, const std::vector<int>& idx, const std::any& value) override;
  const viz::VisibilitySchema& schema_ref() const override { return schema(); }

  int current_player() const override { return data.current_player; }
  bool is_terminal() const override { return data.terminal; }
  int num_players() const override { return kNumPlayers; }
  int winner() const override { return data.winner; }

  std::vector<int> winners() const override {
    if (!data.terminal) return {};
    if (data.winner >= 0) return {data.winner};
    // Exact tie on VP, income, and money -> shared win
    return {0, 1};
  }
  std::vector<int> losers() const override {
    if (!data.terminal || data.winner < 0) return {};
    return {1 - data.winner};
  }
};

}  // namespace board_ai::brass
