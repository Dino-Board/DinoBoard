#pragma once

#include <any>
#include <array>
#include <cstdint>
#include <tuple>
#include <vector>

#include "../../engine/core/game_interfaces.h"
#include "../../engine/core/visibility_schema.h"
#include "brasslancashire_data.h"

namespace board_ai::brasslancashire {

// Multi-step atomic decision phases within a Brass: Lancashire action (or end-of-round shortfall).
enum Phase : std::int8_t {
  kPhaseChooseAction = 0,         // Top-level macro action: Build/DoubleBuild/Network/Develop/Sell/Loan/Pass
  kPhaseBuildPickCard = 1,        // Single-card Build: pick card_type (0..23)
  kPhaseDoubleBuildPickCard1 = 2, // DoubleBuild: pick 1st card_type (0..23)
  kPhaseDoubleBuildPickCard2 = 3, // DoubleBuild: pick 2nd card_type (0..23)
  kPhaseBuildPickSlot = 4,        // Build or DoubleBuild: pick board slot (0..42)
  kPhaseBuildPickIndustry = 5,    // Build or DoubleBuild: pick industry (0..4) on multi-industry slot
  kPhaseDiscardFuelCard = 6,      // Pick fuel card_type (0..23) for Network/Develop/Sell/Loan/Pass
  kPhaseNetworkPickLink1 = 7,     // Pick 1st canal or rail link (0..35)
  kPhaseNetworkPickLink2 = 8,     // Pick 2nd rail link (0..35) or FinishSubAction (10)
  kPhaseDevelopPick1 = 9,         // Pick 1st industry (0..4) to develop
  kPhaseDevelopPick2 = 10,        // Pick 2nd industry (0..4) to develop or FinishSubAction (10)
  kPhaseSellPickMill = 11,        // Pick own unflipped cotton mill slot (0..42) or FinishSubAction (10)
  kPhaseSellPickTarget = 12,      // Pick unflipped Port slot (0..42) or SellToDistantMarket (9)
  kPhasePickCoalSource = 13,      // Break tie among equidistant coal mines (pick board slot 0..42)
  kPhasePickIronSource = 14,      // Choose among multiple unflipped iron works (pick board slot 0..42)
  kPhaseShortfallSell = 15,       // Negative income shortfall: sell own tile (0..42) for floor(cost/2)
};

// Context tag for resource-sourcing sub-phases so the state machine knows where to resume.
enum ResumeKind : std::int8_t {
  kResumeNone = 0,
  kResumeBuild = 1,
  kResumeNetworkLink1 = 2,
  kResumeNetworkLink2 = 3,
  kResumeDevelop1 = 4,
  kResumeDevelop2 = 5,
};

// Score breakdown categories (5 per player).
enum ScoreCategory : std::int8_t {
  kScoreCanalLink = 0,
  kScoreCanalInd = 1,
  kScoreRailLink = 2,
  kScoreRailInd = 3,
  kScoreMoneyMinusShortfall = 4,
  kNumScoreCategories = 5,
};

template <int NPlayers>
struct BrassLancashireData {
  using Cfg = BrassLancashireConfig<NPlayers>;
  static constexpr int kMaxPlayerDiscards = 2 * Cfg::kRoundsPerEra;

  // Core public game flow
  std::int8_t era = kEraCanal;
  std::int8_t round = 1;                  // 1..Cfg::kRoundsPerEra
  std::array<std::int8_t, Cfg::kPlayers> turn_order{};
  std::int8_t turn_idx = 0;               // 0..NPlayers-1 index into turn_order
  std::int8_t actions_left = 1;           // 1 in Canal R1, else 2
  std::int8_t current_player = 0;         // actor for current atomic decision (may differ during Shortfall)
  std::array<int, Cfg::kPlayers> round_spent{};
  bool game_over = false;
  std::int8_t winner = -1;                // -1 if ongoing or exact tie
  bool virtual_link_enabled = false;      // Classic Birkenhead-Liverpool virtual link variant toggle
  int ply = 0;
  std::int8_t deck_at_round_start = 0;    // Rail loans allowed while >= 2*NPlayers

  // Multi-step atomic action staging context (all public; cards are publicly discarded on selection)
  std::int8_t phase = kPhaseChooseAction;
  std::int8_t resume_kind = kResumeNone;
  std::int8_t pending_action = -1;        // top-level macro action in progress
  std::int8_t pending_card1 = -1;         // chosen card_type (0..23)
  std::int8_t pending_card2 = -1;         // chosen 2nd card_type (0..23) for DoubleBuild
  std::int8_t pending_slot = -1;          // chosen board slot (0..42)
  std::int8_t pending_ind = -1;           // chosen industry (0..4)
  std::int8_t pending_link1 = -1;         // chosen 1st link (0..35)
  std::int8_t pending_link2 = -1;         // chosen 2nd rail link (0..35)
  std::int8_t pending_coal_left = 0;      // remaining coal cubes to source
  std::int8_t pending_iron_left = 0;      // remaining iron cubes to source
  std::int8_t pending_sell_count = 0;     // mills sold so far in current Sell action
  std::int8_t pending_develop_count = 0;  // tiles developed so far (0 or 1)
  std::int8_t pending_shortfall_player = -1;
  int pending_shortfall_owed = 0;
  std::int8_t pending_shortfall_next = 0;

  // Markets (public)
  std::int8_t coal_market = kCoalMarketInit;
  std::int8_t iron_market = kIronMarketInit;
  std::int8_t distant_market_pos = 0;     // 0..8 (8 = X closed)
  std::int8_t distant_discard_count = 0;
  std::array<std::int8_t, Cfg::kNumDcmTiles> distant_discards{};

  // Board state (public)
  std::array<std::int8_t, kNumBoardSlots> slot_owner{};      // -1 = empty, 0..NPlayers-1
  std::array<std::int8_t, kNumBoardSlots> slot_industry{};   // -1 = empty, 0..4
  std::array<std::int8_t, kNumBoardSlots> slot_level{};      // 0 = empty, 1..4
  std::array<std::int8_t, kNumBoardSlots> slot_flipped{};    // 0/1
  std::array<std::int8_t, kNumBoardSlots> slot_cubes{};      // 0..6 cubes
  std::array<std::int8_t, kNumLinks> link_owner{};           // -1 = empty, 0..NPlayers-1

  // Per-player public panels
  std::array<int, Cfg::kPlayers> money{};
  std::array<std::int8_t, Cfg::kPlayers> income_space{};
  std::array<int, Cfg::kPlayers> vp{};
  std::array<std::int8_t, Cfg::kPlayers> links_left{};
  std::array<std::int8_t, Cfg::kPlayers> hand_size{};
  std::array<std::int8_t, Cfg::kPlayers> public_discard_count{};
  std::array<std::array<std::int8_t, kMaxPlayerDiscards>, Cfg::kPlayers> public_discard{};
  std::array<std::array<std::array<std::int8_t, kNumTileLevelSlots>, kNumIndustries>, Cfg::kPlayers> mat_counts{};
  std::array<std::array<int, kNumScoreCategories>, Cfg::kPlayers> score_breakdown{};

  // Public counts for hidden piles (independent public schema fields)
  std::int8_t deck_size = 0;
  std::int8_t under_deck_size = 0;
  std::int8_t distant_deck_size = 0;

  // Owner-only private hands: hand_cards[p][c] = 1 iff player p holds physical card c (0..kDeckSize-1).
  std::array<std::array<std::int8_t, Cfg::kDeckSize>, Cfg::kPlayers> hand_cards{};

  // All-hidden piles
  std::array<std::int8_t, Cfg::kDeckSize> deck{};
  std::array<std::int8_t, Cfg::kRailRothschildCount> under_deck{};
  std::array<std::int8_t, Cfg::kNumDcmTiles> distant_deck{};

  // Hidden RNG seed for Canal -> Rail reshuffle (outside schema; excluded from perspective hash).
  std::uint64_t reshuffle_seed = 0;

  // Helpers
  int lowest_level(int p, int ind) const {
    const int min_lv = kIndustryMinLevel[static_cast<std::size_t>(ind)];
    const int max_lv = kIndustryMaxLevel[static_cast<std::size_t>(ind)];
    for (int lv = min_lv; lv <= max_lv; ++lv) {
      if (mat_counts[static_cast<std::size_t>(p)][static_cast<std::size_t>(ind)][static_cast<std::size_t>(lv)] > 0) {
        return lv;
      }
    }
    return -1;
  }

  int total_mat_tiles_for_ind(int p, int ind) const {
    int sum = 0;
    for (int lv = 0; lv < kNumTileLevelSlots; ++lv) {
      sum += mat_counts[static_cast<std::size_t>(p)][static_cast<std::size_t>(ind)][static_cast<std::size_t>(lv)];
    }
    return sum;
  }

  int count_card_type_in_hand(int p, int card_type) const {
    const int cnt = kCardTypeCounts<NPlayers>[static_cast<std::size_t>(card_type)];
    const int first = kCardTypeFirstId<NPlayers>[static_cast<std::size_t>(card_type)];
    if (cnt <= 0 || first < 0) return 0;
    int held = 0;
    for (int i = 0; i < cnt; ++i) {
      if (hand_cards[static_cast<std::size_t>(p)][static_cast<std::size_t>(first + i)] == 1) ++held;
    }
    return held;
  }

  int find_card_id_in_hand(int p, int card_type) const {
    const int cnt = kCardTypeCounts<NPlayers>[static_cast<std::size_t>(card_type)];
    const int first = kCardTypeFirstId<NPlayers>[static_cast<std::size_t>(card_type)];
    if (cnt <= 0 || first < 0) return -1;
    for (int i = 0; i < cnt; ++i) {
      const int cid = first + i;
      if (hand_cards[static_cast<std::size_t>(p)][static_cast<std::size_t>(cid)] == 1) return cid;
    }
    return -1;
  }
};

template <int NPlayers>
class BrassLancashireState final : public CloneableState<BrassLancashireState<NPlayers>> {
 public:
  using Cfg = BrassLancashireConfig<NPlayers>;

  BrassLancashireData<NPlayers> data;
  std::vector<BrassLancashireData<NPlayers>> undo_stack_;

  BrassLancashireState();

  static const viz::VisibilitySchema& schema();

  void reset_with_seed(std::uint64_t seed) override;

  // Deterministic setup injection (for differential testing & reproducible scenarios).
  // deck_order: kDeckSize physical card ids (0..kDeckSize-1), dealt top-down from back.
  //             Bottom NPlayers entries (deck_order[0..NPlayers-1]) go under the Canal Deck tile.
  // dcm_order: kNumDcmTiles distant cotton market tiles, popped from back.
  // turn_order_init: initial seating/turn order permutation of 0..NPlayers-1.
  void reset_from_setup(const std::array<std::int8_t, Cfg::kDeckSize>& deck_order,
                        const std::array<std::int8_t, Cfg::kNumDcmTiles>& dcm_order,
                        const std::array<std::int8_t, Cfg::kPlayers>& turn_order_init,
                        std::uint64_t reshuffle_seed,
                        bool virtual_link = false);
  void reinit_viz();

  StateHash64 state_hash() const override;
  void hash_field_slot(Hasher& h, viz::FieldId fid, const std::vector<int>& idx) const override;
  void hash_field_bulk(Hasher& h, viz::FieldId fid, const viz::VizTensor& v, int perspective) const override;
  void mask_field_slot(viz::FieldId fid, const std::vector<int>& idx) override;
  void mask_field_bulk(viz::FieldId fid, const viz::VizTensor& v, int perspective) override;
  std::any read_field_slot(viz::FieldId fid, const std::vector<int>& idx) const override;
  void write_field_slot(viz::FieldId fid, const std::vector<int>& idx, const std::any& value) override;
  const viz::VisibilitySchema& schema_ref() const override { return schema(); }

  int current_player() const override { return data.current_player; }
  int first_player() const override { return data.turn_order[0]; }
  bool is_terminal() const override { return data.game_over; }
  bool is_turn_start() const override { return data.phase == kPhaseChooseAction; }
  int num_players() const override { return Cfg::kPlayers; }
  int winner() const override { return data.winner; }

  std::vector<int> winners() const override {
    if (!data.game_over) return {};
    auto key = [&](int p) {
      return std::tuple<int, int, int>(
          data.vp[static_cast<std::size_t>(p)],
          income_level(data.income_space[static_cast<std::size_t>(p)]),
          data.money[static_cast<std::size_t>(p)]);
    };
    auto best = key(0);
    for (int p = 1; p < Cfg::kPlayers; ++p) {
      const auto k = key(p);
      if (k > best) best = k;
    }
    std::vector<int> out;
    for (int p = 0; p < Cfg::kPlayers; ++p) {
      if (key(p) == best) out.push_back(p);
    }
    return out;
  }

  std::vector<int> losers() const override {
    if (!data.game_over) return {};
    const auto w = winners();
    std::vector<int> out;
    for (int p = 0; p < Cfg::kPlayers; ++p) {
      bool is_w = false;
      for (int wp : w) {
        if (wp == p) {
          is_w = true;
          break;
        }
      }
      if (!is_w) out.push_back(p);
    }
    return out;
  }
};

}  // namespace board_ai::brasslancashire
