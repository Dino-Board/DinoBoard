#ifndef BOARD_AI_GAMES_ARNAK_ARNAK_BUDGET_H_
#define BOARD_AI_GAMES_ARNAK_ARNAK_BUDGET_H_

#include <type_traits>

#include "games/arnak/arnak_data.h"
#include "games/arnak/arnak_state.h"

namespace board_ai::arnak {

class ArnakBeliefTracker;

// Alias matching board site slot count (0..16: 5 campsites + 8 L1 + 4 L2).
inline constexpr int kNumSites = kNumBoardSites;

// Per-player mutually-exclusive virtual budget allocation across all token families.
//
// Motivation (type_pool sum-pooling anti-Value-Hacking invariant):
// TokenTransformerPVNet aggregates tokens per type via sum pooling (`type_pool`). When each
// entity token independently flags `can_buy / can_dig / can_advance / can_afford / playable`
// against the same shared resource pool, free archaeologist, travel icons, discard fodder,
// supply idol, or main-action slot, sum-pooling multiplies a single unit of resource into N
// phantom simultaneous payoffs (e.g., 3 Coins lighting up 6 market items, Row-8 resources
// triple-counting 11+6+2 VP temple stacks, or 1 free archaeologist flagging 10 sites).
//
// `compute_budgeted_realizability` runs a deterministic, zero-RNG greedy virtual pre-allocation
// for `player` from masked/public+owner-visible state (and optional `ArnakBeliefTracker` for
// opponent expected travel & known deck-bottom ordering), enforcing:
//   1. Shared 5-resource ledger (Coins, Compasses, Tablets, Arrowheads, Jewels) + 2-Coins->Plane.
//   2. One-card-one-use exclusivity: each hand/private/play card is committed to at most ONE role
//      (main/free effect play, travel icon payment, artifact Tablet/card discard fodder, exile
//      target, or <= 1 PassAlt action per round).
//   3. Hard physical caps: `free_archaeologists`, virtual travel hierarchy (Boot/Car/Boat/Plane),
//      `supply_idols` (Snake Row 4 bridge vs Idol board slots), and `PassAlt <= 1`.
//   4. Priority reservation for active `SubPhase != kTurnAction` pending micro-action context,
//      0-main-action free lightning/assistant/boon effects vs 1-main-action consumers.
//   5. Round-5 endgame horizon caps: `remaining_main_actions_cap` and `remaining_draws_cap`.
//      Redundant dead cards, R5 unreachable deck-bottom cards, and R5 deck-bottom market buys
//      when `remaining_draws_cap == 0` get effect realizability scale `0.0f` while preserving
//      static card identity and printed end-game VP.
struct ArnakBudgetedRealizability {
  // Cards (0..101): binary primary/secondary allocation + [0,1] dynamic effect/synergy scale.
  float card_play_realizable[kNumCardInstances]{};
  float card_secondary_realizable[kNumCardInstances]{};
  float card_realizable_scale[kNumCardInstances]{};

  // Board sites (0..16): mutually exclusive over free archaeologists, travel, compasses & main cap.
  float site_dig_realizable[kNumSites]{};
  float site_discover_realizable[kNumSites]{};
  float site_overcome_realizable[kNumSites]{};

  // Research DAG nodes (0..17): at most 1 best reachable outgoing branch per token/layer,
  // deducting virtual resources and Snake Row 4 sacrifice supply idol.
  float research_mag_realizable[kMaxResearchNodes]{};
  float research_note_realizable[kMaxResearchNodes]{};

  // Temple tile stacks (0..5): at Row 8, greedy 11VP -> 6VP -> 2VP allocation deducting virtual
  // resources and main actions (eliminates 6+2+2 / 11+6+2 multi-stack double counting).
  float temple_stack_realizable[kNumTempleStacks]{};

  // Market slots (0..5 row, 6=ItemTop, 7=ArtTop): deducts Coins/Compasses & buy action;
  // R5 bottom-decked item buys with 0 remaining draw capacity set effect scale to 0.0f.
  float market_slot_realizable[kMarketSlotsWithDeckTop]{};
  float market_effect_realizable_scale[kMarketSlotsWithDeckTop]{};

  // Per-entity deduplicated planned net VP yield (>= 0.0f; 0.0f for unselected entities).
  float site_planned_yield[kNumBoardSites]{};
  float research_planned_yield[kMaxResearchNodes]{};
  float temple_planned_yield[kNumTempleStacks]{};
  float market_planned_yield[kMarketSlotsWithDeckTop]{};
  float card_planned_yield[kNumCardInstances]{};

  // Assistants (0..11) & Guardian boons (0..14): supply pick exclusivity + ready/gold activation.
  float supply_assistant_realizable[kNumAssistants]{};
  float owned_assistant_realizable[kNumAssistants]{};
  float owned_assistant_secondary_realizable[kNumAssistants]{};
  float guardian_boon_realizable[kNumGuardians]{};

  // Horizon caps & unified mutually-exclusive unrealized potential VP (shared by kTokPlayer
  // features and ArnakState::compute_unrealized_potential_vp).
  int remaining_main_actions_cap = 0;
  int remaining_draws_cap = 0;
  int budgeted_unrealized_potential_vp = 0;

  // Residual virtual ledger after greedy pre-allocation (for diagnostics & unit tests).
  ResourceVec remaining_virtual_resources{};
  TravelVec remaining_virtual_travel{};
  int remaining_virtual_archaeologists = 0;
  int remaining_virtual_supply_idols = 0;
  int pass_alt_allocated = 0;
};
static_assert(std::is_trivially_copyable_v<ArnakBudgetedRealizability>);

// Pure deterministic budget allocator; safe to call on both unmasked state (`tracker == nullptr`)
// and perspective-masked encoder state (`tracker != nullptr`).
ArnakBudgetedRealizability compute_budgeted_realizability(
    const ArnakStateData& s, int player, const ArnakBeliefTracker* tracker = nullptr);

}  // namespace board_ai::arnak

#endif  // BOARD_AI_GAMES_ARNAK_ARNAK_BUDGET_H_
