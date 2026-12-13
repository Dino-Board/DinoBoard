#pragma once

#include <string>
#include <vector>

#include "../../engine/core/feature_encoder.h"
#include "seasalt_state.h"

namespace board_ai::seasalt {

// Variable-length Token Transformer + RelationBias encoder for Sea Salt & Paper
// (Base + Extra Salt + Extra Pepper, 66 cards / 54 archetypes / 12 events).
//
// Emits 71 structured tokens (+ 1 CLS = 72 = 9 * 8 for zero FP16 padding waste):
//   - 1 Global token (match state, phase, turn/announcement, unrealized margins)
//   - 2 Player tokens (me, opp: breakdown, unrealized potential, Mermaid/Stop/LC equity)
//   - 2 DiscardPile tokens (pile 0, pile 1: top card, buried tracker stats, Angelfish/Crab)
//   - 12 Event tokens (events 1..12: table/player ownership, discard status, polarity)
//   - 54 CardArchetype tokens (archs 0..53: zone counts, tracker lower/upper bounds, synergy)
//
// Token columns (kTokenDim = 64, 8-aligned for FP16 Tensor Cores):
//   [0..3]   Header: [0]=valid(1), [1]=entity_id(0..70), [2]=anchor_id(0..69), [3]=type(0..4)
//   [4..56]  53 domain & unrealized potential score features (100% viz-safe)
//   [57]     rel_key   (1..19 CardKind, 20..21 Pile, 22..23 Player, 24..35 Event)
//   [58..63] 6 rel_links (valid Duos incl. Water Rodeo, Collector<->Seahorse,
//                         Multiplier<->family, Active Events<->affected kinds/players)
class SeaSaltFeatureEncoder final : public IFeatureEncoder {
 public:
  enum TokenType {
    kTokGlobal = 0,
    kTokPlayer = 1,
    kTokDiscardPile = 2,
    kTokEvent = 3,
    kTokArchetype = 4,
    kNumTokenTypes = 5,
  };

  static constexpr int kHeaderDim = 4;
  static constexpr int kDomainFeatDim = 53;
  static constexpr int kRelKeyCol = kHeaderDim + kDomainFeatDim;  // 57
  static constexpr int kRelLinkCol = kRelKeyCol + 1;              // 58
  static constexpr int kRelLinkCount = 6;
  static constexpr int kRelMaxId = 35;
  static constexpr int kTokenDim = kRelLinkCol + kRelLinkCount;   // 64
  static constexpr int kExpectedTokens = 1 + 2 + 2 + kNumEvents + kNumArchetypes;  // 71

  // Entity IDs: 0=none, 1..54=Arch 0..53, 55..66=Event 1..12, 67..68=Player me/opp, 69..70=Pile 0..1
  static constexpr int kNumEntityIds = 71;
  static constexpr int kNumPointerHeads = 6;

  // 0-indexed anchor IDs (stored as 1 + anchor_idx in column [2])
  static constexpr int kAnchorGlobal = 0;
  static constexpr int kAnchorPileBase = 1;                       // 1..2
  static constexpr int kAnchorEventBase = 3;                      // 3..14 (events 1..12)
  static constexpr int kAnchorArchBase = 15;                      // 15..68 (archs 0..53)
  static constexpr int kNumAnchors = kAnchorArchBase + kNumArchetypes;  // 69

  // Relation Key ID namespaces (1..35)
  static constexpr int kRelKindBase = 1;     // 1..19 (19 card kinds)
  static constexpr int kRelPileBase = 20;    // 20..21 (discard piles 0..1)
  static constexpr int kRelPlayerBase = 22;  // 22=me, 23=opp
  static constexpr int kRelEventBase = 24;   // 24..35 (events 1..12)

  SeaSaltFeatureEncoder();

  int action_space() const override { return kActionSpace; }
  int feature_dim() const override { return 0; }
  const TokenLayout* token_layout() const override { return &layout_; }

  void encode_features(const IGameState& masked_state, int perspective_player,
                       const IBeliefTracker* tracker,
                       std::vector<float>* out) const override;

  static std::string layout_json();

 private:
  TokenLayout layout_;
};

}  // namespace board_ai::seasalt
