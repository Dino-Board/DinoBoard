#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "../../engine/core/belief_tracker.h"
#include "../../engine/core/feature_encoder.h"
#include "../../engine/core/game_interfaces.h"
#include "castlecombo_data.h"
#include "castlecombo_state.h"

namespace board_ai::castlecombo {

// ============================================================================
// CastleComboEncoder — Dense Variable-Length Token Transformer Encoder
//
// Token structure (2p = 35 tokens; N-player = 15 + 10*N <= 65 tokens <= 120):
//   - 1 Global / Phase / Turn / Expansion / Unseen-Pool token (kTokGlobal)
//   - N Player Summary + Live/Unrealized Potential VP tokens (kTokPlayer, rel_p=0..N-1)
//   - 6 Shield Synergy Anchor tokens (kTokShield, rel_key = 1..6)
//   - 2 Banner / Location Anchor tokens (kTokBanner, rel_key = 7..8)
//   - 6 Market River Slot tokens (kTokMarket, Castle 0..2 & Village 0..2)
//   - 9 Observer Tableau Cell tokens (kTokOwnCell, grp = 1, (x=col,y=row), rel_key = 9..17)
//   - (N-1)*9 Opponent Tableau Cell tokens (kTokOppCell, grp = 1+rel_p, rel_key = 9+rel_p*9+cell)
//
// Tensor Core Alignment:
//   kHeader (7) + kFeatures (72) + 1 (rel_key) + kRelLinkCount (8) = 88 floats/token (% 8 == 0).
// ============================================================================
class CastleComboEncoder final : public IFeatureEncoder {
 public:
  enum TokenType : int {
    kTokGlobal = 0,
    kTokPlayer = 1,
    kTokShield = 2,
    kTokBanner = 3,
    kTokMarket = 4,
    kTokOwnCell = 5,
    kTokOppCell = 6,
    kNumTokenTypes = 7,
  };

  static constexpr int kHeader = 7;               // [valid, entity_id, anchor_id, type, grp, px, py]
  static constexpr int kFeatures = 72;            // cols [7..78]
  static constexpr int kRelKeyCol = kHeader + kFeatures;   // col 79
  static constexpr int kRelLinkCol = kRelKeyCol + 1;       // col 80
  static constexpr int kRelLinkCount = 8;                  // cols [80..87]
  static constexpr int kTokenDim = kRelLinkCol + kRelLinkCount;  // 88 (8-aligned for FP16!)
  static_assert(kTokenDim == 88 && (kTokenDim % 8) == 0,
                "kTokenDim must be a strict multiple of 8");

  // Token count bounds (2p = 35 tokens; max 5p = 65 tokens).
  static constexpr int kTokens2P = 1 + 2 + kNumShields + 2 + (2 * kRiverSize) + (2 * kGridCells);
  static constexpr int kMaxTokens =
      1 + kMaxPlayers + kNumShields + 2 + (2 * kRiverSize) + (kMaxPlayers * kGridCells);
  static_assert(kTokens2P == 35 && kMaxTokens == 65, "Unexpected token count");

  // Entity IDs:
  //   0        = anonymous (empty cell, face-down cell, empty river slot)
  //   1..90    = canonical card ID 0..89 (1 + card_id)
  //   91..96   = shield color 0..5 (91 + shield)
  //   97..98   = banner/location 0..1 (97 + deck)
  //   99       = global token
  //   100..104 = relative player seat 0..4 (100 + rel_p)
  static constexpr int kEntCardBase = 1;
  static constexpr int kEntShieldBase = kEntCardBase + kNumTotalCards;  // 91
  static constexpr int kEntBannerBase = kEntShieldBase + kNumShields;   // 97
  static constexpr int kEntGlobal = kEntBannerBase + 2;                 // 99
  static constexpr int kEntPlayerBase = kEntGlobal + 1;                 // 100
  static constexpr int kNumEntityIds = kEntPlayerBase + kMaxPlayers;    // 105

  // Relation IDs (1..kRelMaxId; 0 = none):
  //   1..6   = Shield anchors (1 + shield)
  //   7..8   = Banner/Location anchors (7 + deck)
  //   9..53  = Tableau cells (9 + rel_p * 9 + cell)
  static constexpr int kRelShieldBase = 1;
  static constexpr int kRelBannerBase = 7;
  static constexpr int kRelCellBase = 9;
  static constexpr int kRelMaxId = kRelCellBase + kMaxPlayers * kGridCells - 1;  // 53

  // 0-indexed anchor IDs (stored in col [2] as 1 + anchor_idx) & 20 pointer heads
  // binding all 118 actions uniquely to their exact tokens:
  static constexpr int kAnchorGlobal = 0;            // 0
  static constexpr int kAnchorBannerBase = 1;        // 1..2 (Castle, Village)
  static constexpr int kAnchorActiveMarketBase = 3;  // 3..5 (active/target river slots 0..2)
  static constexpr int kAnchorOwnCellBase = 6;       // 6..14 (observer cells 0..8)
  static constexpr int kNumAnchors = 15;
  static constexpr int kNumPointerHeads = 20;

  CastleComboEncoder();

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

using CastleComboTokenEncoder = CastleComboEncoder;

}  // namespace board_ai::castlecombo
