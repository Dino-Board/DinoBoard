#pragma once

#include <string>
#include <vector>

#include "../../engine/core/feature_encoder.h"
#include "burgundy_data.h"

namespace board_ai::burgundy {

// ============================================================================
// V1 Board-Agnostic Encoder (56-dim, graph-sparse radius 2) — preserved so
// V1 ONNX models (e.g. games/burgundy/model/burgundy_v1_teacher.onnx) can be
// loaded directly as MctsPVHeuristic guidance teachers / eval benchmarks.
// ============================================================================
class BurgundyTokenEncoderV1 final : public IFeatureEncoder {
 public:
  static constexpr int kHeader = 7;
  static constexpr int kFeatures = 45;
  static constexpr int kRelKeyCol = 52;
  static constexpr int kRelLinkCol = 53;
  static constexpr int kRelLinkCount = 3;
  static constexpr int kRelMaxId = 40;
  static constexpr int kTokenDim = kHeader + kFeatures + 1 + kRelLinkCount;  // 56

  static constexpr int kTypeGlobal = 0;
  static constexpr int kTypePlayer = 1;
  static constexpr int kTypeDepotGoods = 2;
  static constexpr int kTypeDepotTile = 3;
  static constexpr int kTypeBlackTile = 4;
  static constexpr int kTypeStorage = 5;
  static constexpr int kTypeOwnHex = 6;
  static constexpr int kTypeOppHex = 7;
  static constexpr int kNumTokenTypes = 8;
  static constexpr int kGlobalTokenTypes = 3;

  static constexpr int kEntGlobal = 1;
  static constexpr int kEntSelf = 2;
  static constexpr int kEntOpp = 3;
  static constexpr int kEntDepotGoodsBase = 4;
  static constexpr int kEntDepotTileBase = 10;
  static constexpr int kEntBlackTileBase = 22;
  static constexpr int kEntStorageBase = 26;
  static constexpr int kNumEntityIds = 32;

  static constexpr int kAnchorGlobal = 0;
  static constexpr int kAnchorDepotGoodsBase = 1;
  static constexpr int kAnchorDepotTileBase = 7;
  static constexpr int kAnchorBlackTileBase = 19;
  static constexpr int kAnchorStorageBase = 23;
  static constexpr int kAnchorOwnHexBase = 26;
  static constexpr int kNumAnchors = 63;
  static constexpr int kNumPointerHeads = 5;

  BurgundyTokenEncoderV1();

  int action_space() const override { return kActionSpace; }
  int feature_dim() const override { return 0; }
  const TokenLayout* token_layout() const override { return &layout_; }
  void encode_features(const IGameState& masked_state, int perspective_player,
                       const IBeliefTracker* tracker,
                       std::vector<float>* out_features) const override;

  static std::string layout_json();

 private:
  TokenLayout layout_;
};

// ============================================================================
// V2 Board-Agnostic Full-Dense Hex-Graph Encoder (80-dim, FP16 8-aligned)
//
// Major upgrades over V1 (incorporating harmonies_tok_v2 & carcassonne_rtok_v2):
//   1. Full Dense Attention (graph_sparse_mask = false) + full-board 2D axial
//      relative position bias (relative_position_radius = 6 in train.json),
//      allowing direct Tile <-> Hex and full-duchy multi-hop planning while
//      preserving 100% board-agnosticism (hex entity_id = 0, anchor_embedding = false).
//   2. Properly wired key <-> link RelationBias (all edges actually fire!):
//        - DepotGoods:            rel_key = 1..6   (die/depot), link0 = 7..12 (color bonus)
//        - Depot/Black/Storage:   rel_key = 7..12  (tile color), link0 = 1..6 (depot if regular)
//        - OwnHex (grp=1):        rel_key = 13..36 (own region), links = [die, color, own region]
//        - OppHex (grp=2):        rel_key = 37..60 (opp region), links = [die, color, opp region]
//   3. Zero Knowledge blindness: full 26-dim K1..K26 identity on every tile token,
//      full K16..K23 + 8 building counts + 4 animal head counts + 6 score_cat on Player.
//   4. Per-slot Storage placement preview (3 slots x [legal, afford, immediate_vp]) and
//      region-level building bitmask / pasture animal head aggregates on every Hex token.
//   5. 2p opponent snatch threat (opp visible dice worker cost & free-take flags, opp K6/black
//      affordability, region-completion urgency) + full incoming-tile info on kPendDiscardForTile.
// ============================================================================
class BurgundyTokenEncoder : public IFeatureEncoder {
 public:
  static constexpr int kHeader = 7;        // [valid, entity_id, anchor_id(1-based), token_type, grp, q, r]
  static constexpr int kFeatures = 69;     // cols 7..75
  static constexpr int kRelKeyCol = 76;
  static constexpr int kRelLinkCol = 77;
  static constexpr int kRelLinkCount = 3;  // cols 77..79
  static constexpr int kRelMaxId = 64;     // 1..6 die, 7..12 color, 13..36 own reg, 37..60 opp reg
  static constexpr int kTokenDim = kHeader + kFeatures + 1 + kRelLinkCount;  // 80 (8-aligned for FP16!)

  static constexpr int kTypeGlobal = 0;
  static constexpr int kTypePlayer = 1;
  static constexpr int kTypeDepotGoods = 2;
  static constexpr int kTypeDepotTile = 3;
  static constexpr int kTypeBlackTile = 4;
  static constexpr int kTypeStorage = 5;
  static constexpr int kTypeOwnHex = 6;
  static constexpr int kTypeOppHex = 7;
  static constexpr int kNumTokenTypes = 8;

  // Entity IDs (0 = pad; ALL 74 OwnHex & OppHex use entity_id = 0 for 100% board-agnosticism!)
  static constexpr int kEntGlobal = 1;
  static constexpr int kEntSelf = 2;
  static constexpr int kEntOpp = 3;
  static constexpr int kEntDepotGoodsBase = 4;
  static constexpr int kEntDepotTileBase = 10;
  static constexpr int kEntBlackTileBase = 22;
  static constexpr int kEntStorageBase = 26;
  static constexpr int kNumEntityIds = 32;

  static constexpr int kAnchorGlobal = 0;
  static constexpr int kAnchorDepotGoodsBase = 1;
  static constexpr int kAnchorDepotTileBase = 7;
  static constexpr int kAnchorBlackTileBase = 19;
  static constexpr int kAnchorStorageBase = 23;
  static constexpr int kAnchorOwnHexBase = 26;
  static constexpr int kNumAnchors = 63;
  static constexpr int kNumPointerHeads = 5;

  BurgundyTokenEncoder();

  int action_space() const override { return kActionSpace; }
  int feature_dim() const override { return 0; }
  const TokenLayout* token_layout() const override { return &layout_; }
  void encode_features(const IGameState& masked_state, int perspective_player,
                       const IBeliefTracker* tracker,
                       std::vector<float>* out_features) const override;
  std::vector<EncoderSymmetry> symmetries() const override;

  static std::string layout_json();

 protected:
  enum class EncoderMode { kV2 = 0, kV2Surgical = 1, kV3 = 2 };

  static void encode_features_impl(const IGameState& masked_state, int perspective_player,
                                   std::vector<float>* out, EncoderMode mode);

 private:
  TokenLayout layout_;
};

// ============================================================================
// V2 Surgical Frontier-Duplicate & Phase-E Capacity Fix Encoder (80-dim)
//
// Preserves the exact 80-dim TokenLayout, columns, and semantics of V2 so
// existing V2 checkpoints warmstart seamlessly. Suppresses storage slot legal/
// synergy/preview signals ONLY when:
//   (1) ps.storage[s] >= 0,
//   (2) V2 currently lights up legal_hexes > 0 on psum.frontier_mask, and
//   (3) !compute_v3_storage_plan(d, seat).assigned[s] (duplicate frontier region
//       already consumed by an earlier/higher-value slot, or Phase E dice ran out).
// ============================================================================
class BurgundyTokenEncoderV2Surgical final : public BurgundyTokenEncoder {
 public:
  BurgundyTokenEncoderV2Surgical() = default;

  void encode_features(const IGameState& masked_state, int perspective_player,
                       const IBeliefTracker* tracker,
                       std::vector<float>* out_features) const override;
};

// ============================================================================
// V3 Endgame Tempo, Deduplicated Storage Plan & Realizable VP Encoder (88-dim)
//
// Builds on V2 with identical anchors, token types, entity IDs, relation slots,
// and 12x D6 symmetries, expanding kTokenDim to 88 (8-aligned for FP16) so
// Player tokens gain f[69..74] (cols 76..81) without colliding with V2's 69
// already-occupied Player features or relation columns (shifted to 84..87).
// ============================================================================
class BurgundyTokenEncoderV3 final : public BurgundyTokenEncoder {
 public:
  static constexpr int kHeader = 7;
  static constexpr int kFeatures = 77;  // cols 7..83
  static constexpr int kRelKeyCol = 84;
  static constexpr int kRelLinkCol = 85;
  static constexpr int kRelLinkCount = 3;  // cols 85..87
  static constexpr int kRelMaxId = 64;
  static constexpr int kTokenDim = kHeader + kFeatures + 1 + kRelLinkCount;  // 88 (8-aligned for FP16!)

  BurgundyTokenEncoderV3();

  const TokenLayout* token_layout() const override { return &layout_v3_; }
  void encode_features(const IGameState& masked_state, int perspective_player,
                       const IBeliefTracker* tracker,
                       std::vector<float>* out_features) const override;

  static std::string layout_json();

 private:
  TokenLayout layout_v3_;
};

}  // namespace board_ai::burgundy
