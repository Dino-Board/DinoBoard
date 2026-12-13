#pragma once

#include <string>
#include <vector>

#include "../../engine/core/feature_encoder.h"
#include "ttr_data.h"

namespace board_ai::tickettoride {

// Full-dense Token + RelationBias encoder for Ticket to Ride (USA Base, 2p).
//
// Token types (6 types, ~142 tokens -> full dense self-attention + soft RelationBias):
//   0: Global  (1 token)     - phase, turn order, decks, stand-pat/projected VP, tempo race, 7 KeepMask scores
//   1: Player  (2 tokens)    - symmetric self & opponent (trains, VP, unrealized VP, longest path, hoarding/ticket tells)
//   2: Color   (9 tokens)    - 8 colors + wild (hand, market, exact blind/reshuffle probs, card-counted opp hand, demand)
//   3: Ticket  (0..30)       - observer's held + offered tickets (all-shortest slack, turn deficit, coalesced synergy)
//   4: City    (36 tokens)   - USA cities (x,y coords, degrees, my/opp network, loose ends, ticket endpoints)
//   5: Route   (90 tokens)   - 2p routes (length, color, owner, affordance, my/opp longest Δ, symmetric path/block scores)
//
// Relations (rel_key in [1..45]):
//   1..36  City tokens
//   37..45 Color tokens (0..7 colors + 8 wild)
//   Route -> [city_a, city_b, specific_color_or_0 (gray -> 0, never wild!)]; Ticket -> [city_a, city_b, 0].
//
// All 158 actions are bound 1-to-1 to semantic token pointer heads.
class TicketToRideTokenEncoder final : public IFeatureEncoder {
 public:
  static constexpr int kHeader = 4;        // [valid, entity_id, anchor_id(1-based), token_type]
  static constexpr int kFeatures = 40;     // type-specific features [4..43]
  static constexpr int kRelKeyCol = 44;
  static constexpr int kRelLinkCol = 45;
  static constexpr int kRelLinkCount = 3;
  static constexpr int kRelMaxId = kNumCities + kNumCardTypes;  // 45
  static constexpr int kTokenDim = kHeader + kFeatures + 1 + kRelLinkCount;  // 48 (FP16 8-aligned)

  static constexpr int kTypeGlobal = 0;
  static constexpr int kTypePlayer = 1;
  static constexpr int kTypeColor = 2;
  static constexpr int kTypeTicket = 3;
  static constexpr int kTypeCity = 4;
  static constexpr int kTypeRoute = 5;
  static constexpr int kNumTokenTypes = 6;
  static constexpr int kGlobalTokenTypes = 0;

  // Entity IDs (0 = pad):
  //   1..36    Cities (36)
  //   37..45   Colors + Wild (9)
  //   46..135  Routes (90)
  //   136..165 Tickets (30)
  //   166      Global
  //   167      Self player
  //   168      Opponent player
  static constexpr int kEntCityBase = 1;
  static constexpr int kEntColorBase = 37;
  static constexpr int kEntRouteBase = 46;
  static constexpr int kEntTicketBase = 136;
  static constexpr int kEntGlobal = 166;
  static constexpr int kEntSelf = 167;
  static constexpr int kEntOpp = 168;
  static constexpr int kNumEntityIds = 169;

  // Anchors (0-based index into anchor_action; written 1-based in header col 2):
  //   0       Global (heads 0..9 -> Blind, DrawTickets, Pass, KeepMask 1..7)
  //   1..9    Color  (head 0 -> DrawFaceUp c; heads 1..6 -> Pay(c, w) or PayAllWild)
  //   10..99  Route  (head 0 -> ClaimRoute r)
  static constexpr int kAnchorGlobal = 0;
  static constexpr int kAnchorColorBase = 1;
  static constexpr int kAnchorRouteBase = 10;
  static constexpr int kNumAnchors = 1 + kNumCardTypes + kNumRoutes;  // 100
  static constexpr int kNumPointerHeads = 10;

  TicketToRideTokenEncoder();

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

}  // namespace board_ai::tickettoride
