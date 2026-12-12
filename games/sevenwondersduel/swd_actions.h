#pragma once

#include <string>
#include <vector>

#include "../../engine/core/factored_action.h"
#include "core/swd_core.h"

namespace board_ai::sevenwondersduel {

// Compact 542-atom factored action space covering all 4,512 BGA canonical actions
// (41 action families + 6 internal payment choices) with 1-to-1 pointer-head semantics.
namespace atom {

constexpr int kMaterialCount = static_cast<int>(core::generated::kMaterialCount);  // 183
constexpr int kBuildingCount = 91;

constexpr ActionId kEntityBase = 0;                                // 0..182   (183): primary material pointer (head 0)
constexpr ActionId kDiscardBase = kEntityBase + kMaterialCount;    // 183..273 (91):  DiscardBuilding (head 1)
constexpr ActionId kWonderMatBase = kDiscardBase + kBuildingCount; // 274..364 (91):  ConstructWonder mat step 1 (head 2)
constexpr ActionId kConspMatBase = kWonderMatBase + kBuildingCount;// 365..455 (91):  PrepareConspiracy mat step 1 (head 3)

constexpr ActionId kStartPlayerBase = kConspMatBase + kBuildingCount;  // 456..457 (2): SelectStartPlayer(0..1)
constexpr ActionId kChamberBase = kStartPlayerBase + 2;            // 458..463 (6):  Senate chamber 1..6 (head 0 on kTokChamber)
constexpr ActionId kChamberAltBase = kChamberBase + 6;             // 464..469 (6):  MoveInfluence src / MoveDecree dst (head 1 on kTokChamber)
constexpr ActionId kPantheonSlotBase = kChamberAltBase + 6;        // 470..475 (6):  Pantheon space 1..6 (head 0 on kTokPantheonSlot)
constexpr ActionId kMinervaBase = kPantheonSlotBase + 6;           // 476..494 (19): PlaceMinervaToken(-9..+9)
constexpr ActionId kAgePosBase = kMinervaBase + 19;                // 495..519 (25): DiscardAgeCard(0..24)
constexpr ActionId kMilTokenBase = kAgePosBase + 25;               // 520..523 (4):  MilitaryToken(1..4)
constexpr ActionId kDivDeckBase = kMilTokenBase + 4;               // 524..528 (5):  ChooseDivinityDeck(1..5)
constexpr ActionId kRemnantBase = kDivDeckBase + 5;                // 529..530 (2):  ChooseConspireRemnantPosition(0..1)
constexpr ActionId kPaymentBase = kRemnantBase + 2;                // 531..536 (6):  Internal payment resource (0..5)
constexpr ActionId kConfirm = kPaymentBase + 6;                    // 537      (1):  Confirm/Done/Skip (head 0 on kTokGlobal)
constexpr ActionId kConspiratorPlace = kConfirm + 1;               // 538      (1):  ChooseConspiratorPlaceInfluence (head 1 on kTokGlobal)
constexpr ActionId kConspire = kConspiratorPlace + 1;              // 539      (1):  Conspire (head 2 on kTokGlobal)
constexpr ActionId kReserved = kConspire + 1;                      // 540      (1):  Reserved
constexpr ActionId kHidden = kReserved + 1;                        // 541      (1):  Never-legal public_action stand-in

constexpr int kActionSpace = kHidden + 1;                          // 542

}  // namespace atom

constexpr int kActionSpace = atom::kActionSpace;
constexpr int kMaxPrefix = 6;

struct Decision {
  std::vector<core::Action> options;
  std::vector<AtomSequence> atoms;
};

AtomSequence map_core_action_to_atoms(core::Action core_action);
Decision current_decision(const core::DuelState& core_state);
std::string atom_name(ActionId a);
bool is_private_atom(const core::DuelStateData& data, const std::vector<ActionId>& prefix, ActionId atom);

}  // namespace board_ai::sevenwondersduel
