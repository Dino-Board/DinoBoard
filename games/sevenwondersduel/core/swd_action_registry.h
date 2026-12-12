#ifndef SEVEN_WONDERS_DUEL_CPP_GENERATED_ACTION_REGISTRY_H_
#define SEVEN_WONDERS_DUEL_CPP_GENERATED_ACTION_REGISTRY_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>

namespace board_ai::sevenwondersduel::core::generated {

using ActionId = int;
inline constexpr std::int16_t kUnusedArgument = -32768;
inline constexpr std::size_t kActionFamilyCount = 41;
inline constexpr ActionId kNumDistinctActions = 4506;
inline constexpr std::string_view kActionSha256 = "2694baad8e30578ec9bdeb834893d0ea9782eeb771f4f32a2e4ca25bc6e75398";

enum class ActionKind : std::uint8_t {
  kSelectWonder,
  kSelectStartPlayer,
  kConstructBuilding,
  kDiscardBuilding,
  kConstructWonder,
  kChooseProgressToken,
  kChooseOpponentBuilding,
  kChooseProgressTokenFromBox,
  kChooseDiscardedBuilding,
  kChooseAndPlaceDivinity,
  kActivateDivinity,
  kDeconstructWonder,
  kChooseEnkiProgressToken,
  kPlaceSnakeToken,
  kDiscardAgeCard,
  kPlaceMinervaToken,
  kDiscardMilitaryToken,
  kApplyMilitaryToken,
  kChooseDivinityFromTopCards,
  kChooseDivinityDeck,
  kChooseDivinityFromDeck,
  kChooseConspiratorPlaceInfluence,
  kConspire,
  kChooseConspiracy,
  kChooseConspireRemnantPosition,
  kPrepareConspiracy,
  kTriggerConspiracy,
  kPlaceInfluence,
  kMoveInfluence,
  kSkipMoveInfluence,
  kRemoveInfluence,
  kSkipTriggerUnpreparedConspiracy,
  kConstructBuildingFromBox,
  kDestroyConstructedWonder,
  kDiscardAvailableCard,
  kSkipDiscardAvailableCard,
  kLockProgressToken,
  kMoveDecree,
  kSwapBuilding,
  kTakeBuilding,
  kTakeUnconstructedWonder,
};

struct CanonicalAction {
  ActionKind kind;
  std::array<std::int16_t, 4> arguments;
  std::uint8_t argument_count;

  friend constexpr bool operator==(const CanonicalAction& left,
                                   const CanonicalAction& right) {
    return left.kind == right.kind && left.arguments == right.arguments &&
           left.argument_count == right.argument_count;
  }
  friend constexpr bool operator!=(const CanonicalAction& left,
                                   const CanonicalAction& right) {
    return !(left == right);
  }
  friend constexpr bool operator<(const CanonicalAction& left,
                                  const CanonicalAction& right) {
    if (left.kind != right.kind) return left.kind < right.kind;
    if (left.arguments != right.arguments) return left.arguments < right.arguments;
    return left.argument_count < right.argument_count;
  }
};

struct ActionFamily {
  ActionKind kind;
  std::string_view controller;
  std::string_view name;
  std::uint16_t count;
  std::uint8_t minimum_argument_count;
  std::uint8_t maximum_argument_count;
};

extern const std::array<ActionFamily, kActionFamilyCount> kActionFamilies;
extern const std::array<CanonicalAction, kNumDistinctActions> kActionRegistry;
extern const std::array<std::string_view, kNumDistinctActions> kActionStrings;

std::optional<ActionId> EncodeAction(const CanonicalAction& action);
const CanonicalAction* DecodeAction(ActionId action_id);
std::string_view ActionToString(ActionId action_id);
std::optional<ActionId> ParseAction(std::string_view text);

}

#endif
