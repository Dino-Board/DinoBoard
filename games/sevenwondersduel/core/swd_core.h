#ifndef SEVEN_WONDERS_DUEL_CPP_GAME_SEVEN_WONDERS_DUEL_H_
#define SEVEN_WONDERS_DUEL_CPP_GAME_SEVEN_WONDERS_DUEL_H_

#include <array>
#include <bitset>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#include "swd_action_registry.h"
#include "swd_material_data.h"
#include "swd_spiel_shim.h"

namespace board_ai::sevenwondersduel::core {

inline constexpr int kMaxGameLength = 512;
inline constexpr int kMaxChanceNodesInHistory = 512;
inline constexpr int kMaxChanceOutcomes = 25;
inline constexpr int kInternalPaymentActionCount =
    static_cast<int>(generated::Resource::kCount);
inline constexpr int kNumDistinctActions =
    generated::kNumDistinctActions + kInternalPaymentActionCount;
inline constexpr int kInternalPaymentActionRegistryVersion = 1;
inline constexpr std::string_view kInternalPaymentActionRegistryCanonicalBytes =
    "version=1\n"
    "4506=choose_payment_symbol(coin)\n"
    "4507=choose_payment_symbol(clay)\n"
    "4508=choose_payment_symbol(wood)\n"
    "4509=choose_payment_symbol(stone)\n"
    "4510=choose_payment_symbol(glass)\n"
    "4511=choose_payment_symbol(papyrus)\n";
inline constexpr std::string_view kInternalPaymentActionRegistrySha256 =
    "abc0294c4de231dedd15db961024afe17f710ecd05cac285167a1f99eb4e5232";
inline constexpr int kGameActionRegistryVersion = 1;
inline constexpr std::string_view kGameActionRegistryCanonicalBytes =
    "version=1\n"
    "generated_count=4506\n"
    "generated_sha256="
    "2694baad8e30578ec9bdeb834893d0ea9782eeb771f4f32a2e4ca25bc6e75398\n"
    "internal_count=6\n"
    "internal_sha256="
    "abc0294c4de231dedd15db961024afe17f710ecd05cac285167a1f99eb4e5232\n"
    "total_count=4512\n";
inline constexpr std::string_view kGameActionRegistrySha256 =
    "9bc81570c4362c352d2e6a39c7174bdbfc3b0b2d5213cdcaec062fcc388751f3";
inline constexpr std::size_t kChanceScopeCount = 31;
inline constexpr std::size_t kSetupChanceScopeCount = 26;
inline constexpr int kChanceScopeRegistryVersion = 1;
inline constexpr std::string_view kChanceScopeRegistrySha256 =
    "ce6e5b115bac55781672c828b8bea4f800a7907068d3253827f4ab7749ed89b0";
inline constexpr std::size_t kMaxVisibleEvents =
    kMaxGameLength + kMaxChanceNodesInHistory + generated::kMaterialCount;
inline constexpr int kStateFormatVersion = 11;
inline constexpr std::string_view kStateSchemaSha256 =
    "9682e9b504750786d15fa744f4b53d0914034bc915485941c7264d01d9fc67ef";
inline constexpr std::string_view kObservationSchemaSha256 =
    kStateSchemaSha256;

using MaterialIndex = std::uint16_t;
inline constexpr MaterialIndex kNoMaterialIndex = generated::kMaterialCount;
using NodeSource = std::uint16_t;
inline constexpr NodeSource kNoNodeSource = 0;
inline constexpr NodeSource kMaxNodeSource = generated::kMaterialCount + 4;
inline constexpr std::uint8_t kKnownToNone = 0;
inline constexpr std::uint8_t kKnownToBoth = 3;

constexpr Action PaymentAction(generated::Resource resource) {
  return generated::kNumDistinctActions + static_cast<int>(resource);
}

constexpr std::optional<generated::Resource> DecodePaymentAction(
    Action action) {
  if (action < generated::kNumDistinctActions ||
      action >= kNumDistinctActions) {
    return std::nullopt;
  }
  return static_cast<generated::Resource>(
      action - generated::kNumDistinctActions);
}

inline NodeSource MaterialNodeSource(MaterialIndex material) {
  SPIEL_CHECK_LT(material, generated::kMaterialCount);
  return static_cast<NodeSource>(material + 1);
}

inline NodeSource MilitaryTokenNodeSource(std::size_t token) {
  SPIEL_CHECK_LT(token, 4);
  return static_cast<NodeSource>(generated::kMaterialCount + 1 + token);
}

constexpr std::optional<MaterialIndex> DecodeMaterialNodeSource(
    NodeSource source) {
  if (source == kNoNodeSource || source > generated::kMaterialCount) {
    return std::nullopt;
  }
  return static_cast<MaterialIndex>(source - 1);
}

constexpr std::optional<std::size_t> DecodeMilitaryTokenNodeSource(
    NodeSource source) {
  if (source <= generated::kMaterialCount || source > kMaxNodeSource) {
    return std::nullopt;
  }
  return static_cast<std::size_t>(source - generated::kMaterialCount - 1);
}

constexpr std::uint8_t KnownToPlayer(Player player) {
  return player == 0 ? 1U : player == 1 ? 2U : kKnownToNone;
}

enum class MaterialKind : std::uint8_t {
  kWonder,
  kBuilding,
  kProgress,
  kDivinity,
  kConspiracy,
  kDecree,
  kMythology,
  kOffering,
  kCount,
};

struct MaterialRef {
  MaterialKind kind = MaterialKind::kWonder;
  std::int16_t id = 0;
  friend constexpr bool operator==(const MaterialRef& a, const MaterialRef& b) {
    return a.kind == b.kind && a.id == b.id;
  }
  friend constexpr bool operator!=(const MaterialRef& a, const MaterialRef& b) {
    return !(a == b);
  }
};

inline constexpr std::array<std::size_t, generated::kMaterialKindCount>
    kMaterialOffsets{{0, 16, 107, 122, 138, 154, 170, 180}};

constexpr std::optional<MaterialIndex> ToMaterialIndex(
    MaterialRef material) {
  const std::size_t kind = static_cast<std::size_t>(material.kind);
  if (kind >= generated::kMaterialKindCount || material.id < 1 ||
      material.id > generated::kMaterialCategoryCounts[kind]) {
    return std::nullopt;
  }
  return static_cast<MaterialIndex>(
      kMaterialOffsets[kind] + material.id - 1);
}

constexpr std::optional<MaterialRef> ToMaterialRef(
    MaterialIndex index) {
  if (index >= generated::kMaterialCount) return std::nullopt;
  std::size_t kind = 0;
  while (kind + 1 < kMaterialOffsets.size() &&
         index >= kMaterialOffsets[kind + 1]) {
    ++kind;
  }
  return MaterialRef{
      static_cast<MaterialKind>(kind),
      static_cast<std::int16_t>(
          index - kMaterialOffsets[kind] + 1)};
}

enum class ChanceScope : std::uint8_t {
  kSetupWonderInitialPool,
  kSetupWonderSelectedPool,
  kSetupWonderRound1,
  kSetupWonderRound2,
  kSetupSenatorDeck,
  kSetupAge1Base,
  kSetupAge1Senators,
  kSetupAge2Base,
  kSetupAge2Senators,
  kSetupAge3Base,
  kSetupGrandTemples,
  kSetupAge3GrandTemples,
  kSetupAge3Senators,
  kSetupProgressInitialPool,
  kSetupProgressBoard,
  kSetupMythologyDeck1,
  kSetupMythologyDeck2,
  kSetupMythologyDeck3,
  kSetupMythologyDeck4,
  kSetupMythologyDeck5,
  kSetupMythologyTokenInitialPool,
  kSetupMythologyTokenBoard,
  kSetupOfferingTokenBoard,
  kSetupDecreeInitialPool,
  kSetupDecreeBoard,
  kSetupConspiracyDeck,
  kGreatLibraryBox,
  kGreatLibrarySelection,
  kEnkiBox,
  kObscurantismSelection,
  kEspionageSelection,
  kCount,
};

struct ChanceScopeDefinition {
  ChanceScope scope = ChanceScope::kSetupWonderInitialPool;
  std::string_view deck;
  std::string_view location;
  std::string_view reason;
  friend constexpr bool operator==(const ChanceScopeDefinition& a, const ChanceScopeDefinition& b) {
    return a.scope == b.scope && a.deck == b.deck && a.location == b.location && a.reason == b.reason;
  }
  friend constexpr bool operator!=(const ChanceScopeDefinition& a, const ChanceScopeDefinition& b) {
    return !(a == b);
  }
};

const std::array<ChanceScopeDefinition, kChanceScopeCount>&
ChanceScopeRegistry();
std::string_view ChanceScopeRegistryCanonicalBytes();

struct ChanceDescriptor {
  ChanceScope scope = ChanceScope::kSetupWonderInitialPool;
  std::uint32_t invocation_index = 0;
  std::vector<MaterialIndex> sorted_material_ids;
  friend bool operator==(const ChanceDescriptor& a, const ChanceDescriptor& b) {
    return std::tie(a.scope, a.invocation_index, a.sorted_material_ids) == std::tie(b.scope, b.invocation_index, b.sorted_material_ids);
  }
  friend bool operator!=(const ChanceDescriptor& a, const ChanceDescriptor& b) {
    return !(a == b);
  }
};

struct ChanceInvocation {
  ChanceScope scope = ChanceScope::kSetupWonderInitialPool;
  std::uint32_t invocation_index = 0;
  std::vector<MaterialIndex> initial_candidates;
  std::vector<MaterialIndex> outcome;
  bool is_random = true;
  bool complete = false;
  friend bool operator==(const ChanceInvocation& a, const ChanceInvocation& b) {
    return std::tie(a.scope, a.invocation_index, a.initial_candidates, a.outcome, a.is_random, a.complete) == std::tie(b.scope, b.invocation_index, b.initial_candidates, b.outcome, b.is_random, b.complete);
  }
  friend bool operator!=(const ChanceInvocation& a, const ChanceInvocation& b) {
    return !(a == b);
  }
};

struct ChanceTapeEntry {
  ChanceScope scope = ChanceScope::kSetupWonderInitialPool;
  std::uint32_t invocation_index = 0;
  std::vector<MaterialIndex> initial_candidates;
  std::vector<MaterialIndex> outcome;
  friend bool operator==(const ChanceTapeEntry& a, const ChanceTapeEntry& b) {
    return std::tie(a.scope, a.invocation_index, a.initial_candidates, a.outcome) == std::tie(b.scope, b.invocation_index, b.initial_candidates, b.outcome);
  }
  friend bool operator!=(const ChanceTapeEntry& a, const ChanceTapeEntry& b) {
    return !(a == b);
  }
};

struct DraftPosition {
  std::int8_t age = 0;
  std::int8_t row = 0;
  std::int8_t column = 0;
  friend constexpr bool operator==(const DraftPosition& a, const DraftPosition& b) {
    return a.age == b.age && a.row == b.row && a.column == b.column;
  }
  friend constexpr bool operator!=(const DraftPosition& a, const DraftPosition& b) {
    return !(a == b);
  }
};

inline constexpr std::uint8_t kExpNone = 0x00;
inline constexpr std::uint8_t kExpPantheon = 0x01;  // bit 0: Pantheon enabled
inline constexpr std::uint8_t kExpAgora = 0x02;     // bit 1: Agora enabled
inline constexpr std::uint8_t kExpBoth = 0x03;      // default (legacy Pantheon + Agora)

constexpr std::optional<DraftPosition> DecodeDraftPosition(
    std::int16_t position, bool has_agora = true) {
  const int age = position / 1000;
  const int row = (position % 1000) / 100;
  const int column = position % 100;
  if (age < 1 || age > 3 || row < 1) return std::nullopt;
  int minimum = 0;
  int maximum = 0;
  int step = 2;
  if (has_agora) {
    if (age == 1 && row <= 5) {
      minimum = 6 - row;
      maximum = 8 + row;
    } else if (age == 2 && row <= 5) {
      minimum = row;
      maximum = 14 - row;
    } else if (age == 3 && row <= 7) {
      const int distance = row > 4 ? row - 4 : 4 - row;
      minimum = distance + 3;
      maximum = 14 - minimum;
    } else {
      return std::nullopt;
    }
  } else {
    if (age == 1 && row <= 5) {
      minimum = 6 - row;
      maximum = 6 + row;
    } else if (age == 2 && row <= 5) {
      minimum = row;
      maximum = 12 - row;
    } else if (age == 3 && row <= 7) {
      if (row == 4) {
        minimum = 4;
        maximum = 8;
        step = 4;
      } else {
        const int distance = row > 4 ? row - 4 : 4 - row;
        minimum = distance + 2;
        maximum = 12 - minimum;
      }
    } else {
      return std::nullopt;
    }
  }
  if (column < minimum || column > maximum ||
      (column - minimum) % step != 0) {
    return std::nullopt;
  }
  return DraftPosition{static_cast<std::int8_t>(age),
                       static_cast<std::int8_t>(row),
                       static_cast<std::int8_t>(column)};
}

enum class Zone : std::uint8_t {
  kBox,
  kDeck,
  kSelection,
  kBoard,
  kDraftPool,
  kDiscard,
  kPlayerArea,
  kWonderFoundation,
  kConspiracyFoundation,
  kPantheon,
  kSenate,
  kExcluded,
  kCount,
};

enum class MaterialFlag : std::uint16_t {
  kFaceUp = 1U << 0,
  kConstructed = 1U << 1,
  kPrepared = 1U << 2,
  kTriggered = 1U << 3,
  kLocked = 1U << 4,
  kSnakeMarked = 1U << 5,
};

using MaterialFlags = std::uint16_t;
inline constexpr MaterialFlags kAllMaterialFlags =
    static_cast<MaterialFlags>(MaterialFlag::kFaceUp) |
    static_cast<MaterialFlags>(MaterialFlag::kConstructed) |
    static_cast<MaterialFlags>(MaterialFlag::kPrepared) |
    static_cast<MaterialFlags>(MaterialFlag::kTriggered) |
    static_cast<MaterialFlags>(MaterialFlag::kLocked) |
    static_cast<MaterialFlags>(MaterialFlag::kSnakeMarked);
inline constexpr MaterialFlags kPublicMaterialFlags =
    kAllMaterialFlags & ~static_cast<MaterialFlags>(MaterialFlag::kLocked);

struct MaterialPlacement {
  Zone zone = Zone::kBox;
  std::int16_t position = 0;
  std::int8_t owner = -1;
  std::uint8_t known_to = kKnownToNone;
  MaterialFlags flags = 0;
  friend constexpr bool operator==(const MaterialPlacement& a, const MaterialPlacement& b) {
    return a.zone == b.zone && a.position == b.position && a.owner == b.owner && a.known_to == b.known_to && a.flags == b.flags;
  }
  friend constexpr bool operator!=(const MaterialPlacement& a, const MaterialPlacement& b) {
    return !(a == b);
  }
};

struct PlayerState {
  std::int32_t coins = 0;
  std::int32_t astarte_coins = 0;
  friend constexpr bool operator==(const PlayerState& a, const PlayerState& b) {
    return a.coins == b.coins && a.astarte_coins == b.astarte_coins;
  }
  friend constexpr bool operator!=(const PlayerState& a, const PlayerState& b) {
    return !(a == b);
  }
};

enum class NodeKind : std::uint8_t {
  kAwaitingSetup,
  kChance,
  kSelectWonder,
  kTerminal,
  kChooseProgressToken,
  kSelectStartPlayer,
  kPlayerTurn,
  kChooseDiscardedBuilding,
  kChooseProgressTokenFromBox,
  kChooseAndPlaceDivinity,
  kChooseOpponentBuilding,
  kChooseConspiracy,
  kChooseConspireRemnantPosition,
  kTriggerPreparedConspiracy,
  kTriggerUnpreparedConspiracy,
  kChooseConspiratorAction,
  kSenateActionsLeft,
  kSenateActionsCenter,
  kSenateActionsRight,
  kPlaceInfluence,
  kPlaceInfluenceForced,
  kMoveInfluence,
  kChooseDivinityDeck,
  kChooseDivinityFromDeck,
  kChooseEnkiProgressToken,
  kPlaceSnakeToken,
  kTakeBuilding,
  kDiscardAgeCard,
  kDeconstructWonder,
  kConstructWonderWithDiscardedBuilding,
  kTakeUnconstructedWonder,
  kPlaceMinervaToken,
  kDiscardMilitaryToken,
  kApplyMilitaryToken,
  kChooseDivinityFromTopCards,
  kRemoveInfluence,
  kConstructBuildingFromBox,
  kConstructLastRowBuilding,
  kDiscardAvailableCardRequired,
  kDiscardAvailableCardOptional,
  kLockProgressToken,
  kMoveDecree,
  kSwapBuilding,
  kDestroyConstructedWonder,
  kResolveMilitaryStep,
  kEndMilitaryBatch,
  kCheckImmediateTerminal,
  kRevealDraftAfterConspiracyDiscard,
  kChoosePaymentPlan,
  kCount,
};

struct NodeFrame {
  NodeKind kind = NodeKind::kTerminal;
  Player actor = kTerminalPlayerId;
  NodeSource source = kNoNodeSource;
  friend constexpr bool operator==(const NodeFrame& a, const NodeFrame& b) {
    return a.kind == b.kind && a.actor == b.actor && a.source == b.source;
  }
  friend constexpr bool operator!=(const NodeFrame& a, const NodeFrame& b) {
    return !(a == b);
  }
};

enum class MilitaryTokenState : std::uint8_t {
  kAvailable,
  kDiscarded,
  kApplied,
  kCount,
};

struct GlobalTracks {
  std::int8_t age = 0;
  Player game_start_player = kInvalidPlayer;
  Player age_start_player = kInvalidPlayer;
  std::int8_t conflict_position = 0;
  std::optional<std::int8_t> minerva_position;
  std::array<MilitaryTokenState, 4> military_tokens{};
  friend constexpr bool operator==(const GlobalTracks& a, const GlobalTracks& b) {
    return a.age == b.age && a.game_start_player == b.game_start_player && a.age_start_player == b.age_start_player && a.conflict_position == b.conflict_position && a.minerva_position == b.minerva_position && a.military_tokens == b.military_tokens;
  }
  friend constexpr bool operator!=(const GlobalTracks& a, const GlobalTracks& b) {
    return !(a == b);
  }
};

enum class TerminalReason : std::uint8_t {
  kNone,
  kMilitary,
  kScientific,
  kPolitical,
  kCivilian,
  kDraw,
  kCount,
};

struct TerminalResult {
  TerminalReason reason = TerminalReason::kDraw;
  Player winner = kInvalidPlayer;
  friend constexpr bool operator==(const TerminalResult& a, const TerminalResult& b) {
    return a.reason == b.reason && a.winner == b.winner;
  }
  friend constexpr bool operator!=(const TerminalResult& a, const TerminalResult& b) {
    return !(a == b);
  }
};

enum class VisibleEventKind : std::uint8_t {
  kObservedAction,
  kPrivateActionOccurred,
  kMaterialDiscovered,
  kCount,
};

struct VisibleEvent {
  VisibleEventKind kind = VisibleEventKind::kPrivateActionOccurred;
  Player actor = kInvalidPlayer;
  Action action = kInvalidAction;
  MaterialIndex material = kNoMaterialIndex;
  Zone zone = Zone::kBox;
  std::int16_t position = 0;
  std::int8_t owner = -1;
  MaterialFlags flags = 0;
  friend constexpr bool operator==(const VisibleEvent& a, const VisibleEvent& b) {
    return a.kind == b.kind && a.actor == b.actor && a.action == b.action && a.material == b.material && a.zone == b.zone && a.position == b.position && a.owner == b.owner && a.flags == b.flags;
  }
  friend constexpr bool operator!=(const VisibleEvent& a, const VisibleEvent& b) {
    return !(a == b);
  }
};

struct PendingShuffle {
  ChanceScope scope = ChanceScope::kSetupWonderInitialPool;
  std::uint32_t invocation_index = 0;
  std::vector<MaterialIndex> initial_candidates;
  std::vector<MaterialIndex> outcome;
  std::vector<MaterialIndex> remaining;
  NodeFrame continuation;
  TerminalResult continuation_terminal;
  Player owner = kInvalidPlayer;
  friend bool operator==(const PendingShuffle& a, const PendingShuffle& b) {
    return std::tie(a.scope, a.invocation_index, a.initial_candidates, a.outcome, a.remaining, a.continuation, a.continuation_terminal, a.owner) == std::tie(b.scope, b.invocation_index, b.initial_candidates, b.outcome, b.remaining, b.continuation, b.continuation_terminal, b.owner);
  }
  friend bool operator!=(const PendingShuffle& a, const PendingShuffle& b) {
    return !(a == b);
  }
};

struct PendingTurn {
  Player actor = kInvalidPlayer;
  bool extra_turn = false;
  friend constexpr bool operator==(const PendingTurn& a, const PendingTurn& b) {
    return a.actor == b.actor && a.extra_turn == b.extra_turn;
  }
  friend constexpr bool operator!=(const PendingTurn& a, const PendingTurn& b) {
    return !(a == b);
  }
};

struct DuelStateData {
  NodeFrame current;
  std::vector<NodeFrame> pending;
  std::array<PlayerState, 2> players{};
  std::array<MaterialPlacement, generated::kMaterialCount> materials{};
  std::array<std::array<std::uint8_t, 6>, 2> senate_influence{};
  std::array<std::uint8_t, 2> senate_reserve{{12, 12}};
  GlobalTracks tracks;
  TerminalResult terminal;
  std::array<std::vector<VisibleEvent>, 2> visible_history;
  std::array<std::uint32_t, kChanceScopeCount> chance_invocation_counters{};
  std::optional<PendingShuffle> pending_shuffle;
  std::optional<PendingTurn> pending_turn;
  bool may_trigger_prepared_conspiracy = false;
  generated::BuildingType pending_opponent_building_type =
      generated::BuildingType::kNone;
  std::uint8_t expansion_mask = kExpBoth;

  constexpr bool has_pantheon() const {
    return (expansion_mask & kExpPantheon) != 0;
  }
  constexpr bool has_agora() const {
    return (expansion_mask & kExpAgora) != 0;
  }

  friend bool operator==(const DuelStateData& a, const DuelStateData& b) {
    return std::tie(a.current, a.pending, a.players, a.materials, a.senate_influence, a.senate_reserve, a.tracks, a.terminal, a.visible_history, a.chance_invocation_counters, a.pending_shuffle, a.pending_turn, a.may_trigger_prepared_conspiracy, a.pending_opponent_building_type, a.expansion_mask) == std::tie(b.current, b.pending, b.players, b.materials, b.senate_influence, b.senate_reserve, b.tracks, b.terminal, b.visible_history, b.chance_invocation_counters, b.pending_shuffle, b.pending_turn, b.may_trigger_prepared_conspiracy, b.pending_opponent_building_type, b.expansion_mask);
  }
  friend bool operator!=(const DuelStateData& a, const DuelStateData& b) {
    return !(a == b);
  }
};

inline constexpr std::size_t kMaxPendingNodes = 32;
inline constexpr int kObservationHeaderWidth =
    42 + static_cast<int>(kMaxPendingNodes) * 3;
inline constexpr int kPlacementTensorWidth = 6;
inline constexpr int kVisibleEventTensorWidth = 14;
inline constexpr int kObservationTensorSize =
    kObservationHeaderWidth +
    generated::kMaterialCount * kPlacementTensorWidth;
inline constexpr int kInformationStateTensorSize =
    kObservationTensorSize + kMaxVisibleEvents * kVisibleEventTensorWidth;

namespace testing {
class DuelFixtureBuilder;
}

class DuelGame;
class DuelBeliefSampler;
class DuelHeuristic;
class DuelState;

std::uint64_t KnowledgeHash(const DuelState& state, Player viewer);

class DuelState final : public State {
 public:

  explicit DuelState(std::uint8_t expansion_mask = kExpBoth);
  explicit DuelState(DuelStateData data, bool validate = true);
  const DuelStateData& Data() const { return data_; }
  DuelStateData& MutableData() { InvalidateLegalActions(); return data_; }
  void ResetToInitial();
  void ResetToInitial(std::uint8_t expansion_mask);
  bool HasPantheon() const { return data_.has_pantheon(); }
  bool HasAgora() const { return data_.has_agora(); }
  std::uint8_t ExpansionMask() const { return data_.expansion_mask; }
  void SetRecordVisibleHistory(bool enable) { record_visible_history_ = enable; }
  bool RecordVisibleHistory() const { return record_visible_history_; }
  explicit DuelState(std::shared_ptr<const Game> game,
                     std::uint8_t expansion_mask = kExpBoth);

  Player CurrentPlayer() const override;
  std::vector<Action> LegalActions() const override;
  ActionsAndProbs ChanceOutcomes() const override;
  std::string ActionToString(Player player, Action action) const override;
  std::string ToString() const override;
  bool IsTerminal() const override;
  const TerminalResult& Terminal() const { return data_.terminal; }
  int Age() const { return data_.tracks.age; }
  NodeKind CurrentNodeKind() const { return data_.current.kind; }
  std::vector<double> Returns() const override;
  std::unique_ptr<State> Clone() const override;
  std::optional<ChanceDescriptor> CurrentChanceDescriptor() const;
  std::vector<ChanceInvocation> ChanceInvocationsSince(
      std::size_t cursor) const;
  std::uint32_t InvocationCount(ChanceScope scope) const;
  bool ChanceLedgerEnabled() const;
  std::unique_ptr<DuelState> ReplayChanceTape(
      const std::vector<ChanceTapeEntry>& tape) const;

 private:
  DuelState(std::shared_ptr<const Game> game, bool enable_chance_ledger,
            std::uint8_t expansion_mask = kExpBoth);
  DuelState(std::shared_ptr<const Game> game, DuelStateData data,
            std::vector<State::PlayerAction> history, int move_number,
            bool enable_chance_ledger = false,
            std::vector<ChanceInvocation> chance_ledger = {});
  static void ValidateData(const DuelStateData& data);
  std::uint64_t InformationStateCanonicalHash(Player player) const;
  std::vector<Action> ComputeLegalActions() const;
  void InvalidateLegalActions();
  void StartShuffle(ChanceScope scope,
                    std::vector<MaterialIndex> candidates,
                    NodeFrame continuation, TerminalResult continuation_terminal,
                    Player owner = kInvalidPlayer);
  void FinishShuffle(PendingShuffle completed);
  void FinishSetupShuffle(const PendingShuffle& completed);
  void DoApplyAction(Action action) override;

  DuelStateData data_;
  mutable std::bitset<kNumDistinctActions> legal_action_cache_;
  mutable std::vector<Action> legal_actions_cache_;
  mutable bool legal_action_cache_valid_ = false;
  mutable std::array<std::uint64_t, 2> knowledge_hash_cache_{};
  mutable std::bitset<2> knowledge_hash_cache_valid_;
  bool chance_ledger_enabled_ = false;
  bool record_visible_history_ = false;
  std::vector<ChanceInvocation> chance_ledger_;

  friend class DuelGame;
  friend class DuelBeliefSampler;
  friend class DuelHeuristic;
  friend std::uint64_t KnowledgeHash(const DuelState&, Player);
  friend class testing::DuelFixtureBuilder;
};

}

#endif
