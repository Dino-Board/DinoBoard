#include "swd_core.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "swd_core_rules.h"

#include "swd_spiel_shim.h"

namespace board_ai::sevenwondersduel::core {
namespace {


constexpr std::array<ChanceScopeDefinition, kChanceScopeCount>
    kChanceScopes{{
        {ChanceScope::kSetupWonderInitialPool, "wonder", "deck",
         "setup_initial_pool"},
        {ChanceScope::kSetupWonderSelectedPool, "wonder", "selection",
         "setup_selected_pool"},
        {ChanceScope::kSetupWonderRound1, "wonder", "selection1",
         "setup_draft_round_1"},
        {ChanceScope::kSetupWonderRound2, "wonder", "selection2",
         "setup_draft_round_2"},
        {ChanceScope::kSetupSenatorDeck, "building", "senators",
         "setup_senator_deck"},
        {ChanceScope::kSetupAge1Base, "building", "age1",
         "setup_age_base"},
        {ChanceScope::kSetupAge1Senators, "building", "age1",
         "setup_add_senators"},
        {ChanceScope::kSetupAge2Base, "building", "age2",
         "setup_age_base"},
        {ChanceScope::kSetupAge2Senators, "building", "age2",
         "setup_add_senators"},
        {ChanceScope::kSetupAge3Base, "building", "age3",
         "setup_age_base"},
        {ChanceScope::kSetupGrandTemples, "building", "grandtemples",
         "setup_grand_temples"},
        {ChanceScope::kSetupAge3GrandTemples, "building", "age3",
         "setup_add_grand_temples"},
        {ChanceScope::kSetupAge3Senators, "building", "age3",
         "setup_add_senators"},
        {ChanceScope::kSetupProgressInitialPool, "progress_token", "deck",
         "setup_initial_pool"},
        {ChanceScope::kSetupProgressBoard, "progress_token", "board",
         "setup_board"},
        {ChanceScope::kSetupMythologyDeck1, "divinity", "mythology1",
         "setup_mythology_deck"},
        {ChanceScope::kSetupMythologyDeck2, "divinity", "mythology2",
         "setup_mythology_deck"},
        {ChanceScope::kSetupMythologyDeck3, "divinity", "mythology3",
         "setup_mythology_deck"},
        {ChanceScope::kSetupMythologyDeck4, "divinity", "mythology4",
         "setup_mythology_deck"},
        {ChanceScope::kSetupMythologyDeck5, "divinity", "mythology5",
         "setup_mythology_deck"},
        {ChanceScope::kSetupMythologyTokenInitialPool, "mythology_token",
         "deck", "setup_initial_pool"},
        {ChanceScope::kSetupMythologyTokenBoard, "mythology_token", "board",
         "setup_board"},
        {ChanceScope::kSetupOfferingTokenBoard, "offering_token", "board",
         "setup_board"},
        {ChanceScope::kSetupDecreeInitialPool, "decree", "deck",
         "setup_initial_pool"},
        {ChanceScope::kSetupDecreeBoard, "decree", "board", "setup_board"},
        {ChanceScope::kSetupConspiracyDeck, "conspiracy", "deck",
         "setup_initial_pool"},
        {ChanceScope::kGreatLibraryBox, "progress_token", "box",
         "great_library"},
        {ChanceScope::kGreatLibrarySelection, "progress_token", "selection",
         "great_library"},
        {ChanceScope::kEnkiBox, "progress_token", "box", "enki"},
        {ChanceScope::kObscurantismSelection, "progress_token", "selection",
         "obscurantism"},
        {ChanceScope::kEspionageSelection, "progress_token", "selection",
         "espionage"},
    }};

constexpr std::int16_t EncodeDraftPosition(int age, int row, int column) {
  return static_cast<std::int16_t>(age * 1000 + row * 100 + column);
}

bool ValidScope(ChanceScope scope) {
  return static_cast<std::size_t>(scope) < kChanceScopeCount;
}


struct ProjectedPlacement {
  std::uint16_t material = 0;
  Zone zone = Zone::kBox;
  std::int16_t position = 0;
  std::int8_t owner = -1;
  MaterialFlags flags = 0;

  friend bool operator<(const ProjectedPlacement& left,
                        const ProjectedPlacement& right) {
    return std::tie(left.zone, left.owner, left.position, left.flags,
                    left.material) <
           std::tie(right.zone, right.owner, right.position, right.flags,
                    right.material);
  }
};

void CheckPlayer(Player player) {
  SPIEL_CHECK_GE(player, 0);
  SPIEL_CHECK_LT(player, 2);
}

std::int32_t CoinBalance(std::int64_t coins) {
  SPIEL_CHECK_GE(coins, 0);
  SPIEL_CHECK_LE(coins, std::numeric_limits<std::int32_t>::max());
  return static_cast<std::int32_t>(coins);
}

std::int64_t SpendableCoins(const DuelStateData& data, Player player) {
  CheckPlayer(player);
  return static_cast<std::int64_t>(data.players[player].coins) +
         data.players[player].astarte_coins;
}

void SpendCoins(DuelStateData& data, Player player, int amount) {
  CheckPlayer(player);
  SPIEL_CHECK_GE(amount, 0);
  SPIEL_CHECK_GE(SpendableCoins(data, player), amount);
  const int treasury = std::min(data.players[player].coins, amount);
  data.players[player].coins -= treasury;
  data.players[player].astarte_coins -= amount - treasury;
}


bool IsPlayer(Player player) {
  return player == 0 || player == 1;
}

std::vector<MaterialIndex> Materials(MaterialKind kind) {
  const std::size_t category = static_cast<std::size_t>(kind);
  std::vector<MaterialIndex> materials;
  materials.reserve(generated::kMaterialCategoryCounts[category]);
  const std::size_t begin = kMaterialOffsets[category];
  const std::size_t end = begin + generated::kMaterialCategoryCounts[category];
  for (std::size_t index = begin; index < end; ++index) {
    materials.push_back(static_cast<MaterialIndex>(index));
  }
  return materials;
}

bool IsMaterialEnabled(const DuelStateData& data, MaterialIndex material) {
  const auto ref = ToMaterialRef(material);
  SPIEL_CHECK_TRUE(ref.has_value());
  switch (ref->kind) {
    case MaterialKind::kWonder:
      if (ref->id >= 13 && ref->id <= 14) return data.has_agora();
      if (ref->id >= 15 && ref->id <= 16) return data.has_pantheon();
      return true;
    case MaterialKind::kBuilding: {
      const int age = generated::kBuildings[ref->id - 1].age;
      if (age <= 3) return true;
      if (age == 4) return !data.has_pantheon();
      if (age == 5) return data.has_agora();
      if (age == 6) return data.has_pantheon();
      return false;
    }
    case MaterialKind::kProgress:
      if (ref->id >= 11 && ref->id <= 12) return data.has_agora();
      if (ref->id >= 13 && ref->id <= 15) return data.has_pantheon();
      return true;
    case MaterialKind::kDivinity:
    case MaterialKind::kMythology:
    case MaterialKind::kOffering:
      return data.has_pantheon();
    case MaterialKind::kConspiracy:
    case MaterialKind::kDecree:
      return data.has_agora();
    case MaterialKind::kCount:
      break;
  }
  return false;
}

std::vector<MaterialIndex> EnabledMaterials(const DuelStateData& data,
                                            MaterialKind kind) {
  std::vector<MaterialIndex> materials;
  for (MaterialIndex material : Materials(kind)) {
    if (IsMaterialEnabled(data, material)) materials.push_back(material);
  }
  return materials;
}

std::vector<MaterialIndex> BuildingsByAge(int age) {
  std::vector<MaterialIndex> materials;
  for (std::size_t index = 0; index < generated::kBuildings.size(); ++index) {
    if (generated::kBuildings[index].age == age) {
      materials.push_back(static_cast<MaterialIndex>(
          kMaterialOffsets[static_cast<std::size_t>(MaterialKind::kBuilding)] +
          index));
    }
  }
  return materials;
}

std::vector<MaterialIndex> DivinitiesByType(int type) {
  std::vector<MaterialIndex> materials;
  for (std::size_t index = 0; index < generated::kDivinities.size(); ++index) {
    if (generated::kDivinities[index].type == type) {
      materials.push_back(static_cast<MaterialIndex>(
          kMaterialOffsets[static_cast<std::size_t>(MaterialKind::kDivinity)] +
          index));
    }
  }
  return materials;
}

std::vector<MaterialIndex> OrderedPlacements(
    const DuelStateData& data, MaterialKind kind, Zone zone) {
  std::vector<MaterialIndex> materials;
  for (MaterialIndex material : Materials(kind)) {
    if (data.materials[material].zone == zone) materials.push_back(material);
  }
  std::sort(materials.begin(), materials.end(), [&](MaterialIndex left,
                                                     MaterialIndex right) {
    return std::tie(data.materials[left].position, left) >
           std::tie(data.materials[right].position, right);
  });
  return materials;
}

std::vector<MaterialIndex> PlacedBuildings(
    const DuelStateData& data, Zone zone,
    const std::function<bool(const generated::BuildingData&)>& predicate) {
  std::vector<MaterialIndex> materials;
  const std::size_t offset =
      kMaterialOffsets[static_cast<std::size_t>(MaterialKind::kBuilding)];
  for (std::size_t index = 0; index < generated::kBuildings.size(); ++index) {
    const MaterialIndex material = static_cast<MaterialIndex>(offset + index);
    if (data.materials[material].zone == zone &&
        predicate(generated::kBuildings[index])) {
      materials.push_back(material);
    }
  }
  std::sort(materials.begin(), materials.end(), [&](MaterialIndex left,
                                                     MaterialIndex right) {
    return std::tie(data.materials[left].position, left) >
           std::tie(data.materials[right].position, right);
  });
  return materials;
}

void PlaceOrder(DuelStateData& data,
                const std::vector<MaterialIndex>& materials, Zone zone,
                int highest_position, std::uint8_t known_to = kKnownToNone,
                MaterialFlags flags = 0) {
  for (std::size_t index = 0; index < materials.size(); ++index) {
    data.materials[materials[index]] = {
        zone, static_cast<std::int16_t>(highest_position - index), -1,
        known_to, flags};
  }
}

const std::array<std::vector<std::vector<int>>, 3>& AgoraRows() {
  static const std::array<std::vector<std::vector<int>>, 3> rows{{
      {{5, 7, 9}, {4, 6, 8, 10}, {3, 5, 7, 9, 11},
       {2, 4, 6, 8, 10, 12}, {1, 3, 5, 7, 9, 11, 13}},
      {{1, 3, 5, 7, 9, 11, 13}, {2, 4, 6, 8, 10, 12},
       {3, 5, 7, 9, 11}, {4, 6, 8, 10}, {5, 7, 9}},
      {{6, 8}, {5, 7, 9}, {4, 6, 8, 10}, {3, 5, 7, 9, 11},
       {4, 6, 8, 10}, {5, 7, 9}, {6, 8}},
  }};
  return rows;
}

const std::array<std::vector<std::vector<int>>, 3>& BaseRows() {
  static const std::array<std::vector<std::vector<int>>, 3> rows{{
      {{5, 7}, {4, 6, 8}, {3, 5, 7, 9},
       {2, 4, 6, 8, 10}, {1, 3, 5, 7, 9, 11}},
      {{1, 3, 5, 7, 9, 11}, {2, 4, 6, 8, 10},
       {3, 5, 7, 9}, {4, 6, 8}, {5, 7}},
      {{5, 7}, {4, 6, 8}, {3, 5, 7, 9}, {4, 8},
       {3, 5, 7, 9}, {4, 6, 8}, {5, 7}},
  }};
  return rows;
}

const std::array<std::vector<std::vector<int>>, 3>& DraftRows(bool has_agora) {
  return has_agora ? AgoraRows() : BaseRows();
}

std::vector<std::int16_t> DraftPositionsTopToBottom(int age, bool has_agora) {
  const auto& rows = DraftRows(has_agora).at(age - 1);
  std::vector<std::int16_t> positions;
  for (auto row = rows.rbegin(); row != rows.rend(); ++row) {
    const int row_number = static_cast<int>(rows.rend() - row);
    for (auto column = row->rbegin(); column != row->rend(); ++column) {
      positions.push_back(EncodeDraftPosition(age, row_number, *column));
    }
  }
  return positions;
}

std::optional<std::int16_t> DraftPositionForTokenSlot(int age, int slot,
                                                      bool has_agora) {
  if (age < 1 || age > 3 || slot < 0) return std::nullopt;
  const auto& rows = DraftRows(has_agora)[age - 1];
  int remaining = slot;
  for (std::size_t row = 0; row < rows.size(); ++row) {
    if (remaining < static_cast<int>(rows[row].size())) {
      return EncodeDraftPosition(age, static_cast<int>(row) + 1,
                                 rows[row][remaining]);
    }
    remaining -= rows[row].size();
  }
  return std::nullopt;
}

std::optional<int> DraftSlotForPosition(int age, std::int16_t position,
                                        bool has_agora) {
  if (age < 1 || age > 3) return std::nullopt;
  const auto& rows = DraftRows(has_agora)[age - 1];
  int slot = 0;
  for (std::size_t row = 0; row < rows.size(); ++row) {
    for (int column : rows[row]) {
      if (EncodeDraftPosition(age, static_cast<int>(row) + 1, column) ==
          position) {
        return slot;
      }
      ++slot;
    }
  }
  return std::nullopt;
}

std::optional<MaterialIndex> DraftBuildingAtSlot(const DuelStateData& data,
                                                 int slot) {
  const auto position =
      DraftPositionForTokenSlot(data.tracks.age, slot, data.has_agora());
  if (!position) return std::nullopt;
  for (MaterialIndex material : Materials(MaterialKind::kBuilding)) {
    const MaterialPlacement& placement = data.materials[material];
    if (placement.zone == Zone::kDraftPool &&
        placement.position == *position) {
      return material;
    }
  }
  return std::nullopt;
}

void PlaceDraft(DuelStateData& data, int age,
                const std::vector<MaterialIndex>& materials) {
  const std::vector<std::int16_t> positions =
      DraftPositionsTopToBottom(age, data.has_agora());
  SPIEL_CHECK_EQ(materials.size(), positions.size());
  for (std::size_t index = 0; index < materials.size(); ++index) {
    const int row = (positions[index] % 1000) / 100;
    const bool face_up =
        age == 1 && data.expansion_mask != kExpNone && row % 2 == 1;
    data.materials[materials[index]] = {
        Zone::kDraftPool, positions[index], -1,
        face_up ? kKnownToBoth : kKnownToNone,
        face_up ? static_cast<MaterialFlags>(MaterialFlag::kFaceUp)
                : static_cast<MaterialFlags>(0)};
  }
}

void CheckUniqueMaterials(const std::vector<MaterialIndex>& materials) {
  SPIEL_CHECK_LE(materials.size(), kMaxChanceOutcomes);
  std::set<MaterialIndex> unique;
  for (MaterialIndex material : materials) {
    SPIEL_CHECK_LT(material, generated::kMaterialCount);
    SPIEL_CHECK_TRUE(unique.insert(material).second);
  }
}

std::vector<MaterialIndex> Prefix(const std::vector<MaterialIndex>& materials,
                                  std::size_t count) {
  SPIEL_CHECK_LE(count, materials.size());
  return {materials.begin(), materials.begin() + count};
}

std::vector<MaterialIndex> Suffix(const std::vector<MaterialIndex>& materials,
                                  std::size_t start) {
  SPIEL_CHECK_LE(start, materials.size());
  return {materials.begin() + start, materials.end()};
}

void Append(std::vector<MaterialIndex>& destination,
            const std::vector<MaterialIndex>& source) {
  destination.insert(destination.end(), source.begin(), source.end());
}

Action SelectWonderAction(MaterialIndex material) {
  const auto ref = ToMaterialRef(material);
  SPIEL_CHECK_TRUE(ref.has_value());
  SPIEL_CHECK_TRUE(ref->kind == MaterialKind::kWonder);
  const auto action = generated::EncodeAction(
      {generated::ActionKind::kSelectWonder,
       {{ref->id, generated::kUnusedArgument, generated::kUnusedArgument,
         generated::kUnusedArgument}},
       1});
  SPIEL_CHECK_TRUE(action.has_value());
  return *action;
}

Action EncodePlayerAction(generated::ActionKind kind,
                          std::initializer_list<std::int16_t> arguments) {
  generated::CanonicalAction canonical{
      kind,
      {{generated::kUnusedArgument, generated::kUnusedArgument,
        generated::kUnusedArgument, generated::kUnusedArgument}},
      static_cast<std::uint8_t>(arguments.size())};
  std::copy(arguments.begin(), arguments.end(), canonical.arguments.begin());
  const auto action = generated::EncodeAction(canonical);
  SPIEL_CHECK_TRUE(action.has_value());
  return *action;
}

MaterialIndex Material(MaterialKind kind, std::int16_t id) {
  const auto material = ToMaterialIndex({kind, id});
  SPIEL_CHECK_TRUE(material.has_value());
  return *material;
}

bool HasFlag(const MaterialPlacement& placement, MaterialFlag flag) {
  return (placement.flags & static_cast<MaterialFlags>(flag)) != 0;
}

bool IsConstructedBy(const DuelStateData& data, MaterialIndex material,
                     Player player) {
  const MaterialPlacement& placement = data.materials[material];
  return placement.zone == Zone::kPlayerArea && placement.owner == player &&
         HasFlag(placement, MaterialFlag::kConstructed);
}

bool IsOwnedBy(const DuelStateData& data, MaterialIndex material,
               Player player) {
  const MaterialPlacement& placement = data.materials[material];
  return placement.zone == Zone::kPlayerArea && placement.owner == player;
}

struct PlayerActionDescriptor {
  int kind = 0;
  std::uint8_t argument_count = 0;
  std::array<std::int16_t, 4> arguments{};
};

std::optional<PlayerActionDescriptor> DecodePlayerAction(Action action) {
  if (const generated::CanonicalAction* canonical =
          generated::DecodeAction(action)) {
    return PlayerActionDescriptor{static_cast<int>(canonical->kind),
                                  canonical->argument_count,
                                  canonical->arguments};
  }
  const std::optional<generated::Resource> payment =
      DecodePaymentAction(action);
  if (!payment) return std::nullopt;
  PlayerActionDescriptor descriptor;
  descriptor.kind = generated::kActionFamilyCount;
  descriptor.argument_count = 1;
  descriptor.arguments.fill(generated::kUnusedArgument);
  descriptor.arguments[0] = static_cast<std::int16_t>(*payment);
  return descriptor;
}

std::string_view PaymentResourceName(generated::Resource resource) {
  constexpr std::array<std::string_view, kInternalPaymentActionCount> names{{
      "coin", "clay", "wood", "stone", "glass", "papyrus"}};
  const std::size_t index = static_cast<std::size_t>(resource);
  SPIEL_CHECK_LT(index, names.size());
  return names[index];
}

void ApplyConstructionPayment(DuelStateData& data, Player actor,
                              const rules::PaymentPlan& payment) {
  SpendCoins(data, actor, payment.coin_cost);
  const Player opponent = 1 - actor;
  if (payment.trade_cost > 0 &&
      IsOwnedBy(data, Material(MaterialKind::kProgress, 3), opponent)) {
    data.players[opponent].coins = CoinBalance(
        static_cast<std::int64_t>(data.players[opponent].coins) +
        payment.trade_cost);
  }
}

void ApplyUrbanismReward(DuelStateData& data, Player actor,
                         const rules::PaymentPlan& payment) {
  if (!payment.chain_free ||
      !IsOwnedBy(data, Material(MaterialKind::kProgress, 10), actor)) {
    return;
  }
  data.players[actor].coins = CoinBalance(
      static_cast<std::int64_t>(data.players[actor].coins) + 4);
}

void AppendPublicAction(DuelStateData& data, Player actor, Action action) {
  for (Player player = 0; player < 2; ++player) {
    data.visible_history[player].push_back(
        {VisibleEventKind::kObservedAction, actor, action, kNoMaterialIndex});
  }
}

void AppendPrivateAction(DuelStateData& data, Player actor, Action action,
                         Zone public_zone = Zone::kBox,
                         std::int16_t public_position = 0) {
  data.visible_history[actor].push_back(
      {VisibleEventKind::kObservedAction, actor, action, kNoMaterialIndex});
  data.visible_history[1 - actor].push_back(
      {VisibleEventKind::kPrivateActionOccurred, actor, kInvalidAction,
       kNoMaterialIndex, public_zone, public_position});
}

void AppendDiscovery(DuelStateData& data, Player actor,
                     MaterialIndex material) {
  const MaterialPlacement& placement = data.materials[material];
  SPIEL_CHECK_EQ(placement.known_to, kKnownToBoth);
  for (Player player = 0; player < 2; ++player) {
    data.visible_history[player].push_back(
        {VisibleEventKind::kMaterialDiscovered, actor, kInvalidAction,
         material, placement.zone, placement.position, placement.owner,
         static_cast<MaterialFlags>(placement.flags & kPublicMaterialFlags)});
  }
}

void AppendPrivateDiscovery(DuelStateData& data, Player owner,
                            MaterialIndex material) {
  const MaterialPlacement& placement = data.materials[material];
  SPIEL_CHECK_TRUE((placement.known_to & KnownToPlayer(owner)) != 0);
  data.visible_history[owner].push_back(
      {VisibleEventKind::kMaterialDiscovered, kChancePlayerId, kInvalidAction,
       material, placement.zone, placement.position, placement.owner,
       static_cast<MaterialFlags>(placement.flags & kPublicMaterialFlags)});
}

void AppendInitialPublicDiscoveries(DuelStateData& data) {
  for (MaterialIndex material = 0; material < data.materials.size();
       ++material) {
    if (data.materials[material].zone != Zone::kExcluded &&
        data.materials[material].known_to == kKnownToBoth) {
      AppendDiscovery(data, kChancePlayerId, material);
    }
  }
}

int OwnedWonderCount(const DuelStateData& data, Player player) {
  int count = 0;
  for (std::int16_t id = 1;
       id <= static_cast<std::int16_t>(generated::kWonders.size()); ++id) {
    const MaterialPlacement& placement =
        data.materials[Material(MaterialKind::kWonder, id)];
    if (placement.zone == Zone::kPlayerArea && placement.owner == player) {
      ++count;
    }
  }
  return count;
}

int ConstructedWonderCount(const DuelStateData& data, Player player) {
  int count = 0;
  for (std::int16_t id = 1;
       id <= static_cast<std::int16_t>(generated::kWonders.size()); ++id) {
    if (IsConstructedBy(data, Material(MaterialKind::kWonder, id), player)) {
      ++count;
    }
  }
  return count;
}

std::int16_t NextWonderPosition(const DuelStateData& data, Player player) {
  std::array<bool, 9> occupied{};
  for (MaterialIndex material : Materials(MaterialKind::kWonder)) {
    const MaterialPlacement& placement = data.materials[material];
    if (placement.zone == Zone::kPlayerArea && placement.owner == player &&
        placement.position >= 1 && placement.position <= 8) {
      occupied[placement.position] = true;
    }
  }
  for (std::int16_t position = 1; position <= 8; ++position) {
    if (!occupied[position]) return position;
  }
  SpielFatalError("No available wonder position");
  return 0;
}

int SelectedWonderCount(const DuelStateData& data) {
  return OwnedWonderCount(data, 0) + OwnedWonderCount(data, 1);
}

void AssignWonder(DuelStateData& data, MaterialIndex material, Player owner,
                  bool automatic) {
  data.materials[material] = {
      Zone::kPlayerArea,
      static_cast<std::int16_t>(OwnedWonderCount(data, owner) + 1),
      static_cast<std::int8_t>(owner), kKnownToBoth,
      static_cast<MaterialFlags>(MaterialFlag::kFaceUp)};
  if (automatic) AppendDiscovery(data, owner, material);
}

void RevealSecondWonderRound(DuelStateData& data) {
  for (std::int16_t id = 1;
       id <= static_cast<std::int16_t>(generated::kWonders.size()); ++id) {
    const MaterialIndex material = Material(MaterialKind::kWonder, id);
    MaterialPlacement& placement = data.materials[material];
    if (placement.zone == Zone::kSelection &&
        placement.known_to == kKnownToNone) {
      placement.known_to = kKnownToBoth;
      placement.flags |= static_cast<MaterialFlags>(MaterialFlag::kFaceUp);
      AppendDiscovery(data, kChancePlayerId, material);
    }
  }
}

void RevealOddRows(DuelStateData& data, int age) {
  for (std::int16_t id = 1;
       id <= static_cast<std::int16_t>(generated::kBuildings.size()); ++id) {
    const MaterialIndex material = Material(MaterialKind::kBuilding, id);
    MaterialPlacement& placement = data.materials[material];
    if (placement.zone != Zone::kDraftPool) continue;
    const auto position =
        DecodeDraftPosition(placement.position, data.has_agora());
    if (!position || position->age != age || position->row % 2 == 0 ||
        placement.known_to == kKnownToBoth) {
      continue;
    }
    placement.known_to = kKnownToBoth;
    placement.flags |= static_cast<MaterialFlags>(MaterialFlag::kFaceUp);
    AppendDiscovery(data, kChancePlayerId, material);
  }
}

void RevealAvailableDraft(DuelStateData& data) {
  for (MaterialIndex material :
       rules::AvailableDraftBuildings(data, data.tracks.age)) {
    MaterialPlacement& placement = data.materials[material];
    if (placement.known_to == kKnownToBoth &&
        HasFlag(placement, MaterialFlag::kFaceUp)) {
      continue;
    }
    placement.known_to = kKnownToBoth;
    placement.flags |= static_cast<MaterialFlags>(MaterialFlag::kFaceUp);
    AppendDiscovery(data, kChancePlayerId, material);
  }
}

std::vector<MaterialIndex> MythologySelectionCandidates(
    const DuelStateData& data, Player player) {
  std::vector<MaterialIndex> candidates;
  std::array<bool, 3> positions{};
  int type = 0;
  for (MaterialIndex material : Materials(MaterialKind::kDivinity)) {
    const MaterialPlacement& placement = data.materials[material];
    if (placement.zone != Zone::kSelection || placement.position <= 1700 ||
        placement.position > 1702) {
      continue;
    }
    SPIEL_CHECK_EQ(placement.owner, -1);
    SPIEL_CHECK_TRUE(
        (placement.known_to & KnownToPlayer(player)) != 0);
    SPIEL_CHECK_EQ(placement.flags, 0);
    const auto ref = ToMaterialRef(material);
    SPIEL_CHECK_TRUE(ref.has_value());
    const int candidate_type = generated::kDivinities[ref->id - 1].type;
    SPIEL_CHECK_GE(candidate_type, 1);
    SPIEL_CHECK_LE(candidate_type, 5);
    if (type == 0) {
      type = candidate_type;
    } else {
      SPIEL_CHECK_EQ(candidate_type, type);
    }
    const int position = placement.position - 1700;
    SPIEL_CHECK_TRUE(!positions[position]);
    positions[position] = true;
    candidates.push_back(material);
  }
  std::sort(candidates.begin(), candidates.end(), [&](MaterialIndex left,
                                                       MaterialIndex right) {
    return std::tie(data.materials[left].position, left) >
           std::tie(data.materials[right].position, right);
  });
  SPIEL_CHECK_LE(candidates.size(), 2);
  for (std::size_t position = 1; position <= candidates.size(); ++position) {
    SPIEL_CHECK_TRUE(positions[position]);
  }
  return candidates;
}

bool HasEmptyPantheonSpace(const DuelStateData& data) {
  std::array<bool, 7> occupied{};
  for (MaterialIndex material : Materials(MaterialKind::kDivinity)) {
    const MaterialPlacement& placement = data.materials[material];
    if (placement.zone == Zone::kPantheon && placement.position >= 1 &&
        placement.position <= 6) {
      occupied[placement.position] = true;
    }
  }
  return std::find(occupied.begin() + 1, occupied.end(), false) !=
         occupied.end();
}

void EndGame(DuelStateData& data, TerminalReason reason, Player winner) {
  data.current = {NodeKind::kTerminal, kTerminalPlayerId};
  data.pending.clear();
  data.pending_turn.reset();
  data.may_trigger_prepared_conspiracy = false;
  data.pending_opponent_building_type = generated::BuildingType::kNone;
  data.terminal = {reason, winner};
}

bool ApplyMilitaryTerminal(DuelStateData& data) {
  if (data.tracks.conflict_position == 9) {
    EndGame(data, TerminalReason::kMilitary,
            data.tracks.game_start_player);
    return true;
  }
  if (data.tracks.conflict_position == -9) {
    EndGame(data, TerminalReason::kMilitary,
            1 - data.tracks.game_start_player);
    return true;
  }
  return false;
}

bool ApplyImmediateTerminal(DuelStateData& data) {
  const int science0 = rules::DistinctScientificSymbols(data, 0);
  const int science1 = rules::DistinctScientificSymbols(data, 1);
  if (science0 >= 6 && science1 >= 6) {
    EndGame(data, TerminalReason::kDraw, kInvalidPlayer);
    return true;
  }
  if (science0 >= 6 || science1 >= 6) {
    EndGame(data, TerminalReason::kScientific, science0 >= 6 ? 0 : 1);
    return true;
  }
  if (ApplyMilitaryTerminal(data)) return true;
  if (data.has_agora()) {
    for (Player player = 0; player < 2; ++player) {
      if (rules::ControlsAllSenateChambers(data, player)) {
        EndGame(data, TerminalReason::kPolitical, player);
        return true;
      }
    }
  }
  return false;
}

void ApplyCivilianTerminal(DuelStateData& data) {
  const std::array<int, 2> scores{{rules::CivilianScore(data, 0),
                                   rules::CivilianScore(data, 1)}};
  if (scores[0] != scores[1]) {
    EndGame(data, TerminalReason::kCivilian,
            scores[0] > scores[1] ? 0 : 1);
    return;
  }
  const std::array<int, 2> blue{{rules::BlueVictoryPoints(data, 0),
                                 rules::BlueVictoryPoints(data, 1)}};
  if (blue[0] != blue[1]) {
    EndGame(data, TerminalReason::kCivilian, blue[0] > blue[1] ? 0 : 1);
  } else {
    EndGame(data, TerminalReason::kDraw, kInvalidPlayer);
  }
}

void RevealPantheonForAgeTwo(DuelStateData& data, Player actor) {
  if (!data.has_pantheon()) return;
  std::array<bool, 7> occupied{};
  for (MaterialIndex material : Materials(MaterialKind::kDivinity)) {
    const MaterialPlacement& placement = data.materials[material];
    if (placement.zone == Zone::kPantheon && placement.position >= 1 &&
        placement.position <= 6) {
      occupied[placement.position] = true;
    }
  }
  int empty_space = 0;
  for (int space = 1; space <= 6; ++space) {
    if (!occupied[space]) {
      empty_space = space;
      break;
    }
  }
  const MaterialIndex gate = Material(MaterialKind::kDivinity, 16);
  if (empty_space != 0 && data.materials[gate].zone == Zone::kDeck) {
    data.materials[gate] = {
        Zone::kPantheon, static_cast<std::int16_t>(empty_space), -1,
        kKnownToBoth, static_cast<MaterialFlags>(MaterialFlag::kFaceUp)};
    AppendDiscovery(data, actor, gate);
  }
  for (MaterialIndex material : Materials(MaterialKind::kDivinity)) {
    MaterialPlacement& placement = data.materials[material];
    if (placement.zone != Zone::kPantheon) continue;
    if (placement.known_to == kKnownToBoth &&
        HasFlag(placement, MaterialFlag::kFaceUp)) {
      continue;
    }
    placement.known_to = kKnownToBoth;
    placement.flags |= static_cast<MaterialFlags>(MaterialFlag::kFaceUp);
    AppendDiscovery(data, actor, material);
  }
  for (MaterialIndex material : Materials(MaterialKind::kOffering)) {
    MaterialPlacement& placement = data.materials[material];
    if (placement.zone != Zone::kBoard) continue;
    if (placement.known_to == kKnownToBoth &&
        HasFlag(placement, MaterialFlag::kFaceUp)) {
      continue;
    }
    placement.known_to = kKnownToBoth;
    placement.flags |= static_cast<MaterialFlags>(MaterialFlag::kFaceUp);
    AppendDiscovery(data, actor, material);
  }
}

bool BeginAttachedTokenResolution(DuelStateData& data, Player actor,
                                  bool extra_turn, bool begin_pending_turn);
void BeginPlayerTurn(DuelStateData& data, Player actor);
std::vector<MaterialIndex> ProgressBoxCandidates(
    const DuelStateData& data);
std::vector<MaterialIndex> ConspiracyDiscardCandidates(
    const DuelStateData& data);
bool HasBoardProgressToken(const DuelStateData& data);
std::optional<MaterialIndex> DecreeAt(const DuelStateData& data, int chamber,
                                      int slot);

void FinishTurn(DuelStateData& data, Player actor, bool extra_turn) {
  SPIEL_CHECK_TRUE(!data.pending_turn.has_value());
  SPIEL_CHECK_TRUE(data.pending.empty());
  SPIEL_CHECK_TRUE(data.pending_opponent_building_type ==
                   generated::BuildingType::kNone);
  if (BeginAttachedTokenResolution(data, actor, extra_turn, true)) return;
  RevealAvailableDraft(data);
  if (ApplyImmediateTerminal(data)) return;
  if (rules::HasDraftBuildings(data, data.tracks.age)) {
    BeginPlayerTurn(data, extra_turn ? actor : 1 - actor);
    return;
  }
  if (data.tracks.age == 3) {
    ApplyCivilianTerminal(data);
    return;
  }
  ++data.tracks.age;
  if (data.tracks.age == 2) RevealPantheonForAgeTwo(data, actor);
  RevealOddRows(data, data.tracks.age);
  RevealAvailableDraft(data);
  Player decider = actor;
  if (data.tracks.conflict_position > 0) {
    decider = 1 - data.tracks.game_start_player;
  } else if (data.tracks.conflict_position < 0) {
    decider = data.tracks.game_start_player;
  }
  data.current = {NodeKind::kSelectStartPlayer, decider};
  data.terminal = {TerminalReason::kNone, kInvalidPlayer};
}

void BeginPendingTurn(DuelStateData& data, Player actor, bool extra_turn) {
  SPIEL_CHECK_TRUE(!data.pending_turn.has_value());
  SPIEL_CHECK_TRUE(data.pending.empty());
  data.pending_turn = PendingTurn{actor, extra_turn};
}

void FinishPendingTurn(DuelStateData& data) {
  SPIEL_CHECK_TRUE(data.pending_turn.has_value());
  SPIEL_CHECK_TRUE(data.pending.empty());
  SPIEL_CHECK_TRUE(data.pending_opponent_building_type ==
                   generated::BuildingType::kNone);
  const PendingTurn pending = *data.pending_turn;
  data.pending_turn.reset();
  FinishTurn(data, pending.actor, pending.extra_turn);
}

void ContinueWonderDraft(DuelStateData& data);
bool ResolveMilitaryStep(DuelStateData& data, Player actor,
                         NodeSource source,
                         std::optional<std::size_t> stop_pending_size =
                             std::nullopt);
const generated::CanonicalAction& PendingPaymentConstructionAction(
    const DuelStateData& data);
std::vector<rules::PaymentPlan> PendingPaymentPlans(
    const DuelStateData& data);
bool RequiresPaymentChoice(const DuelStateData& data, Player actor,
                           const std::vector<rules::PaymentPlan>& plans);

bool ContinuePending(DuelStateData& data,
                     std::optional<std::size_t> stop_pending_size =
                         std::nullopt) {
  const std::size_t floor_size = stop_pending_size.value_or(0);
  while (data.pending.size() > floor_size) {
    const NodeFrame next = data.pending.back();
    data.pending.pop_back();
    if (next.kind == NodeKind::kSelectWonder && !data.pending_turn) {
      ContinueWonderDraft(data);
      return true;
    }
    if (next.kind == NodeKind::kEndMilitaryBatch) {
      continue;
    }
    if (next.kind == NodeKind::kCheckImmediateTerminal) {
      if (ApplyImmediateTerminal(data)) return true;
      continue;
    }
    if (next.kind == NodeKind::kResolveMilitaryStep) {
      return ResolveMilitaryStep(data, next.actor, next.source,
                                 stop_pending_size);
    }
    if (next.kind == NodeKind::kRevealDraftAfterConspiracyDiscard) {
      data.pending.push_back(next);
      if (BeginAttachedTokenResolution(data, next.actor, false, false)) {
        return true;
      }
      data.pending.pop_back();
      RevealAvailableDraft(data);
      if (data.pending.size() >= 2) {
        const NodeFrame first = data.pending.back();
        const NodeFrame second = data.pending[data.pending.size() - 2];
        if (first.kind == NodeKind::kDiscardAvailableCardOptional &&
            second.kind == NodeKind::kDiscardAvailableCardOptional &&
            first.actor == second.actor && first.source == second.source &&
            !ConspiracyDiscardCandidates(data).empty()) {
          data.pending.pop_back();
          data.current = {NodeKind::kDiscardAvailableCardRequired, first.actor,
                          first.source};
          data.terminal = {TerminalReason::kNone, kInvalidPlayer};
          return true;
        }
      }
      continue;
    }
    if (next.kind == NodeKind::kChooseProgressToken &&
        !HasBoardProgressToken(data)) {
      continue;
    }
    if ((next.kind == NodeKind::kDiscardAvailableCardRequired ||
         next.kind == NodeKind::kDiscardAvailableCardOptional) &&
        ConspiracyDiscardCandidates(data).empty()) {
      continue;
    }
    if (next.kind == NodeKind::kMoveInfluence) {
      const auto& influence = data.senate_influence[next.actor];
      if (std::all_of(influence.begin(), influence.end(),
                      [](std::uint8_t count) { return count == 0; })) {
        continue;
      }
    }
    if (next.kind == NodeKind::kRemoveInfluence) {
      const auto& influence = data.senate_influence[1 - next.actor];
      if (std::all_of(influence.begin(), influence.end(),
                      [](std::uint8_t count) { return count == 0; })) {
        continue;
      }
    }
    if (next.kind == NodeKind::kPlayerTurn && !data.pending_turn &&
        !rules::HasDraftBuildings(data, data.tracks.age)) {
      SPIEL_CHECK_TRUE(data.pending.empty());
      FinishTurn(data, next.actor, false);
      return true;
    }
    data.current = next;
    data.terminal = {TerminalReason::kNone, kInvalidPlayer};
    return true;
  }
  if (stop_pending_size.has_value()) return false;
  FinishPendingTurn(data);
  return true;
}

int ScientificSymbolCount(const DuelStateData& data, Player player,
                          std::int16_t symbol) {
  int count = 0;
  for (std::int16_t id = 1;
       id <= static_cast<std::int16_t>(generated::kBuildings.size()); ++id) {
    if (generated::kBuildings[id - 1].item.scientific_symbol == symbol &&
        IsConstructedBy(data, Material(MaterialKind::kBuilding, id), player)) {
      ++count;
    }
  }
  for (std::int16_t id = 1;
       id <= static_cast<std::int16_t>(generated::kProgressTokens.size());
       ++id) {
    if (generated::kProgressTokens[id - 1].scientific_symbol == symbol &&
        IsOwnedBy(data, Material(MaterialKind::kProgress, id), player)) {
      ++count;
    }
  }
  for (std::int16_t id = 1;
       id <= static_cast<std::int16_t>(generated::kDivinities.size()); ++id) {
    if (generated::kDivinities[id - 1].item.scientific_symbol == symbol &&
        IsOwnedBy(data, Material(MaterialKind::kDivinity, id), player)) {
      ++count;
    }
  }
  if (IsOwnedBy(data, Material(MaterialKind::kDivinity, 3), player)) {
    for (std::int16_t id = 1;
         id <= static_cast<std::int16_t>(generated::kBuildings.size()); ++id) {
      const MaterialPlacement& placement =
          data.materials[Material(MaterialKind::kBuilding, id)];
      if (generated::kBuildings[id - 1].item.scientific_symbol == symbol &&
          placement.zone == Zone::kPlayerArea &&
          placement.owner == 1 - player &&
          HasFlag(placement, MaterialFlag::kConstructed) &&
          HasFlag(placement, MaterialFlag::kSnakeMarked)) {
        ++count;
      }
    }
  }
  return count;
}

bool HasOwnedInfluence(const DuelStateData& data, Player player) {
  const auto& influence = data.senate_influence[player];
  return std::any_of(influence.begin(), influence.end(),
                     [](std::uint8_t count) { return count > 0; });
}

std::optional<std::size_t> MilitaryTokenAtPosition(int position) {
  if (position >= -8 && position <= -6) return 0;
  if (position >= -5 && position <= -3) return 1;
  if (position >= 3 && position <= 5) return 2;
  if (position >= 6 && position <= 8) return 3;
  return std::nullopt;
}

Player MilitaryTokenTriggerActor(const DuelStateData& data,
                                 std::size_t token) {
  SPIEL_CHECK_LT(token, data.tracks.military_tokens.size());
  return token >= 2 ? data.tracks.game_start_player
                    : 1 - data.tracks.game_start_player;
}

std::vector<std::int16_t> AvailableMilitaryTokens(
    const DuelStateData& data) {
  std::vector<std::int16_t> tokens;
  for (std::size_t index = 0; index < data.tracks.military_tokens.size();
       ++index) {
    if (data.tracks.military_tokens[index] ==
        MilitaryTokenState::kAvailable) {
      tokens.push_back(static_cast<std::int16_t>(index + 1));
    }
  }
  return tokens;
}

std::optional<NodeFrame> ActiveMilitaryBatchFrame(
    const DuelStateData& data) {
  for (auto frame = data.pending.rbegin(); frame != data.pending.rend();
       ++frame) {
    if (frame->kind == NodeKind::kResolveMilitaryStep ||
        frame->kind == NodeKind::kEndMilitaryBatch) {
      return *frame;
    }
  }
  return std::nullopt;
}

bool BeginMilitaryTokenEffect(DuelStateData& data, Player actor,
                              std::size_t token) {
  SPIEL_CHECK_LT(token, data.tracks.military_tokens.size());
  if (!data.has_agora()) {
    const int coin_loss = (token == 0 || token == 3) ? 5 : 2;
    data.players[1 - actor].coins = CoinBalance(std::max<std::int64_t>(
        0, static_cast<std::int64_t>(data.players[1 - actor].coins) -
               coin_loss));
    return false;
  }
  const NodeSource source = MilitaryTokenNodeSource(token);
  if (token == 1 || token == 2) {
    if (data.senate_reserve[actor] == 0) return false;
    data.current = {NodeKind::kPlaceInfluenceForced, actor, source};
  } else if (HasOwnedInfluence(data, 1 - actor)) {
    data.pending.push_back({NodeKind::kMoveInfluence, actor, source});
    data.current = {NodeKind::kRemoveInfluence, actor, source};
  } else if (HasOwnedInfluence(data, actor)) {
    data.current = {NodeKind::kMoveInfluence, actor, source};
  } else {
    return false;
  }
  data.terminal = {TerminalReason::kNone, kInvalidPlayer};
  return true;
}

void PushMilitaryBatch(DuelStateData& data, Player player, int amount,
                       NodeSource source) {
  SPIEL_CHECK_GE(amount, 0);
  SPIEL_CHECK_TRUE(IsPlayer(player));
  SPIEL_CHECK_LE(data.pending.size() + amount + 2, kMaxPendingNodes);
  SPIEL_CHECK_TRUE(source != kNoNodeSource);
  data.pending.push_back(
      {NodeKind::kCheckImmediateTerminal, player, source});
  data.pending.push_back({NodeKind::kEndMilitaryBatch, player, source});
  for (int step = 0; step < amount; ++step) {
    data.pending.push_back({NodeKind::kResolveMilitaryStep, player, source});
  }
}

bool ApplyMilitary(DuelStateData& data, Player player, int amount,
                   NodeSource source) {
  SPIEL_CHECK_GE(amount, 0);
  if (amount == 0) return false;
  PushMilitaryBatch(data, player, amount, source);
  ContinuePending(data);
  return true;
}

bool ResolveMilitaryStep(DuelStateData& data, Player actor,
                         NodeSource source,
                         std::optional<std::size_t> stop_pending_size) {
  SPIEL_CHECK_TRUE(IsPlayer(actor));
  const int direction = actor == data.tracks.game_start_player ? 1 : -1;
  const int next = data.tracks.conflict_position + direction;
  if (data.tracks.minerva_position == next) {
    data.tracks.minerva_position.reset();
    while (!data.pending.empty()) {
      const NodeFrame frame = data.pending.back();
      data.pending.pop_back();
      if (frame.kind == NodeKind::kEndMilitaryBatch) {
        SPIEL_CHECK_EQ(frame.actor, actor);
        SPIEL_CHECK_EQ(frame.source, source);
        return ContinuePending(data, stop_pending_size);
      }
    }
    SpielFatalError("Missing military batch end");
    return true;
  }
  data.tracks.conflict_position = static_cast<std::int8_t>(next);
  if (IsOwnedBy(data, Material(MaterialKind::kProgress, 14), actor)) {
    data.players[1 - actor].coins = CoinBalance(std::max<std::int64_t>(
        0, static_cast<std::int64_t>(data.players[1 - actor].coins) - 1));
  }
  const auto token = MilitaryTokenAtPosition(next);
  if (token && data.tracks.military_tokens[*token] ==
                   MilitaryTokenState::kAvailable) {
    data.tracks.military_tokens[*token] = MilitaryTokenState::kApplied;
    if (BeginMilitaryTokenEffect(data, actor, *token)) return true;
    if (ApplyImmediateTerminal(data)) return true;
  }
  if (ApplyMilitaryTerminal(data)) return true;
  return ContinuePending(data, stop_pending_size);
}

bool ApplyItemScalars(DuelStateData& data, Player player,
                      const generated::ItemData& item,
                      NodeSource source) {
  data.players[player].coins = CoinBalance(
      static_cast<std::int64_t>(data.players[player].coins) + item.coins);
  return ApplyMilitary(data, player, item.military, source);
}

bool ApplyBuildingScalars(DuelStateData& data, Player player,
                          const generated::BuildingData& building,
                          NodeSource source) {
  int military = building.item.military;
  if (building.type == generated::BuildingType::kRed &&
      IsOwnedBy(data, Material(MaterialKind::kProgress, 8), player)) {
    ++military;
  }
  data.players[player].coins = CoinBalance(
      static_cast<std::int64_t>(data.players[player].coins) +
      building.item.coins);
  if (military == 0) return false;
  const std::size_t base_pending = data.pending.size();
  PushMilitaryBatch(data, player, military, source);
  return ContinuePending(data, base_pending);
}

bool ApplyWonderScalars(DuelStateData& data, Player player,
                        const generated::WonderData& wonder,
                        NodeSource source) {
  data.players[player].coins = CoinBalance(
      static_cast<std::int64_t>(data.players[player].coins) +
      wonder.item.coins);
  data.players[1 - player].coins = CoinBalance(std::max<std::int64_t>(
      0, static_cast<std::int64_t>(data.players[1 - player].coins) -
             wonder.opponent_coin_loss));
  if (wonder.item.military == 0) return false;
  const std::size_t base_pending = data.pending.size();
  PushMilitaryBatch(data, player, wonder.item.military, source);
  return ContinuePending(data, base_pending);
}

MaterialIndex SolePublicWonder(const DuelStateData& data) {
  std::vector<MaterialIndex> candidates;
  for (std::int16_t id = 1;
       id <= static_cast<std::int16_t>(generated::kWonders.size()); ++id) {
    const MaterialIndex material = Material(MaterialKind::kWonder, id);
    const MaterialPlacement& placement = data.materials[material];
    if (placement.zone == Zone::kSelection &&
        placement.known_to == kKnownToBoth) {
      candidates.push_back(material);
    }
  }
  SPIEL_CHECK_EQ(candidates.size(), 1);
  return candidates.front();
}

bool BeginWonderSelectionEffect(DuelStateData& data, MaterialIndex material,
                                Player actor) {
  const auto ref = ToMaterialRef(material);
  SPIEL_CHECK_TRUE(ref.has_value());
  SPIEL_CHECK_TRUE(ref->kind == MaterialKind::kWonder);
  if (ref->id == 13) {
    const std::vector<MaterialIndex> deck =
        OrderedPlacements(data, MaterialKind::kConspiracy, Zone::kDeck);
    const std::vector<MaterialIndex> candidates =
        Prefix(deck, std::min<std::size_t>(2, deck.size()));
    if (candidates.empty()) return false;
    for (std::size_t index = 0; index < candidates.size(); ++index) {
      const MaterialIndex candidate = candidates[index];
      const std::uint8_t known_to = KnownToPlayer(actor);
      data.materials[candidate] = {
          Zone::kSelection,
          static_cast<std::int16_t>(1300 + candidates.size() - index), -1,
          known_to, 0};
      AppendPrivateDiscovery(data, actor, candidate);
    }
    data.pending.push_back({NodeKind::kSelectWonder, actor});
    data.current = {
        NodeKind::kChooseConspiracy, actor, MaterialNodeSource(material)};
    data.terminal = {TerminalReason::kNone, kInvalidPlayer};
    return true;
  }
  if (ref->id == 14 && data.senate_reserve[actor] > 0) {
    data.pending.push_back({NodeKind::kSelectWonder, actor});
    data.current = {
        NodeKind::kPlaceInfluence, actor, MaterialNodeSource(material)};
    data.terminal = {TerminalReason::kNone, kInvalidPlayer};
    return true;
  }
  return false;
}

void ContinueWonderDraft(DuelStateData& data) {
  while (true) {
    switch (SelectedWonderCount(data)) {
      case 1:
      case 2:
        data.current = {NodeKind::kSelectWonder, 1};
        return;
      case 3: {
        const MaterialIndex automatic = SolePublicWonder(data);
        AssignWonder(data, automatic, 0, true);
        if (BeginWonderSelectionEffect(data, automatic, 0)) return;
        continue;
      }
      case 4:
        RevealSecondWonderRound(data);
        data.current = {NodeKind::kSelectWonder, 1};
        return;
      case 5:
      case 6:
        data.current = {NodeKind::kSelectWonder, 0};
        return;
      case 7: {
        const MaterialIndex automatic = SolePublicWonder(data);
        AssignWonder(data, automatic, 1, true);
        if (BeginWonderSelectionEffect(data, automatic, 1)) return;
        continue;
      }
      case 8:
        data.tracks.age = 1;
        data.tracks.age_start_player = 0;
        RevealOddRows(data, 1);
        RevealAvailableDraft(data);
        BeginPlayerTurn(data, 0);
        return;
      default:
        SpielFatalError("Invalid wonder draft state");
    }
  }
}

void ApplyWonderSelection(DuelStateData& data, Action action,
                          const generated::CanonicalAction& canonical) {
  const Player actor = data.current.actor;
  const MaterialIndex wonder =
      Material(MaterialKind::kWonder, canonical.arguments[0]);
  AppendPublicAction(data, actor, action);
  AssignWonder(data, wonder, actor, false);
  if (BeginWonderSelectionEffect(data, wonder, actor)) return;
  ContinueWonderDraft(data);
}

void RemoveUnconstructedWonders(DuelStateData& data) {
  for (std::int16_t id = 1;
       id <= static_cast<std::int16_t>(generated::kWonders.size()); ++id) {
    MaterialPlacement& placement =
        data.materials[Material(MaterialKind::kWonder, id)];
    if (placement.zone == Zone::kPlayerArea &&
        !HasFlag(placement, MaterialFlag::kConstructed)) {
      placement = {Zone::kBox, 0, -1, kKnownToBoth,
                   static_cast<MaterialFlags>(MaterialFlag::kFaceUp)};
    }
  }
}

bool HasBoardProgressToken(const DuelStateData& data) {
  for (std::int16_t id = 1;
       id <= static_cast<std::int16_t>(generated::kProgressTokens.size());
       ++id) {
    const MaterialPlacement& placement =
        data.materials[Material(MaterialKind::kProgress, id)];
    if (placement.zone == Zone::kBoard &&
        placement.known_to == kKnownToBoth &&
        HasFlag(placement, MaterialFlag::kFaceUp)) {
      return true;
    }
  }
  return false;
}

bool HasSelectableWonder(const DuelStateData& data) {
  for (MaterialIndex material : Materials(MaterialKind::kWonder)) {
    const MaterialPlacement& placement = data.materials[material];
    if (placement.zone == Zone::kSelection &&
        placement.known_to == kKnownToBoth) {
      return true;
    }
  }
  return false;
}

bool HasPublicAvailableDraftBuilding(const DuelStateData& data) {
  for (MaterialIndex material :
       rules::AvailableDraftBuildings(data, data.tracks.age)) {
    const MaterialPlacement& placement = data.materials[material];
    if (placement.known_to == kKnownToBoth &&
        HasFlag(placement, MaterialFlag::kFaceUp)) {
      return true;
    }
  }
  return false;
}

std::vector<MaterialIndex> DiscardedBuildingCandidates(
    const DuelStateData& data) {
  std::vector<MaterialIndex> candidates;
  for (std::int16_t id = 1;
       id <= static_cast<std::int16_t>(generated::kBuildings.size()); ++id) {
    const MaterialIndex material = Material(MaterialKind::kBuilding, id);
    const MaterialPlacement& placement = data.materials[material];
    if (placement.zone != Zone::kDiscard) continue;
    SPIEL_CHECK_EQ(placement.position, id);
    SPIEL_CHECK_EQ(placement.owner, -1);
    SPIEL_CHECK_EQ(placement.known_to, kKnownToBoth);
    SPIEL_CHECK_EQ(
        placement.flags,
        static_cast<MaterialFlags>(MaterialFlag::kFaceUp));
    candidates.push_back(material);
  }
  return candidates;
}

std::vector<std::pair<int, MaterialIndex>> ZeusDraftCandidates(
    const DuelStateData& data) {
  std::vector<std::pair<int, MaterialIndex>> candidates;
  for (MaterialIndex material : Materials(MaterialKind::kBuilding)) {
    const MaterialPlacement& placement = data.materials[material];
    if (placement.zone != Zone::kDraftPool) continue;
    const auto position =
        DecodeDraftPosition(placement.position, data.has_agora());
    if (!position || position->age != data.tracks.age) continue;
    const auto slot = DraftSlotForPosition(
        data.tracks.age, placement.position, data.has_agora());
    SPIEL_CHECK_TRUE(slot.has_value());
    candidates.push_back({*slot, material});
  }
  std::sort(candidates.begin(), candidates.end());
  return candidates;
}

std::optional<MaterialIndex> WonderFoundation(
    const DuelStateData& data, MaterialIndex wonder) {
  const auto wonder_ref = ToMaterialRef(wonder);
  SPIEL_CHECK_TRUE(wonder_ref.has_value());
  SPIEL_CHECK_TRUE(wonder_ref->kind == MaterialKind::kWonder);
  const MaterialPlacement& wonder_placement = data.materials[wonder];
  std::optional<MaterialIndex> foundation;
  for (MaterialIndex material : Materials(MaterialKind::kBuilding)) {
    const MaterialPlacement& placement = data.materials[material];
    if (placement.zone != Zone::kWonderFoundation ||
        placement.position != wonder_ref->id ||
        placement.owner != wonder_placement.owner) {
      continue;
    }
    SPIEL_CHECK_TRUE(!foundation.has_value());
    foundation = material;
  }
  return foundation;
}

std::vector<MaterialIndex> ConstructedWonderCandidates(
    const DuelStateData& data) {
  std::vector<MaterialIndex> candidates;
  for (MaterialIndex material : Materials(MaterialKind::kWonder)) {
    const MaterialPlacement& placement = data.materials[material];
    if (placement.zone == Zone::kPlayerArea && IsPlayer(placement.owner) &&
        HasFlag(placement, MaterialFlag::kConstructed) &&
        WonderFoundation(data, material).has_value()) {
      candidates.push_back(material);
    }
  }
  return candidates;
}

std::vector<MaterialIndex> UnconstructedWonderCandidates(
    const DuelStateData& data, Player owner) {
  std::vector<MaterialIndex> candidates;
  for (MaterialIndex material : Materials(MaterialKind::kWonder)) {
    const MaterialPlacement& placement = data.materials[material];
    if (placement.zone == Zone::kPlayerArea && placement.owner == owner &&
        !HasFlag(placement, MaterialFlag::kConstructed)) {
      candidates.push_back(material);
    }
  }
  return candidates;
}

std::vector<MaterialIndex> GreatLibrarySelectionCandidates(
    const DuelStateData& data, Player player) {
  std::vector<MaterialIndex> candidates;
  std::array<bool, 11> positions{};
  for (std::int16_t id = 1;
       id <= static_cast<std::int16_t>(generated::kProgressTokens.size());
       ++id) {
    const MaterialIndex material = Material(MaterialKind::kProgress, id);
    const MaterialPlacement& placement = data.materials[material];
    if (placement.zone != Zone::kSelection || placement.position <= 2600 ||
        placement.position > 2610) {
      continue;
    }
    SPIEL_CHECK_EQ(placement.owner, -1);
    SPIEL_CHECK_EQ(placement.known_to, KnownToPlayer(player));
    SPIEL_CHECK_EQ(placement.flags, 0);
    const int position = placement.position - 2600;
    SPIEL_CHECK_TRUE(!positions[position]);
    positions[position] = true;
    candidates.push_back(material);
  }
  SPIEL_CHECK_LE(candidates.size(), 3);
  for (std::size_t position = 1; position <= candidates.size(); ++position) {
    SPIEL_CHECK_TRUE(positions[position]);
  }
  return candidates;
}

std::vector<MaterialIndex> OpponentBuildingCandidates(
    const DuelStateData& data, Player player,
    generated::BuildingType required_type) {
  SPIEL_CHECK_TRUE(required_type == generated::BuildingType::kBrown ||
                   required_type == generated::BuildingType::kGrey ||
                   required_type == generated::BuildingType::kBlue ||
                   required_type == generated::BuildingType::kGreen ||
                   required_type == generated::BuildingType::kYellow);
  std::vector<MaterialIndex> candidates;
  const MaterialFlags constructed =
      static_cast<MaterialFlags>(MaterialFlag::kFaceUp) |
      static_cast<MaterialFlags>(MaterialFlag::kConstructed);
  for (std::int16_t id = 1;
       id <= static_cast<std::int16_t>(generated::kBuildings.size()); ++id) {
    if (generated::kBuildings[id - 1].type != required_type) continue;
    const MaterialIndex material = Material(MaterialKind::kBuilding, id);
    const MaterialPlacement& placement = data.materials[material];
    if (placement.zone != Zone::kPlayerArea ||
        placement.owner != 1 - player ||
        !HasFlag(placement, MaterialFlag::kConstructed)) {
      continue;
    }
    SPIEL_CHECK_EQ(placement.position, id);
    SPIEL_CHECK_EQ(placement.known_to, kKnownToBoth);
    SPIEL_CHECK_EQ(placement.flags, constructed);
    candidates.push_back(material);
  }
  return candidates;
}

std::vector<MaterialIndex> LastRowBuildingCandidates(
    const DuelStateData& data) {
  std::vector<MaterialIndex> candidates;
  for (MaterialIndex material : Materials(MaterialKind::kBuilding)) {
    const auto ref = ToMaterialRef(material);
    SPIEL_CHECK_TRUE(ref.has_value());
    const MaterialPlacement& placement = data.materials[material];
    const auto position =
        DecodeDraftPosition(placement.position, data.has_agora());
    if (placement.zone != Zone::kDraftPool || !position ||
        position->age != data.tracks.age || position->row != 1 ||
        placement.known_to != kKnownToBoth ||
        !HasFlag(placement, MaterialFlag::kFaceUp) ||
        generated::kBuildings[ref->id - 1].type ==
            generated::BuildingType::kSenator) {
      continue;
    }
    candidates.push_back(material);
  }
  return candidates;
}

std::vector<MaterialIndex> TreasonBuildingCandidates(
    const DuelStateData& data, Player actor) {
  std::vector<MaterialIndex> candidates;
  for (MaterialIndex material : Materials(MaterialKind::kBuilding)) {
    const auto ref = ToMaterialRef(material);
    SPIEL_CHECK_TRUE(ref.has_value());
    const MaterialPlacement& placement = data.materials[material];
    const int age = generated::kBuildings[ref->id - 1].age;
    if (placement.zone != Zone::kBox || placement.owner != -1 ||
        placement.flags != 0 || age < 1 || age > data.tracks.age ||
        (placement.known_to != kKnownToNone &&
         placement.known_to != KnownToPlayer(actor))) {
      continue;
    }
    candidates.push_back(material);
  }
  return candidates;
}

std::vector<MaterialIndex> LockProgressCandidates(
    const DuelStateData& data, Player actor) {
  std::vector<MaterialIndex> candidates;
  for (MaterialIndex material : Materials(MaterialKind::kProgress)) {
    const MaterialPlacement& placement = data.materials[material];
    const bool public_board =
        placement.zone == Zone::kBoard &&
        placement.known_to == kKnownToBoth &&
        HasFlag(placement, MaterialFlag::kFaceUp);
    const bool opponent_owned =
        placement.zone == Zone::kPlayerArea &&
        placement.owner == 1 - actor && placement.known_to == kKnownToBoth;
    const bool private_box =
        placement.zone == Zone::kSelection && placement.position > 2900 &&
        placement.position <= 2915 && placement.owner == -1 &&
        placement.known_to == KnownToPlayer(actor) && placement.flags == 0;
    if (public_board || opponent_owned || private_box) {
      candidates.push_back(material);
    }
  }
  return candidates;
}

std::vector<MaterialIndex> EspionageSelectionCandidates(
    const DuelStateData& data, Player actor) {
  std::vector<MaterialIndex> candidates;
  for (MaterialIndex material : Materials(MaterialKind::kProgress)) {
    const MaterialPlacement& placement = data.materials[material];
    if (placement.zone == Zone::kSelection && placement.position > 3000 &&
        placement.position <= 3015 && placement.owner == -1 &&
        placement.known_to == KnownToPlayer(actor) && placement.flags == 0) {
      candidates.push_back(material);
    }
  }
  return candidates;
}

std::vector<MaterialIndex> ConspiracyDiscardCandidates(
    const DuelStateData& data) {
  std::vector<MaterialIndex> candidates;
  for (MaterialIndex material :
       rules::AvailableDraftBuildings(data, data.tracks.age)) {
    const MaterialPlacement& placement = data.materials[material];
    if (placement.known_to == kKnownToBoth &&
        HasFlag(placement, MaterialFlag::kFaceUp)) {
      candidates.push_back(material);
    }
  }
  return candidates;
}

std::vector<std::pair<MaterialIndex, MaterialIndex>> SwapBuildingCandidates(
    const DuelStateData& data, Player actor) {
  std::vector<std::pair<MaterialIndex, MaterialIndex>> candidates;
  for (MaterialIndex owned : Materials(MaterialKind::kBuilding)) {
    const auto owned_ref = ToMaterialRef(owned);
    SPIEL_CHECK_TRUE(owned_ref.has_value());
    const generated::BuildingType type =
        generated::kBuildings[owned_ref->id - 1].type;
    if (type != generated::BuildingType::kBlue &&
        type != generated::BuildingType::kGreen) {
      continue;
    }
    if (!IsConstructedBy(data, owned, actor)) continue;
    for (MaterialIndex opponent : Materials(MaterialKind::kBuilding)) {
      const auto opponent_ref = ToMaterialRef(opponent);
      SPIEL_CHECK_TRUE(opponent_ref.has_value());
      if (generated::kBuildings[opponent_ref->id - 1].type == type &&
          IsConstructedBy(data, opponent, 1 - actor)) {
        candidates.emplace_back(opponent, owned);
      }
    }
  }
  return candidates;
}

std::vector<MaterialIndex> OpponentConstructedWonderCandidates(
    const DuelStateData& data, Player actor) {
  std::vector<MaterialIndex> candidates;
  for (MaterialIndex material : Materials(MaterialKind::kWonder)) {
    const MaterialPlacement& placement = data.materials[material];
    if (placement.zone == Zone::kPlayerArea &&
        placement.owner == 1 - actor &&
        HasFlag(placement, MaterialFlag::kConstructed) &&
        WonderFoundation(data, material).has_value()) {
      candidates.push_back(material);
    }
  }
  return candidates;
}

std::vector<std::pair<std::int16_t, std::int16_t>> DecreeMoveCandidates(
    const DuelStateData& data) {
  std::vector<std::pair<std::int16_t, std::int16_t>> candidates;
  for (std::int16_t source = 1; source <= 6; ++source) {
    if (!DecreeAt(data, source, 1) || DecreeAt(data, source, 2)) continue;
    for (std::int16_t destination = 1; destination <= 6; ++destination) {
      if (source != destination && DecreeAt(data, destination, 1) &&
          !DecreeAt(data, destination, 2)) {
        candidates.emplace_back(source, destination);
      }
    }
  }
  return candidates;
}

std::vector<MaterialIndex> NisabaBuildingCandidates(
    const DuelStateData& data, Player player) {
  return OpponentBuildingCandidates(data, player,
                                    generated::BuildingType::kGreen);
}

std::vector<MaterialIndex> BaalBuildingCandidates(
    const DuelStateData& data, Player player) {
  std::vector<MaterialIndex> candidates = OpponentBuildingCandidates(
      data, player, generated::BuildingType::kBrown);
  const std::vector<MaterialIndex> grey = OpponentBuildingCandidates(
      data, player, generated::BuildingType::kGrey);
  candidates.insert(candidates.end(), grey.begin(), grey.end());
  std::sort(candidates.begin(), candidates.end());
  return candidates;
}

std::vector<MaterialIndex> CuriaSelectionCandidates(
    const DuelStateData& data, Player player) {
  std::vector<MaterialIndex> candidates;
  std::array<bool, 3> positions{};
  for (MaterialIndex material : Materials(MaterialKind::kConspiracy)) {
    const MaterialPlacement& placement = data.materials[material];
    if (placement.zone != Zone::kSelection || placement.position <= 1300 ||
        placement.position > 1302) {
      continue;
    }
    SPIEL_CHECK_EQ(placement.owner, -1);
    SPIEL_CHECK_TRUE((placement.known_to & KnownToPlayer(player)) != 0);
    SPIEL_CHECK_EQ(placement.flags, 0);
    const int position = placement.position - 1300;
    SPIEL_CHECK_TRUE(!positions[position]);
    positions[position] = true;
    candidates.push_back(material);
  }
  SPIEL_CHECK_LE(candidates.size(), 2);
  for (std::size_t position = 1; position <= candidates.size(); ++position) {
    SPIEL_CHECK_TRUE(positions[position]);
  }
  return candidates;
}

std::vector<MaterialIndex> UnpreparedConspiracyCandidates(
    const DuelStateData& data, Player player) {
  std::vector<MaterialIndex> candidates;
  for (MaterialIndex material : Materials(MaterialKind::kConspiracy)) {
    const MaterialPlacement& placement = data.materials[material];
    if (placement.zone != Zone::kPlayerArea || placement.owner != player ||
        HasFlag(placement, MaterialFlag::kPrepared) ||
        HasFlag(placement, MaterialFlag::kTriggered)) {
      continue;
    }
    SPIEL_CHECK_TRUE((placement.known_to & KnownToPlayer(player)) != 0);
    SPIEL_CHECK_EQ(placement.flags, 0);
    candidates.push_back(material);
  }
  return candidates;
}

std::vector<MaterialIndex> PreparedConspiracyCandidates(
    const DuelStateData& data, Player player) {
  std::vector<MaterialIndex> candidates;
  for (MaterialIndex material : Materials(MaterialKind::kConspiracy)) {
    const MaterialPlacement& placement = data.materials[material];
    if (placement.zone != Zone::kPlayerArea || placement.owner != player ||
        !HasFlag(placement, MaterialFlag::kPrepared) ||
        HasFlag(placement, MaterialFlag::kTriggered)) {
      continue;
    }
    SPIEL_CHECK_TRUE((placement.known_to & KnownToPlayer(player)) != 0);
    candidates.push_back(material);
  }
  return candidates;
}

void BeginPlayerTurn(DuelStateData& data, Player actor) {
  SPIEL_CHECK_TRUE(IsPlayer(actor));
  SPIEL_CHECK_TRUE(!data.pending_turn.has_value());
  SPIEL_CHECK_TRUE(data.pending.empty());
  data.current = {NodeKind::kPlayerTurn, actor};
  data.may_trigger_prepared_conspiracy =
      !PreparedConspiracyCandidates(data, actor).empty();
  data.terminal = {TerminalReason::kNone, kInvalidPlayer};
}

std::vector<MaterialIndex> DivinityDeckCandidates(const DuelStateData& data,
                                                  int type) {
  SPIEL_CHECK_GE(type, 1);
  SPIEL_CHECK_LE(type, 5);
  std::vector<MaterialIndex> candidates;
  std::array<bool, 4> positions{};
  for (MaterialIndex material : Materials(MaterialKind::kDivinity)) {
    const auto ref = ToMaterialRef(material);
    SPIEL_CHECK_TRUE(ref.has_value());
    if (generated::kDivinities[ref->id - 1].type != type) continue;
    const MaterialPlacement& placement = data.materials[material];
    if (placement.zone != Zone::kDeck) continue;
    SPIEL_CHECK_GT(placement.position, type * 10);
    SPIEL_CHECK_LE(placement.position, type * 10 + 3);
    SPIEL_CHECK_EQ(placement.owner, -1);
    SPIEL_CHECK_LE(placement.known_to, kKnownToBoth);
    SPIEL_CHECK_EQ(placement.flags, 0);
    const int position = placement.position - type * 10;
    SPIEL_CHECK_TRUE(!positions[position]);
    positions[position] = true;
    candidates.push_back(material);
  }
  std::sort(candidates.begin(), candidates.end(), [&](MaterialIndex left,
                                                       MaterialIndex right) {
    return std::tie(data.materials[left].position, left) >
           std::tie(data.materials[right].position, right);
  });
  SPIEL_CHECK_LE(candidates.size(), 3);
  for (std::size_t position = 1; position <= candidates.size(); ++position) {
    SPIEL_CHECK_TRUE(positions[position]);
  }
  return candidates;
}

bool AcquirePantheonToken(DuelStateData& data, Player actor,
                          MaterialKind token_kind, MaterialIndex token) {
  MaterialPlacement& token_placement = data.materials[token];
  const auto token_ref = ToMaterialRef(token);
  SPIEL_CHECK_TRUE(token_ref.has_value());
  token_placement = {
      Zone::kPlayerArea, token_ref->id, static_cast<std::int8_t>(actor),
      kKnownToBoth, static_cast<MaterialFlags>(MaterialFlag::kFaceUp)};
  AppendDiscovery(data, actor, token);
  if (token_kind == MaterialKind::kOffering) return false;
  const int type = generated::kMythologyTokens[token_ref->id - 1].type;
  const std::vector<MaterialIndex> deck = DivinityDeckCandidates(data, type);
  const std::vector<MaterialIndex> candidates =
      Prefix(deck, std::min<std::size_t>(2, deck.size()));
  if (candidates.empty()) return false;
  for (std::size_t index = 0; index < candidates.size(); ++index) {
    const MaterialIndex candidate = candidates[index];
    MaterialPlacement& placement = data.materials[candidate];
    const std::uint8_t known_to =
        placement.known_to | KnownToPlayer(actor);
    placement = {
        Zone::kSelection,
        static_cast<std::int16_t>(1700 + candidates.size() - index), -1,
        known_to, 0};
    AppendPrivateDiscovery(data, actor, candidate);
  }
  data.current = {
      NodeKind::kChooseAndPlaceDivinity, actor, MaterialNodeSource(token)};
  data.terminal = {TerminalReason::kNone, kInvalidPlayer};
  return true;
}

bool BeginSelectedCardTokenResolution(DuelStateData& data, Player actor,
                                      std::int16_t draft_position) {
  if (data.tracks.age != 1 && data.tracks.age != 2) return false;
  const MaterialKind token_kind = data.tracks.age == 1
                                      ? MaterialKind::kMythology
                                      : MaterialKind::kOffering;
  for (MaterialIndex token : Materials(token_kind)) {
    const MaterialPlacement& token_placement = data.materials[token];
    if (token_placement.zone != Zone::kBoard) continue;
    const auto position = DraftPositionForTokenSlot(
        data.tracks.age, token_placement.position, data.has_agora());
    SPIEL_CHECK_TRUE(position.has_value());
    if (*position != draft_position) continue;
    if (AcquirePantheonToken(data, actor, token_kind, token)) return true;
  }
  return false;
}

bool BeginAttachedTokenResolution(DuelStateData& data, Player actor,
                                  bool extra_turn,
                                  bool begin_pending_turn) {
  if (data.tracks.age != 1 && data.tracks.age != 2) return false;
  std::vector<std::int16_t> available_positions;
  for (MaterialIndex building :
       rules::AvailableDraftBuildings(data, data.tracks.age)) {
    const MaterialPlacement& placement = data.materials[building];
    if (placement.known_to != kKnownToBoth ||
        !HasFlag(placement, MaterialFlag::kFaceUp)) {
      available_positions.push_back(placement.position);
    }
  }
  if (available_positions.empty()) return false;
  std::sort(available_positions.begin(), available_positions.end());

  const MaterialKind token_kind = data.tracks.age == 1
                                      ? MaterialKind::kMythology
                                      : MaterialKind::kOffering;
  for (MaterialIndex token : Materials(token_kind)) {
    MaterialPlacement& token_placement = data.materials[token];
    if (token_placement.zone != Zone::kBoard) continue;
    const auto draft_position = DraftPositionForTokenSlot(
        data.tracks.age, token_placement.position, data.has_agora());
    SPIEL_CHECK_TRUE(draft_position.has_value());
    if (!std::binary_search(available_positions.begin(),
                            available_positions.end(), *draft_position)) {
      continue;
    }
    if (!AcquirePantheonToken(data, actor, token_kind, token)) continue;
    if (begin_pending_turn) BeginPendingTurn(data, actor, extra_turn);
    return true;
  }
  return false;
}

std::vector<MaterialIndex> DivineTheaterCandidates(
    const DuelStateData& data) {
  std::vector<MaterialIndex> candidates;
  std::array<bool, 4> positions{};
  int type = 0;
  for (MaterialIndex material : Materials(MaterialKind::kDivinity)) {
    const MaterialPlacement& placement = data.materials[material];
    if (placement.zone != Zone::kSelection || placement.position <= 1600 ||
        placement.position > 1603) {
      continue;
    }
    const auto ref = ToMaterialRef(material);
    SPIEL_CHECK_TRUE(ref.has_value());
    const int candidate_type = generated::kDivinities[ref->id - 1].type;
    SPIEL_CHECK_GE(candidate_type, 1);
    SPIEL_CHECK_LE(candidate_type, 5);
    if (type == 0) type = candidate_type;
    SPIEL_CHECK_EQ(candidate_type, type);
    SPIEL_CHECK_EQ(placement.owner, -1);
    SPIEL_CHECK_EQ(placement.known_to, kKnownToBoth);
    SPIEL_CHECK_EQ(
        placement.flags,
        static_cast<MaterialFlags>(MaterialFlag::kFaceUp));
    const int position = placement.position - 1600;
    SPIEL_CHECK_TRUE(!positions[position]);
    positions[position] = true;
    candidates.push_back(material);
  }
  SPIEL_CHECK_LE(candidates.size(), 3);
  for (std::size_t position = 1; position <= candidates.size(); ++position) {
    SPIEL_CHECK_TRUE(positions[position]);
  }
  std::sort(candidates.begin(), candidates.end(), [&](MaterialIndex left,
                                                       MaterialIndex right) {
    return std::tie(data.materials[left].position, left) >
           std::tie(data.materials[right].position, right);
  });
  return candidates;
}

std::vector<MaterialIndex> GateCandidates(const DuelStateData& data) {
  std::vector<MaterialIndex> candidates;
  std::array<bool, 6> types{};
  for (MaterialIndex material : Materials(MaterialKind::kDivinity)) {
    const MaterialPlacement& placement = data.materials[material];
    if (placement.zone != Zone::kSelection || placement.position <= 1800 ||
        placement.position > 1805) {
      continue;
    }
    const auto ref = ToMaterialRef(material);
    SPIEL_CHECK_TRUE(ref.has_value());
    const int type = generated::kDivinities[ref->id - 1].type;
    SPIEL_CHECK_GE(type, 1);
    SPIEL_CHECK_LE(type, 5);
    SPIEL_CHECK_EQ(placement.position, 1800 + type);
    SPIEL_CHECK_TRUE(!types[type]);
    types[type] = true;
    SPIEL_CHECK_EQ(placement.owner, -1);
    SPIEL_CHECK_EQ(placement.known_to, kKnownToBoth);
    SPIEL_CHECK_EQ(
        placement.flags,
        static_cast<MaterialFlags>(MaterialFlag::kFaceUp));
    candidates.push_back(material);
  }
  std::sort(candidates.begin(), candidates.end());
  return candidates;
}

std::vector<MaterialIndex> EnkiRewardCandidates(const DuelStateData& data) {
  std::vector<MaterialIndex> candidates;
  std::array<bool, 3> positions{};
  for (MaterialIndex material : Materials(MaterialKind::kProgress)) {
    const MaterialPlacement& placement = data.materials[material];
    if (placement.zone != Zone::kSelection || placement.position <= 2800 ||
        placement.position > 2802) {
      continue;
    }
    SPIEL_CHECK_EQ(placement.owner, -1);
    SPIEL_CHECK_EQ(placement.known_to, kKnownToBoth);
    SPIEL_CHECK_EQ(
        placement.flags,
        static_cast<MaterialFlags>(MaterialFlag::kFaceUp));
    const int position = placement.position - 2800;
    SPIEL_CHECK_TRUE(!positions[position]);
    positions[position] = true;
    candidates.push_back(material);
  }
  SPIEL_CHECK_LE(candidates.size(), 2);
  for (std::size_t position = 1; position <= candidates.size(); ++position) {
    SPIEL_CHECK_TRUE(positions[position]);
  }
  return candidates;
}

void RevealDecreesForPlace(DuelStateData& data, Player actor, int chamber) {
  SPIEL_CHECK_GE(chamber, 1);
  SPIEL_CHECK_LE(chamber, 6);
  for (MaterialIndex material : Materials(MaterialKind::kDecree)) {
    MaterialPlacement& placement = data.materials[material];
    if (placement.zone != Zone::kBoard ||
        placement.position / 10 != chamber ||
        (placement.position % 10 != 1 && placement.position % 10 != 2) ||
        (placement.known_to == kKnownToBoth &&
         HasFlag(placement, MaterialFlag::kFaceUp))) {
      continue;
    }
    SPIEL_CHECK_EQ(placement.owner, -1);
    placement.known_to = kKnownToBoth;
    placement.flags |= static_cast<MaterialFlags>(MaterialFlag::kFaceUp);
    AppendDiscovery(data, actor, material);
  }
}

bool ApplyDecreeNineTransition(DuelStateData& data,
                               std::optional<Player> old_controller) {
  const std::optional<Player> new_controller =
      rules::DecreeController(data, 9);
  if (old_controller == new_controller) return false;
  const NodeSource source = MaterialNodeSource(
      Material(MaterialKind::kDecree, 9));
  if (!old_controller) {
    return ApplyMilitary(data, *new_controller, 1, source);
  }
  if (!new_controller) {
    return ApplyMilitary(data, 1 - *old_controller, 1, source);
  }
  return ApplyMilitary(data, *new_controller, 2, source);
}

bool DecreeInPlay(const DuelStateData& data, std::int16_t id) {
  return data.materials[Material(MaterialKind::kDecree, id)].zone ==
         Zone::kBoard;
}

std::optional<std::int16_t> BuildingRewardDecree(
    generated::BuildingType type) {
  switch (type) {
    case generated::BuildingType::kBlue:
      return 1;
    case generated::BuildingType::kGreen:
      return 2;
    case generated::BuildingType::kYellow:
      return 3;
    case generated::BuildingType::kRed:
      return 4;
    case generated::BuildingType::kNone:
    case generated::BuildingType::kBrown:
    case generated::BuildingType::kGrey:
    case generated::BuildingType::kPurple:
    case generated::BuildingType::kSenator:
      return std::nullopt;
  }
  return std::nullopt;
}

void AwardDecreeCoins(DuelStateData& data, std::int16_t decree,
                      int coins) {
  const std::optional<Player> controller =
      rules::DecreeController(data, decree);
  if (!controller) return;
  data.players[*controller].coins = CoinBalance(
      static_cast<std::int64_t>(data.players[*controller].coins) + coins);
}

std::optional<MaterialIndex> DecreeAt(const DuelStateData& data, int chamber,
                                      int slot) {
  SPIEL_CHECK_GE(chamber, 1);
  SPIEL_CHECK_LE(chamber, 6);
  SPIEL_CHECK_GE(slot, 1);
  SPIEL_CHECK_LE(slot, 2);
  std::optional<MaterialIndex> result;
  for (MaterialIndex material : Materials(MaterialKind::kDecree)) {
    const MaterialPlacement& placement = data.materials[material];
    if (placement.zone != Zone::kBoard ||
        placement.position != chamber * 10 + slot) {
      continue;
    }
    SPIEL_CHECK_TRUE(!result.has_value());
    result = material;
  }
  return result;
}

std::int64_t MaximumFutureCoinGain(const DuelStateData& data, Player player) {
  if (data.current.kind == NodeKind::kTerminal)
    return 0;

  std::int64_t remaining_buildings = 0;
  std::int64_t remaining_yellow_buildings = 0;
  std::int64_t remaining_decree_reward_buildings = 0;
  std::int64_t future_gain = 0;
  const auto maximum_dynamic_building_gain =
      [](const generated::BuildingData& building) -> std::int64_t {
    std::int64_t gain = 8LL * building.coins_per_wonder;
    gain += static_cast<std::int64_t>(generated::kBuildings.size()) *
            building.coins_per_building_amount;
    if (building.guild_reward_building_types_mask != 0) {
      gain += generated::kBuildings.size();
    }
    return gain;
  };
  for (std::int16_t id = 1;
       id <= static_cast<std::int16_t>(generated::kBuildings.size()); ++id) {
    const MaterialPlacement& placement =
        data.materials[Material(MaterialKind::kBuilding, id)];
    const generated::BuildingData& building = generated::kBuildings[id - 1];
    if (placement.zone == Zone::kDiscard) {
      if (building.type == generated::BuildingType::kYellow) {
        ++remaining_yellow_buildings;
      }
      future_gain += std::max<std::int64_t>(0, building.item.coins);
      future_gain += maximum_dynamic_building_gain(building);
      continue;
    }
    if (placement.zone == Zone::kPlayerArea ||
        placement.zone == Zone::kWonderFoundation) {
      continue;
    }
    ++remaining_buildings;
    const std::optional<std::int16_t> reward_decree =
        BuildingRewardDecree(building.type);
    if (reward_decree && DecreeInPlay(data, *reward_decree)) {
      ++remaining_decree_reward_buildings;
    }
    if (building.type == generated::BuildingType::kYellow) {
      ++remaining_yellow_buildings;
    }
    future_gain += std::max<std::int64_t>(0, building.item.coins);
    future_gain += maximum_dynamic_building_gain(building);
  }

  future_gain += remaining_buildings *
                 (2 +
                  rules::BuiltBuildingCount(data, player,
                                            generated::BuildingType::kYellow) +
                  remaining_yellow_buildings);
  future_gain += remaining_decree_reward_buildings * 3;
  future_gain += remaining_buildings * 4;
  future_gain += (remaining_buildings + 8) * 256;
  if (DecreeInPlay(data, 13)) future_gain += remaining_buildings * 2;
  for (std::int16_t id = 1;
       id <= static_cast<std::int16_t>(generated::kWonders.size()); ++id) {
    const MaterialPlacement& placement =
        data.materials[Material(MaterialKind::kWonder, id)];
    if (!HasFlag(placement, MaterialFlag::kConstructed)) {
      future_gain +=
          std::max<std::int64_t>(0, generated::kWonders[id - 1].item.coins);
      if (DecreeInPlay(data, 14)) future_gain += 3;
    }
  }
  for (std::int16_t id = 1;
       id <= static_cast<std::int16_t>(generated::kDivinities.size()); ++id) {
    const MaterialPlacement& placement =
        data.materials[Material(MaterialKind::kDivinity, id)];
    if (placement.zone != Zone::kPlayerArea) {
      future_gain += std::max<std::int64_t>(
          0, generated::kDivinities[id - 1].item.coins);
    }
  }
  for (std::int16_t id = 1;
       id <= static_cast<std::int16_t>(generated::kProgressTokens.size());
       ++id) {
    const MaterialPlacement& placement =
        data.materials[Material(MaterialKind::kProgress, id)];
    if (placement.zone != Zone::kPlayerArea) {
      future_gain += std::max<std::int64_t>(
          0, generated::kProgressTokens[id - 1].coins);
    }
  }
  return future_gain;
}

bool ResolveConstructedBuilding(DuelStateData& data, Player actor,
                                MaterialIndex building_material) {
  const auto ref = ToMaterialRef(building_material);
  SPIEL_CHECK_TRUE(ref.has_value());
  SPIEL_CHECK_TRUE(ref->kind == MaterialKind::kBuilding);
  const NodeSource source = MaterialNodeSource(building_material);
  const generated::BuildingData& building = generated::kBuildings[ref->id - 1];
  const bool science_pair =
      building.item.scientific_symbol > 0 &&
      ScientificSymbolCount(data, actor, building.item.scientific_symbol) > 0;
  data.materials[building_material] = {
      Zone::kPlayerArea, ref->id, static_cast<std::int8_t>(actor),
      kKnownToBoth,
      static_cast<MaterialFlags>(MaterialFlag::kFaceUp) |
          static_cast<MaterialFlags>(MaterialFlag::kConstructed)};
  int dynamic_coins =
      building.coins_per_wonder * ConstructedWonderCount(data, actor);
  if (building.coins_per_building_type != generated::BuildingType::kNone) {
    dynamic_coins +=
        building.coins_per_building_amount *
        rules::BuiltBuildingCount(data, actor,
                                  building.coins_per_building_type);
  }
  if (building.guild_reward_building_types_mask != 0) {
    std::array<int, 2> matching{};
    for (int type = static_cast<int>(generated::BuildingType::kBrown);
         type <= static_cast<int>(generated::BuildingType::kSenator); ++type) {
      if ((building.guild_reward_building_types_mask & (1U << type)) == 0) {
        continue;
      }
      for (Player city = 0; city < 2; ++city) {
        matching[city] += rules::BuiltBuildingCount(
            data, city, static_cast<generated::BuildingType>(type));
      }
    }
    dynamic_coins += std::max(matching[0], matching[1]);
  }
  data.players[actor].coins = CoinBalance(
      static_cast<std::int64_t>(data.players[actor].coins) + dynamic_coins);
  if (building.subtype == generated::BuildingSubtype::kPolitician) {
    const int blue =
        rules::BuiltBuildingCount(data, actor,
                                  generated::BuildingType::kBlue) +
        (rules::ControlsDecree(data, actor, 12) ? 2 : 0);
    const int actions = blue >= 4 ? 3 : blue >= 2 ? 2 : 1;
    NodeKind kind = NodeKind::kSenateActionsLeft;
    if (building.senate_section == 2) {
      kind = NodeKind::kSenateActionsCenter;
    } else if (building.senate_section == 3) {
      kind = NodeKind::kSenateActionsRight;
    } else {
      SPIEL_CHECK_EQ(building.senate_section, 1);
    }
    for (int index = 0; index < actions; ++index) {
      data.pending.push_back({kind, actor, source});
    }
  } else if (building.subtype ==
             generated::BuildingSubtype::kConspirator) {
    SPIEL_CHECK_TRUE(data.pending_turn.has_value());
    if (rules::ControlsDecree(data, actor, 16)) {
      data.pending_turn->extra_turn = true;
    }
    data.pending.push_back(
        {NodeKind::kChooseConspiratorAction, actor, source});
  }
  if (science_pair && HasBoardProgressToken(data)) {
    data.pending.push_back(
        {NodeKind::kChooseProgressToken, actor, source});
  }
  const bool scalars_interrupted =
      ApplyBuildingScalars(data, actor, building, source);
  if (const std::optional<std::int16_t> decree =
          BuildingRewardDecree(building.type)) {
    AwardDecreeCoins(data, *decree, data.tracks.age);
  }
  if (scalars_interrupted) return true;
  if (ApplyImmediateTerminal(data)) return true;
  if (!data.pending.empty()) {
    ContinuePending(data);
    return true;
  }
  return false;
}

bool AcquireProgressToken(DuelStateData& data, Player actor,
                          MaterialIndex token) {
  const auto ref = ToMaterialRef(token);
  SPIEL_CHECK_TRUE(ref.has_value());
  SPIEL_CHECK_TRUE(ref->kind == MaterialKind::kProgress);
  const NodeSource source = MaterialNodeSource(token);
  const generated::ItemData& item = generated::kProgressTokens[ref->id - 1];
  const bool science_pair =
      item.scientific_symbol > 0 &&
      ScientificSymbolCount(data, actor, item.scientific_symbol) > 0;
  data.materials[token] = {
      Zone::kPlayerArea, ref->id, static_cast<std::int8_t>(actor),
      kKnownToBoth, static_cast<MaterialFlags>(MaterialFlag::kFaceUp)};
  if (ApplyItemScalars(data, actor, item, source)) return true;
  AppendDiscovery(data, actor, token);
  if (ApplyImmediateTerminal(data)) return true;
  if (science_pair && HasBoardProgressToken(data)) {
    data.current = {NodeKind::kChooseProgressToken, actor, source};
    data.terminal = {TerminalReason::kNone, kInvalidPlayer};
    return true;
  }
  return false;
}

std::vector<MaterialIndex> DivinityOfferings(
    const generated::CanonicalAction& canonical) {
  std::vector<MaterialIndex> offerings;
  for (std::size_t index = 1; index < canonical.argument_count; ++index) {
    offerings.push_back(
        Material(MaterialKind::kOffering, canonical.arguments[index]));
  }
  return offerings;
}

enum class ActivationMode { kPaid, kFree };

void ResolveDivinity(DuelStateData& data, Player actor,
                     MaterialIndex divinity,
                     Span<const MaterialIndex> offerings,
                     ActivationMode mode,
                     std::optional<ChanceScope>* runtime_shuffle) {
  SPIEL_CHECK_TRUE(runtime_shuffle != nullptr);
  const auto divinity_ref = ToMaterialRef(divinity);
  SPIEL_CHECK_TRUE(divinity_ref.has_value());
  SPIEL_CHECK_TRUE(divinity_ref->kind == MaterialKind::kDivinity);
  const NodeSource source = MaterialNodeSource(divinity);
  const generated::ItemData& item =
      generated::kDivinities[divinity_ref->id - 1].item;
  const bool science_pair =
      item.scientific_symbol > 0 &&
      ScientificSymbolCount(data, actor, item.scientific_symbol) > 0;
  if (mode == ActivationMode::kPaid) {
    const int cost =
        rules::PantheonActivationCost(data, actor, divinity, offerings);
    SpendCoins(data, actor, cost);
    for (MaterialIndex offering : offerings) {
      const auto offering_ref = ToMaterialRef(offering);
      SPIEL_CHECK_TRUE(offering_ref.has_value());
      data.materials[offering] = {
          Zone::kDiscard, offering_ref->id, -1, kKnownToBoth,
          static_cast<MaterialFlags>(MaterialFlag::kFaceUp)};
    }
    BeginPendingTurn(data, actor, false);
  } else {
    SPIEL_CHECK_TRUE(offerings.empty());
    SPIEL_CHECK_TRUE(data.pending_turn.has_value());
    SPIEL_CHECK_EQ(data.pending_turn->actor, actor);
  }
  data.materials[divinity] = {
      Zone::kPlayerArea, divinity_ref->id, static_cast<std::int8_t>(actor),
      kKnownToBoth, static_cast<MaterialFlags>(MaterialFlag::kFaceUp)};
  if (divinity_ref->id == 4) data.players[actor].astarte_coins += 7;
  if (ApplyItemScalars(data, actor, item, source)) return;
  if (ApplyImmediateTerminal(data)) return;
  if (science_pair && HasBoardProgressToken(data)) {
    data.current = {NodeKind::kChooseProgressToken, actor, source};
    data.terminal = {TerminalReason::kNone, kInvalidPlayer};
    return;
  }
  if (divinity_ref->id == 3 && !NisabaBuildingCandidates(data, actor).empty()) {
    data.current = {NodeKind::kPlaceSnakeToken, actor, source};
    data.terminal = {TerminalReason::kNone, kInvalidPlayer};
    return;
  }
  if (divinity_ref->id == 5 && !BaalBuildingCandidates(data, actor).empty()) {
    data.current = {NodeKind::kTakeBuilding, actor, source};
    data.terminal = {TerminalReason::kNone, kInvalidPlayer};
    return;
  }
  if (divinity_ref->id == 8 && !DiscardedBuildingCandidates(data).empty()) {
    data.current = {NodeKind::kChooseDiscardedBuilding, actor, source};
    data.terminal = {TerminalReason::kNone, kInvalidPlayer};
    return;
  }
  if (divinity_ref->id == 9 && !ZeusDraftCandidates(data).empty()) {
    data.current = {NodeKind::kDiscardAgeCard, actor, source};
    data.terminal = {TerminalReason::kNone, kInvalidPlayer};
    return;
  }
  if (divinity_ref->id == 10 &&
      !ConstructedWonderCandidates(data).empty()) {
    data.current = {NodeKind::kDeconstructWonder, actor, source};
    data.terminal = {TerminalReason::kNone, kInvalidPlayer};
    return;
  }
  if (divinity_ref->id == 11 &&
      !DiscardedBuildingCandidates(data).empty() &&
      !UnconstructedWonderCandidates(data, actor).empty()) {
    data.current = {
        NodeKind::kConstructWonderWithDiscardedBuilding, actor, source};
    data.terminal = {TerminalReason::kNone, kInvalidPlayer};
    return;
  }
  if (divinity_ref->id == 12 &&
      !UnconstructedWonderCandidates(data, 1 - actor).empty()) {
    data.current = {NodeKind::kTakeUnconstructedWonder, actor, source};
    data.terminal = {TerminalReason::kNone, kInvalidPlayer};
    return;
  }
  if (divinity_ref->id == 14) {
    data.current = {NodeKind::kPlaceMinervaToken, actor, source};
    data.terminal = {TerminalReason::kNone, kInvalidPlayer};
    return;
  }
  if (divinity_ref->id == 15 && !AvailableMilitaryTokens(data).empty()) {
    data.current = {NodeKind::kDiscardMilitaryToken, actor, source};
    data.terminal = {TerminalReason::kNone, kInvalidPlayer};
    return;
  }
  if (divinity_ref->id == 16) {
    std::vector<std::pair<int, MaterialIndex>> candidates;
    for (int type = 1; type <= 5; ++type) {
      const std::vector<MaterialIndex> deck =
          DivinityDeckCandidates(data, type);
      if (!deck.empty()) candidates.push_back({type, deck.front()});
    }
    if (!candidates.empty()) {
      for (const auto& [type, material] : candidates) {
        data.materials[material] = {
            Zone::kSelection, static_cast<std::int16_t>(1800 + type), -1,
            kKnownToBoth,
            static_cast<MaterialFlags>(MaterialFlag::kFaceUp)};
        AppendDiscovery(data, actor, material);
      }
      data.current = {
          NodeKind::kChooseDivinityFromTopCards, actor, source};
      data.terminal = {TerminalReason::kNone, kInvalidPlayer};
      return;
    }
  }
  if (divinity_ref->id == 1 && !EnkiRewardCandidates(data).empty()) {
    data.current = {NodeKind::kChooseEnkiProgressToken, actor, source};
    data.terminal = {TerminalReason::kNone, kInvalidPlayer};
    return;
  }
  ContinuePending(data);
}

void ResolveConstructedWonder(
    DuelStateData& data, Player actor, MaterialIndex building_material,
    MaterialIndex wonder_material,
    std::optional<ChanceScope>* runtime_shuffle) {
  SPIEL_CHECK_TRUE(runtime_shuffle != nullptr);
  const auto building_ref = ToMaterialRef(building_material);
  const auto wonder_ref = ToMaterialRef(wonder_material);
  SPIEL_CHECK_TRUE(building_ref.has_value());
  SPIEL_CHECK_TRUE(wonder_ref.has_value());
  SPIEL_CHECK_TRUE(building_ref->kind == MaterialKind::kBuilding);
  SPIEL_CHECK_TRUE(wonder_ref->kind == MaterialKind::kWonder);
  const generated::WonderData& wonder =
      generated::kWonders[wonder_ref->id - 1];
  const NodeSource source = MaterialNodeSource(wonder_material);
  const bool extra_turn =
      wonder.extra_turn ||
      IsOwnedBy(data, Material(MaterialKind::kProgress, 9), actor);
  if (data.pending_turn) {
    SPIEL_CHECK_EQ(data.pending_turn->actor, actor);
    data.pending_turn->extra_turn =
        data.pending_turn->extra_turn || extra_turn;
  } else {
    BeginPendingTurn(data, actor, extra_turn);
  }
  data.materials[building_material] = {
      Zone::kWonderFoundation, wonder_ref->id,
      static_cast<std::int8_t>(actor), kKnownToBoth,
      static_cast<MaterialFlags>(MaterialFlag::kFaceUp)};
  MaterialPlacement& wonder_placement = data.materials[wonder_material];
  wonder_placement.flags |=
      static_cast<MaterialFlags>(MaterialFlag::kFaceUp) |
      static_cast<MaterialFlags>(MaterialFlag::kConstructed);
  wonder_placement.known_to = kKnownToBoth;
  if (rules::BuiltWonderCount(data) == 7) {
    RemoveUnconstructedWonders(data);
  }
  const std::vector<MaterialIndex> opponent_buildings =
      wonder.discard_opponent_building == generated::BuildingType::kNone
          ? std::vector<MaterialIndex>{}
          : OpponentBuildingCandidates(data, actor,
                                       wonder.discard_opponent_building);
  if (!opponent_buildings.empty()) {
    data.pending_opponent_building_type = wonder.discard_opponent_building;
    data.pending.push_back(
        {NodeKind::kChooseOpponentBuilding, actor, source});
  }
  const bool scalars_interrupted =
      ApplyWonderScalars(data, actor, wonder, source);
  AwardDecreeCoins(data, 14, data.tracks.age);
  if (scalars_interrupted) {
    const auto choice = std::find_if(
        data.pending.begin(), data.pending.end(), [&](const NodeFrame& node) {
          return node.kind == NodeKind::kChooseOpponentBuilding &&
                 node.actor == actor && node.source == source;
        });
    if (data.terminal.reason == TerminalReason::kNone &&
        choice != data.pending.end()) {
      const NodeFrame interrupted = data.current;
      data.pending.erase(choice);
      data.pending.push_back(interrupted);
      data.current = {
          NodeKind::kChooseOpponentBuilding, actor, source};
    }
    return;
  }
  if (ApplyImmediateTerminal(data)) return;
  if (!opponent_buildings.empty()) {
    ContinuePending(data);
    return;
  }
  if (wonder_ref->id == 5 && !DiscardedBuildingCandidates(data).empty()) {
    data.current = {NodeKind::kChooseDiscardedBuilding, actor, source};
    data.terminal = {TerminalReason::kNone, kInvalidPlayer};
    return;
  }
  if (wonder.progress_token_from_box) {
    data.current = {
        NodeKind::kChooseProgressTokenFromBox, actor, source};
    data.terminal = {TerminalReason::kNone, kInvalidPlayer};
    *runtime_shuffle = ChanceScope::kGreatLibraryBox;
    return;
  }
  if (wonder_ref->id == 13 &&
      !UnpreparedConspiracyCandidates(data, actor).empty()) {
    data.current = {
        NodeKind::kTriggerUnpreparedConspiracy, actor, source};
    data.terminal = {TerminalReason::kNone, kInvalidPlayer};
    return;
  }
  if (wonder_ref->id == 14) {
    if (data.senate_reserve[actor] > 0) {
      data.pending.push_back({NodeKind::kMoveInfluence, actor, source});
      data.current = {NodeKind::kPlaceInfluence, actor, source};
      data.terminal = {TerminalReason::kNone, kInvalidPlayer};
      return;
    }
    if (HasOwnedInfluence(data, actor)) {
      data.current = {NodeKind::kMoveInfluence, actor, source};
      data.terminal = {TerminalReason::kNone, kInvalidPlayer};
      return;
    }
  }
  if (wonder_ref->id == 16) {
    bool has_deck = false;
    for (int type = 1; type <= 5; ++type) {
      has_deck = has_deck || !DivinityDeckCandidates(data, type).empty();
    }
    if (has_deck) {
      data.current = {NodeKind::kChooseDivinityDeck, actor, source};
      data.terminal = {TerminalReason::kNone, kInvalidPlayer};
      return;
    }
  }
  ContinuePending(data);
}

void ApplyMainAction(DuelStateData& data, Action action,
                     const generated::CanonicalAction& canonical,
                     std::optional<ChanceScope>* runtime_shuffle) {
  const Player actor = data.current.actor;
  if (canonical.kind == generated::ActionKind::kActivateDivinity) {
    AppendPublicAction(data, actor, action);
    const MaterialIndex divinity =
        Material(MaterialKind::kDivinity, canonical.arguments[0]);
    const std::vector<MaterialIndex> offerings = DivinityOfferings(canonical);
    ResolveDivinity(data, actor, divinity, offerings, ActivationMode::kPaid,
                    runtime_shuffle);
    return;
  }
  if (canonical.kind == generated::ActionKind::kPrepareConspiracy) {
    const std::int16_t building_id = canonical.arguments[0];
    const std::int16_t conspiracy_id = canonical.arguments[1];
    const MaterialIndex building =
        Material(MaterialKind::kBuilding, building_id);
    const MaterialIndex conspiracy =
        Material(MaterialKind::kConspiracy, conspiracy_id);
    MaterialPlacement& conspiracy_placement = data.materials[conspiracy];
    SPIEL_CHECK_TRUE(conspiracy_placement.zone == Zone::kPlayerArea);
    SPIEL_CHECK_EQ(conspiracy_placement.owner, actor);
    SPIEL_CHECK_TRUE(!HasFlag(conspiracy_placement,
                             MaterialFlag::kPrepared));
    SPIEL_CHECK_TRUE(!HasFlag(conspiracy_placement,
                             MaterialFlag::kTriggered));
    const std::int16_t foundation_position = conspiracy_placement.position;
    SPIEL_CHECK_GT(foundation_position, 0);
    AppendPrivateAction(data, actor, action, Zone::kConspiracyFoundation,
                        foundation_position);
    data.materials[building] = {
        Zone::kConspiracyFoundation, foundation_position,
        static_cast<std::int8_t>(actor), kKnownToBoth,
        static_cast<MaterialFlags>(MaterialFlag::kFaceUp)};
    conspiracy_placement.flags |=
        static_cast<MaterialFlags>(MaterialFlag::kPrepared);
    FinishTurn(data, actor, false);
    return;
  }
  const std::int16_t building_id = canonical.arguments[0];
  const MaterialIndex building_material =
      Material(MaterialKind::kBuilding, building_id);
  AppendPublicAction(data, actor, action);

  if (canonical.kind == generated::ActionKind::kDiscardBuilding) {
    data.materials[building_material] = {
        Zone::kDiscard, building_id, -1, kKnownToBoth,
        static_cast<MaterialFlags>(MaterialFlag::kFaceUp)};
    data.players[actor].coins = CoinBalance(
        static_cast<std::int64_t>(data.players[actor].coins) + 2 +
        rules::BuiltBuildingCount(data, actor,
                                  generated::BuildingType::kYellow) +
        (rules::ControlsDecree(data, actor, 13) ? 2 : 0));
    FinishTurn(data, actor, false);
    return;
  }

  if (canonical.kind == generated::ActionKind::kConstructBuilding) {
    const std::vector<rules::PaymentPlan> payments =
        rules::MinimumPaymentPlans(data, actor, building_material);
    if (RequiresPaymentChoice(data, actor, payments)) {
      data.current = {NodeKind::kChoosePaymentPlan, actor,
                      MaterialNodeSource(building_material)};
      data.terminal = {TerminalReason::kNone, kInvalidPlayer};
      return;
    }
    ApplyConstructionPayment(data, actor, payments.front());
    ApplyUrbanismReward(data, actor, payments.front());
    BeginPendingTurn(data, actor, false);
    if (!ResolveConstructedBuilding(data, actor, building_material)) {
      FinishPendingTurn(data);
    }
    return;
  }

  SPIEL_CHECK_TRUE(canonical.kind ==
                   generated::ActionKind::kConstructWonder);
  const std::int16_t wonder_id = canonical.arguments[1];
  const MaterialIndex wonder_material =
      Material(MaterialKind::kWonder, wonder_id);
  const rules::PaymentPlan payment =
      rules::MinimumPayment(data, actor, wonder_material);
  ApplyConstructionPayment(data, actor, payment);
  ResolveConstructedWonder(data, actor, building_material, wonder_material,
                           runtime_shuffle);
}

void ApplyPaymentChoice(DuelStateData& data, Action action,
                        generated::Resource ignored_cost) {
  const Player actor = data.current.actor;
  const generated::CanonicalAction& construction =
      PendingPaymentConstructionAction(data);
  const MaterialIndex building = Material(
      MaterialKind::kBuilding, construction.arguments[0]);
  const std::vector<rules::PaymentPlan> plans = PendingPaymentPlans(data);
  const auto selected =
      std::find_if(plans.begin(), plans.end(), [&](const auto& plan) {
        return plan.ignored_cost == ignored_cost;
      });
  SPIEL_CHECK_TRUE(selected != plans.end());
  AppendPublicAction(data, actor, action);
  ApplyConstructionPayment(data, actor, *selected);
  ApplyUrbanismReward(data, actor, *selected);
  BeginPendingTurn(data, actor, false);
  if (!ResolveConstructedBuilding(data, actor, building)) {
    FinishPendingTurn(data);
  }
}

void ApplyProgressChoice(DuelStateData& data, Action action,
                         const generated::CanonicalAction& canonical) {
  const Player actor = data.current.actor;
  const std::int16_t token_id = canonical.arguments[0];
  const MaterialIndex token = Material(MaterialKind::kProgress, token_id);
  AppendPublicAction(data, actor, action);
  if (!AcquireProgressToken(data, actor, token)) ContinuePending(data);
}

void ApplyDiscardedBuildingChoice(
    DuelStateData& data, Action action,
    const generated::CanonicalAction& canonical) {
  const Player actor = data.current.actor;
  const MaterialIndex building =
      Material(MaterialKind::kBuilding, canonical.arguments[0]);
  AppendPublicAction(data, actor, action);
  if (!ResolveConstructedBuilding(data, actor, building)) {
    ContinuePending(data);
  }
}

void ApplyProgressFromBoxChoice(
    DuelStateData& data, Action action,
    const generated::CanonicalAction& canonical) {
  const Player actor = data.current.actor;
  const MaterialIndex selected =
      Material(MaterialKind::kProgress, canonical.arguments[0]);
  const MaterialPlacement& selected_placement = data.materials[selected];
  const bool espionage =
      selected_placement.zone == Zone::kSelection &&
      selected_placement.position > 3000 &&
      selected_placement.position <= 3015;
  const int position_floor = espionage ? 3000 : 2600;
  const int position_ceiling = espionage ? 3015 : 2610;
  AppendPrivateAction(data, actor, action);
  for (MaterialIndex material : Materials(MaterialKind::kProgress)) {
    MaterialPlacement& placement = data.materials[material];
    if (placement.zone != Zone::kSelection ||
        placement.position <= position_floor ||
        placement.position > position_ceiling ||
        placement.known_to != KnownToPlayer(actor)) {
      continue;
    }
    if (material != selected) {
      placement = {Zone::kBox, 0, -1, kKnownToNone, 0};
    }
  }
  if (!AcquireProgressToken(data, actor, selected)) ContinuePending(data);
}

void ApplyMythologyDivinityChoice(
    DuelStateData& data, Action action,
    const generated::CanonicalAction& canonical) {
  const Player actor = data.current.actor;
  const MaterialIndex selected =
      Material(MaterialKind::kDivinity, canonical.arguments[0]);
  const int space = canonical.arguments[1];
  const std::vector<MaterialIndex> candidates =
      MythologySelectionCandidates(data, actor);
  const auto selected_ref = ToMaterialRef(selected);
  SPIEL_CHECK_TRUE(selected_ref.has_value());
  const int type = generated::kDivinities[selected_ref->id - 1].type;
  AppendPrivateAction(data, actor, action, Zone::kPantheon,
                      static_cast<std::int16_t>(space));

  std::vector<MaterialIndex> returned;
  for (MaterialIndex candidate : candidates) {
    if (candidate != selected) returned.push_back(candidate);
  }
  const std::vector<MaterialIndex> deck =
      DivinityDeckCandidates(data, type);
  for (MaterialIndex remnant : returned) {
    const auto remnant_ref = ToMaterialRef(remnant);
    SPIEL_CHECK_TRUE(remnant_ref.has_value());
    const std::uint8_t known_to =
        data.materials[remnant].known_to | KnownToPlayer(actor);
    data.materials[remnant] = {
        Zone::kDeck,
        static_cast<std::int16_t>(type * 10 + deck.size() + 1), -1,
        known_to, 0};
  }
  const std::uint8_t selected_known_to =
      data.materials[selected].known_to | KnownToPlayer(actor);
  data.materials[selected] = {
      Zone::kPantheon, static_cast<std::int16_t>(space), -1,
      selected_known_to, 0};
  ContinuePending(data);
}

void ApplyOpponentBuildingChoice(
    DuelStateData& data, Action action,
    const generated::CanonicalAction& canonical) {
  const Player actor = data.current.actor;
  const std::int16_t id = canonical.arguments[0];
  const MaterialIndex material = Material(MaterialKind::kBuilding, id);
  AppendPublicAction(data, actor, action);
  data.materials[material] = {
      Zone::kDiscard, id, -1, kKnownToBoth,
      static_cast<MaterialFlags>(MaterialFlag::kFaceUp)};
  data.pending_opponent_building_type = generated::BuildingType::kNone;
  ContinuePending(data);
}

void ApplyLockProgressChoice(
    DuelStateData& data, Action action,
    const generated::CanonicalAction& canonical) {
  const Player actor = data.current.actor;
  const MaterialIndex selected =
      Material(MaterialKind::kProgress, canonical.arguments[0]);
  MaterialPlacement& placement = data.materials[selected];
  const bool private_selection =
      placement.zone == Zone::kSelection && placement.position > 2900 &&
      placement.position <= 2915;
  const MaterialPlacement& conspiracy =
      data.materials[Material(MaterialKind::kConspiracy, 5)];
  SPIEL_CHECK_TRUE(conspiracy.zone == Zone::kPlayerArea);
  SPIEL_CHECK_EQ(conspiracy.owner, actor);
  SPIEL_CHECK_GT(conspiracy.position, 0);
  if (private_selection) {
    AppendPrivateAction(data, actor, action, Zone::kConspiracyFoundation,
                        conspiracy.position);
  } else {
    AppendPublicAction(data, actor, action);
  }
  for (MaterialIndex material : Materials(MaterialKind::kProgress)) {
    MaterialPlacement& candidate = data.materials[material];
    if (candidate.zone == Zone::kSelection && candidate.position > 2900 &&
        candidate.position <= 2915 && material != selected) {
      candidate = {Zone::kBox, 0, -1, kKnownToNone, 0};
    }
  }
  const std::uint8_t known_to = placement.known_to;
  placement = {Zone::kConspiracyFoundation, conspiracy.position,
               static_cast<std::int8_t>(actor), known_to,
               static_cast<MaterialFlags>(MaterialFlag::kLocked)};
  ContinuePending(data);
}

void ApplyLastRowBuildingChoice(
    DuelStateData& data, Action action,
    const generated::CanonicalAction& canonical) {
  const Player actor = data.current.actor;
  const NodeSource source = data.current.source;
  const MaterialIndex building =
      Material(MaterialKind::kBuilding, canonical.arguments[0]);
  AppendPublicAction(data, actor, action);
  data.pending.push_back(
      {NodeKind::kRevealDraftAfterConspiracyDiscard, actor, source});
  if (!ResolveConstructedBuilding(data, actor, building)) {
    ContinuePending(data);
  }
}

void ApplyBoxBuildingChoice(
    DuelStateData& data, Action action,
    const generated::CanonicalAction& canonical) {
  const Player actor = data.current.actor;
  const MaterialIndex selected =
      Material(MaterialKind::kBuilding, canonical.arguments[0]);
  AppendPublicAction(data, actor, action);
  for (MaterialIndex material : TreasonBuildingCandidates(data, actor)) {
    if (material != selected) data.materials[material].known_to = kKnownToNone;
  }
  if (!ResolveConstructedBuilding(data, actor, selected)) {
    ContinuePending(data);
  }
}

void ApplyCuriaChoice(DuelStateData& data, Action action,
                      const generated::CanonicalAction& canonical) {
  const Player actor = data.current.actor;
  const NodeSource source = data.current.source;
  const MaterialIndex selected =
      Material(MaterialKind::kConspiracy, canonical.arguments[0]);
  const std::vector<MaterialIndex> candidates =
      CuriaSelectionCandidates(data, actor);
  AppendPrivateAction(data, actor, action);
  int owned = 0;
  for (MaterialIndex material : Materials(MaterialKind::kConspiracy)) {
    const MaterialPlacement& placement = data.materials[material];
    if (placement.zone == Zone::kPlayerArea && placement.owner == actor) {
      ++owned;
    }
  }
  const std::uint8_t selected_known_to = KnownToPlayer(actor);
  data.materials[selected] = {
      Zone::kPlayerArea, static_cast<std::int16_t>(owned + 1),
      static_cast<std::int8_t>(actor), selected_known_to, 0};
  std::vector<MaterialIndex> remnants;
  for (MaterialIndex candidate : candidates) {
    if (candidate != selected) remnants.push_back(candidate);
  }
  for (MaterialIndex remnant : remnants) {
    data.materials[remnant].position = 1301;
  }
  if (remnants.empty()) {
    ContinuePending(data);
  } else {
    data.current = {
        NodeKind::kChooseConspireRemnantPosition, actor, source};
    data.terminal = {TerminalReason::kNone, kInvalidPlayer};
  }
}

void ApplyCuriaRemnantPosition(
    DuelStateData& data, Action action,
    const generated::CanonicalAction& canonical) {
  const Player actor = data.current.actor;
  const std::vector<MaterialIndex> remnants =
      CuriaSelectionCandidates(data, actor);
  SPIEL_CHECK_EQ(remnants.size(), 1);
  const MaterialIndex remnant = remnants.front();
  AppendPublicAction(data, actor, action);
  std::vector<MaterialIndex> deck =
      OrderedPlacements(data, MaterialKind::kConspiracy, Zone::kDeck);
  if (canonical.arguments[0] == 1) {
    deck.insert(deck.begin(), remnant);
  } else {
    deck.push_back(remnant);
  }
  for (std::size_t index = 0; index < deck.size(); ++index) {
    MaterialPlacement& placement = data.materials[deck[index]];
    placement.zone = Zone::kDeck;
    placement.position =
        static_cast<std::int16_t>(deck.size() - index);
    placement.owner = -1;
    placement.flags = 0;
    if (deck[index] == remnant) {
      placement.known_to = KnownToPlayer(actor);
    }
  }
  ContinuePending(data);
}

void ApplyConspiratorAction(
    DuelStateData& data, Action action,
    const generated::CanonicalAction& canonical) {
  const Player actor = data.current.actor;
  const NodeSource source = data.current.source;
  AppendPublicAction(data, actor, action);
  if (canonical.kind ==
      generated::ActionKind::kChooseConspiratorPlaceInfluence) {
    data.current = {NodeKind::kPlaceInfluence, actor, source};
    data.terminal = {TerminalReason::kNone, kInvalidPlayer};
    return;
  }
  SPIEL_CHECK_TRUE(canonical.kind == generated::ActionKind::kConspire);
  const std::vector<MaterialIndex> deck =
      OrderedPlacements(data, MaterialKind::kConspiracy, Zone::kDeck);
  const std::vector<MaterialIndex> candidates =
      Prefix(deck, std::min<std::size_t>(2, deck.size()));
  if (candidates.empty()) {
    ContinuePending(data);
    return;
  }
  if (IsOwnedBy(data, Material(MaterialKind::kProgress, 12), actor)) {
    int owned = 0;
    for (MaterialIndex material : Materials(MaterialKind::kConspiracy)) {
      if (IsOwnedBy(data, material, actor)) ++owned;
    }
    for (MaterialIndex candidate : candidates) {
      const std::uint8_t known_to = KnownToPlayer(actor);
      data.materials[candidate] = {
          Zone::kPlayerArea, static_cast<std::int16_t>(++owned),
          static_cast<std::int8_t>(actor), known_to, 0};
      AppendPrivateDiscovery(data, actor, candidate);
    }
    ContinuePending(data);
    return;
  }
  for (std::size_t index = 0; index < candidates.size(); ++index) {
    const MaterialIndex candidate = candidates[index];
    const std::uint8_t known_to = KnownToPlayer(actor);
    data.materials[candidate] = {
        Zone::kSelection,
        static_cast<std::int16_t>(1300 + candidates.size() - index), -1,
        known_to, 0};
    AppendPrivateDiscovery(data, actor, candidate);
  }
  data.current = {NodeKind::kChooseConspiracy, actor, source};
  data.terminal = {TerminalReason::kNone, kInvalidPlayer};
}

void BeginConspiracyEffect(
    DuelStateData& data, Player actor, std::int16_t id,
    std::optional<ChanceScope>* runtime_shuffle) {
  const NodeSource source = MaterialNodeSource(
      Material(MaterialKind::kConspiracy, id));
  if (id >= 1 && id <= 4) {
    data.pending.push_back({NodeKind::kMoveInfluence, actor, source});
  }
  if (id == 1) {
    if (UnconstructedWonderCandidates(data, 1 - actor).empty()) {
      ContinuePending(data);
    } else {
      data.current = {
          NodeKind::kTakeUnconstructedWonder, actor, source};
    }
    return;
  }
  if (id == 2) {
    const std::int32_t transferred = CoinBalance(
        (static_cast<std::int64_t>(data.players[1 - actor].coins) + 1) / 2);
    data.players[1 - actor].coins -= transferred;
    data.players[actor].coins = CoinBalance(
        static_cast<std::int64_t>(data.players[actor].coins) + transferred);
    ContinuePending(data);
    return;
  }
  if (id == 3 || id == 4) {
    const generated::BuildingType type =
        id == 3 ? generated::BuildingType::kBlue
                : generated::BuildingType::kYellow;
    if (OpponentBuildingCandidates(data, actor, type).empty()) {
      ContinuePending(data);
    } else {
      data.pending_opponent_building_type = type;
      data.current = {NodeKind::kChooseOpponentBuilding, actor, source};
    }
    return;
  }
  if (id == 5) {
    const std::vector<MaterialIndex> box = ProgressBoxCandidates(data);
    if (box.empty() && LockProgressCandidates(data, actor).empty()) {
      *runtime_shuffle = ChanceScope::kObscurantismSelection;
      ContinuePending(data);
      return;
    }
    data.current = {NodeKind::kLockProgressToken, actor, source};
    *runtime_shuffle = ChanceScope::kObscurantismSelection;
    return;
  }
  if (id == 7) {
    if (LastRowBuildingCandidates(data).empty()) {
      ContinuePending(data);
    } else {
      data.current = {
          NodeKind::kConstructLastRowBuilding, actor, source};
    }
    return;
  }
  if (id == 8) {
    const std::vector<MaterialIndex> candidates =
        TreasonBuildingCandidates(data, actor);
    if (candidates.empty()) {
      ContinuePending(data);
      return;
    }
    for (MaterialIndex material : candidates) {
      data.materials[material].known_to = KnownToPlayer(actor);
      AppendPrivateDiscovery(data, actor, material);
    }
    data.current = {
        NodeKind::kConstructBuildingFromBox, actor, source};
    return;
  }
  if (id == 9) {
    data.pending.push_back({NodeKind::kMoveInfluence, actor, source});
    if (HasOwnedInfluence(data, 1 - actor)) {
      data.pending.push_back({NodeKind::kRemoveInfluence, actor, source});
    }
    if (data.senate_reserve[actor] > 0) {
      data.current = {NodeKind::kPlaceInfluence, actor, source};
    } else {
      ContinuePending(data);
    }
    return;
  }
  if (id == 10) {
    *runtime_shuffle = ChanceScope::kEspionageSelection;
    if (ProgressBoxCandidates(data).empty()) {
      ContinuePending(data);
    } else {
      data.current = {
          NodeKind::kChooseProgressTokenFromBox, actor, source};
    }
    return;
  }
  if (id == 11) {
    data.pending.push_back({NodeKind::kMoveInfluence, actor, source});
    data.pending.push_back(
        {NodeKind::kDiscardAvailableCardOptional, actor, source});
    data.pending.push_back(
        {NodeKind::kDiscardAvailableCardOptional, actor, source});
    data.pending.push_back(
        {NodeKind::kRevealDraftAfterConspiracyDiscard, actor, source});
    ContinuePending(data);
    return;
  }
  if (id == 12) {
    const auto deployed = [&](Player player) {
      return std::accumulate(data.senate_influence[player].begin(),
                             data.senate_influence[player].end(), 0);
    };
    data.players[actor].coins = CoinBalance(
        static_cast<std::int64_t>(data.players[actor].coins) +
        deployed(actor));
    data.players[1 - actor].coins = CoinBalance(std::max<std::int64_t>(
        0, static_cast<std::int64_t>(data.players[1 - actor].coins) -
               deployed(1 - actor)));
    ContinuePending(data);
    return;
  }
  if (id == 13) {
    if (BaalBuildingCandidates(data, actor).empty()) {
      ContinuePending(data);
    } else {
      data.current = {NodeKind::kTakeBuilding, actor, source};
    }
    return;
  }
  if (id == 14) {
    data.pending.push_back({NodeKind::kMoveInfluence, actor, source});
    if (SwapBuildingCandidates(data, actor).empty()) {
      ContinuePending(data);
    } else {
      data.current = {NodeKind::kSwapBuilding, actor, source};
    }
    return;
  }
  if (id == 15) {
    data.pending.push_back({NodeKind::kMoveInfluence, actor, source});
    if (DecreeMoveCandidates(data).empty()) {
      ContinuePending(data);
    } else {
      data.current = {NodeKind::kMoveDecree, actor, source};
    }
    return;
  }
  if (id == 16) {
    if (OpponentConstructedWonderCandidates(data, actor).empty()) {
      ContinuePending(data);
    } else {
      data.current = {
          NodeKind::kDestroyConstructedWonder, actor, source};
    }
    return;
  }
  ContinuePending(data);
}

void ApplyConspiracyTriggerChoice(
    DuelStateData& data, Action action,
    const generated::CanonicalAction& canonical,
    std::optional<ChanceScope>* runtime_shuffle) {
  const Player actor = data.current.actor;
  AppendPublicAction(data, actor, action);
  if (canonical.kind ==
      generated::ActionKind::kSkipTriggerUnpreparedConspiracy) {
    ContinuePending(data);
    return;
  }
  const std::int16_t id = canonical.arguments[0];
  const MaterialIndex material = Material(MaterialKind::kConspiracy, id);
  MaterialPlacement& placement = data.materials[material];
  placement.known_to = kKnownToBoth;
  placement.flags |= static_cast<MaterialFlags>(MaterialFlag::kFaceUp) |
                     static_cast<MaterialFlags>(MaterialFlag::kTriggered);
  AppendDiscovery(data, actor, material);
  if (ApplyItemScalars(data, actor, generated::kConspiracies[id - 1],
                       MaterialNodeSource(material))) {
    return;
  }
  if (ApplyImmediateTerminal(data)) return;
  BeginConspiracyEffect(data, actor, id, runtime_shuffle);
}

void ApplyPlaceInfluence(DuelStateData& data, Action action,
                         const generated::CanonicalAction& canonical) {
  const Player actor = data.current.actor;
  AppendPublicAction(data, actor, action);
  if (canonical.kind == generated::ActionKind::kPlaceInfluence) {
    const std::optional<Player> old_controller =
        rules::DecreeController(data, 9);
    const int chamber = canonical.arguments[0];
    const std::size_t index = static_cast<std::size_t>(chamber - 1);
    SPIEL_CHECK_GT(data.senate_reserve[actor], 0);
    --data.senate_reserve[actor];
    ++data.senate_influence[actor][index];
    RevealDecreesForPlace(data, actor, chamber);
    if (ApplyDecreeNineTransition(data, old_controller)) return;
    if (ApplyImmediateTerminal(data)) return;
  }
  ContinuePending(data);
}

void ApplyMoveInfluence(DuelStateData& data, Action action,
                        const generated::CanonicalAction& canonical) {
  const Player actor = data.current.actor;
  AppendPublicAction(data, actor, action);
  if (canonical.kind == generated::ActionKind::kMoveInfluence) {
    const std::optional<Player> old_controller =
        rules::DecreeController(data, 9);
    const int source = canonical.arguments[0];
    const int destination = canonical.arguments[1];
    const std::size_t source_index = static_cast<std::size_t>(source - 1);
    const std::size_t destination_index =
        static_cast<std::size_t>(destination - 1);
    SPIEL_CHECK_GT(data.senate_influence[actor][source_index], 0);
    --data.senate_influence[actor][source_index];
    ++data.senate_influence[actor][destination_index];
    RevealDecreesForPlace(data, actor, destination);
    if (ApplyDecreeNineTransition(data, old_controller)) return;
    if (ApplyImmediateTerminal(data)) return;
  }
  ContinuePending(data);
}

void ApplyRemoveInfluence(DuelStateData& data, Action action,
                          const generated::CanonicalAction& canonical) {
  const Player actor = data.current.actor;
  const int chamber = canonical.arguments[0];
  const std::size_t index = static_cast<std::size_t>(chamber - 1);
  AppendPublicAction(data, actor, action);
  const std::optional<Player> old_controller =
      rules::DecreeController(data, 9);
  SPIEL_CHECK_GT(data.senate_influence[1 - actor][index], 0);
  --data.senate_influence[1 - actor][index];
  ++data.senate_reserve[1 - actor];
  if (ApplyDecreeNineTransition(data, old_controller)) return;
  if (ApplyImmediateTerminal(data)) return;
  ContinuePending(data);
}

void ApplyMoveDecree(DuelStateData& data, Action action,
                     const generated::CanonicalAction& canonical) {
  const Player actor = data.current.actor;
  const int source = canonical.arguments[0];
  const int destination = canonical.arguments[1];
  AppendPublicAction(data, actor, action);
  const std::optional<MaterialIndex> decree = DecreeAt(data, source, 1);
  SPIEL_CHECK_TRUE(decree.has_value());
  SPIEL_CHECK_TRUE(DecreeAt(data, destination, 1).has_value());
  SPIEL_CHECK_TRUE(!DecreeAt(data, destination, 2).has_value());
  const std::optional<Player> old_controller =
      rules::DecreeController(data, 9);
  MaterialPlacement& moved = data.materials[*decree];
  moved.position = static_cast<std::int16_t>(destination * 10 + 2);
  if (moved.known_to != kKnownToBoth ||
      !HasFlag(moved, MaterialFlag::kFaceUp)) {
    moved.known_to = kKnownToBoth;
    moved.flags |= static_cast<MaterialFlags>(MaterialFlag::kFaceUp);
    AppendDiscovery(data, actor, *decree);
  }
  if (ApplyDecreeNineTransition(data, old_controller)) return;
  if (ApplyImmediateTerminal(data)) return;
  ContinuePending(data);
}

void ApplySenateAction(DuelStateData& data, Action action,
                       const generated::CanonicalAction& canonical) {
  if (canonical.kind == generated::ActionKind::kSkipMoveInfluence) {
    const Player actor = data.current.actor;
    const NodeFrame skipped = data.current;
    AppendPublicAction(data, actor, action);
    data.pending.erase(
        std::remove(data.pending.begin(), data.pending.end(), skipped),
        data.pending.end());
    ContinuePending(data);
  } else if (canonical.kind == generated::ActionKind::kMoveInfluence) {
    ApplyMoveInfluence(data, action, canonical);
  } else {
    ApplyPlaceInfluence(data, action, canonical);
  }
}

bool ApplyDivinityDeckChoice(
    DuelStateData& data, Action action,
    const generated::CanonicalAction& canonical) {
  const Player actor = data.current.actor;
  const NodeSource source = data.current.source;
  const int type = canonical.arguments[0];
  const std::vector<MaterialIndex> candidates =
      DivinityDeckCandidates(data, type);
  SPIEL_CHECK_TRUE(!candidates.empty());
  AppendPublicAction(data, actor, action);
  PlaceOrder(data, candidates, Zone::kSelection,
             static_cast<int>(1600 + candidates.size()), kKnownToBoth,
             static_cast<MaterialFlags>(MaterialFlag::kFaceUp));
  bool reveals_enki = false;
  for (MaterialIndex material : candidates) {
    AppendDiscovery(data, actor, material);
    const auto ref = ToMaterialRef(material);
    SPIEL_CHECK_TRUE(ref.has_value());
    reveals_enki = reveals_enki || ref->id == 1;
  }
  data.current = {NodeKind::kChooseDivinityFromDeck, actor, source};
  data.terminal = {TerminalReason::kNone, kInvalidPlayer};
  return reveals_enki;
}

void ReturnEnkiRewardsToBox(DuelStateData& data) {
  for (MaterialIndex material : EnkiRewardCandidates(data)) {
    data.materials[material] = {Zone::kBox, 0, -1, kKnownToBoth, 0};
  }
}

void ApplyDivinityFromTopCardsChoice(
    DuelStateData& data, Action action,
    const generated::CanonicalAction& canonical,
    std::optional<ChanceScope>* runtime_shuffle) {
  const Player actor = data.current.actor;
  const std::vector<MaterialIndex> candidates = GateCandidates(data);
  const MaterialIndex selected =
      Material(MaterialKind::kDivinity, canonical.arguments[0]);
  AppendPublicAction(data, actor, action);
  const MaterialIndex enki = Material(MaterialKind::kDivinity, 1);
  const bool enki_unselected =
      selected != enki &&
      std::find(candidates.begin(), candidates.end(), enki) !=
          candidates.end();
  for (MaterialIndex material : candidates) {
    if (material == selected) continue;
    const auto ref = ToMaterialRef(material);
    SPIEL_CHECK_TRUE(ref.has_value());
    const int type = generated::kDivinities[ref->id - 1].type;
    const std::size_t deck_size = DivinityDeckCandidates(data, type).size();
    data.materials[material] = {
        Zone::kDeck,
        static_cast<std::int16_t>(type * 10 + deck_size + 1), -1,
        kKnownToBoth, 0};
  }
  if (enki_unselected) ReturnEnkiRewardsToBox(data);
  ResolveDivinity(data, actor, selected, {}, ActivationMode::kFree,
                  runtime_shuffle);
}

void ApplyDivinityFromDeckChoice(
    DuelStateData& data, Action action,
    const generated::CanonicalAction& canonical,
    std::optional<ChanceScope>* runtime_shuffle) {
  const Player actor = data.current.actor;
  const std::vector<MaterialIndex> candidates =
      DivineTheaterCandidates(data);
  const MaterialIndex selected =
      Material(MaterialKind::kDivinity, canonical.arguments[0]);
  const auto selected_ref = ToMaterialRef(selected);
  SPIEL_CHECK_TRUE(selected_ref.has_value());
  const int type = generated::kDivinities[selected_ref->id - 1].type;
  AppendPublicAction(data, actor, action);

  std::vector<MaterialIndex> returned;
  for (MaterialIndex material : candidates) {
    if (material != selected) returned.push_back(material);
  }
  if (returned.size() == 2) {
    const MaterialIndex top =
        Material(MaterialKind::kDivinity, canonical.arguments[1]);
    if (returned.front() != top) std::swap(returned[0], returned[1]);
  }
  PlaceOrder(data, returned, Zone::kDeck,
             static_cast<int>(type * 10 + returned.size()), kKnownToBoth);
  if (selected_ref->id != 1 &&
      std::find(candidates.begin(), candidates.end(),
                Material(MaterialKind::kDivinity, 1)) != candidates.end()) {
    ReturnEnkiRewardsToBox(data);
  }
  ResolveDivinity(data, actor, selected, {}, ActivationMode::kFree,
                  runtime_shuffle);
}

void ApplyEnkiProgressChoice(
    DuelStateData& data, Action action,
    const generated::CanonicalAction& canonical) {
  const Player actor = data.current.actor;
  const MaterialIndex selected =
      Material(MaterialKind::kProgress, canonical.arguments[0]);
  AppendPublicAction(data, actor, action);
  for (MaterialIndex material : EnkiRewardCandidates(data)) {
    if (material != selected) {
      data.materials[material] = {Zone::kBox, 0, -1, kKnownToBoth, 0};
    }
  }
  if (!AcquireProgressToken(data, actor, selected)) ContinuePending(data);
}

void ApplySnakeTokenChoice(
    DuelStateData& data, Action action,
    const generated::CanonicalAction& canonical) {
  const Player actor = data.current.actor;
  const NodeSource source = data.current.source;
  const MaterialIndex building =
      Material(MaterialKind::kBuilding, canonical.arguments[0]);
  const auto building_ref = ToMaterialRef(building);
  SPIEL_CHECK_TRUE(building_ref.has_value());
  const std::int16_t symbol =
      generated::kBuildings[building_ref->id - 1].item.scientific_symbol;
  const bool science_pair =
      symbol > 0 && ScientificSymbolCount(data, actor, symbol) > 0;
  AppendPublicAction(data, actor, action);
  data.materials[building].flags |=
      static_cast<MaterialFlags>(MaterialFlag::kSnakeMarked);
  if (ApplyImmediateTerminal(data)) return;
  if (science_pair && HasBoardProgressToken(data)) {
    data.current = {NodeKind::kChooseProgressToken, actor, source};
    data.terminal = {TerminalReason::kNone, kInvalidPlayer};
    return;
  }
  ContinuePending(data);
}

void ApplyTakeBuildingChoice(
    DuelStateData& data, Action action,
    const generated::CanonicalAction& canonical) {
  const Player actor = data.current.actor;
  const MaterialIndex building =
      Material(MaterialKind::kBuilding, canonical.arguments[0]);
  MaterialPlacement& placement = data.materials[building];
  AppendPublicAction(data, actor, action);
  placement.owner = static_cast<std::int8_t>(actor);
  ContinuePending(data);
}

void ApplyConspiracyDiscardChoice(
    DuelStateData& data, Action action,
    const generated::CanonicalAction& canonical) {
  const Player actor = data.current.actor;
  const NodeSource source = data.current.source;
  AppendPublicAction(data, actor, action);
  if (canonical.kind ==
      generated::ActionKind::kSkipDiscardAvailableCard) {
    ContinuePending(data);
    return;
  }
  const MaterialIndex building =
      Material(MaterialKind::kBuilding, canonical.arguments[0]);
  const auto building_ref = ToMaterialRef(building);
  SPIEL_CHECK_TRUE(building_ref.has_value());
  const std::int16_t draft_position = data.materials[building].position;
  data.materials[building] = {
      Zone::kDiscard, building_ref->id, -1, kKnownToBoth,
      static_cast<MaterialFlags>(MaterialFlag::kFaceUp)};
  data.pending.push_back(
      {NodeKind::kRevealDraftAfterConspiracyDiscard, actor, source});
  if (!BeginSelectedCardTokenResolution(data, actor, draft_position)) {
    ContinuePending(data);
  }
}

void ApplySwapBuildingChoice(
    DuelStateData& data, Action action,
    const generated::CanonicalAction& canonical) {
  const Player actor = data.current.actor;
  const NodeSource source = data.current.source;
  const MaterialIndex opponent_building =
      Material(MaterialKind::kBuilding, canonical.arguments[0]);
  const MaterialIndex owned_building =
      Material(MaterialKind::kBuilding, canonical.arguments[1]);
  const auto opponent_ref = ToMaterialRef(opponent_building);
  const auto owned_ref = ToMaterialRef(owned_building);
  SPIEL_CHECK_TRUE(opponent_ref.has_value());
  SPIEL_CHECK_TRUE(owned_ref.has_value());
  const generated::BuildingData& incoming =
      generated::kBuildings[opponent_ref->id - 1];
  const generated::BuildingData& outgoing =
      generated::kBuildings[owned_ref->id - 1];
  const bool actor_pair_before =
      incoming.item.scientific_symbol > 0 &&
      ScientificSymbolCount(data, actor, incoming.item.scientific_symbol) > 1;
  const bool opponent_pair_before =
      outgoing.item.scientific_symbol > 0 &&
      ScientificSymbolCount(data, 1 - actor,
                            outgoing.item.scientific_symbol) > 1;
  AppendPublicAction(data, actor, action);
  MaterialPlacement& opponent_placement = data.materials[opponent_building];
  MaterialPlacement& owned_placement = data.materials[owned_building];
  opponent_placement.owner = static_cast<std::int8_t>(actor);
  owned_placement.owner = static_cast<std::int8_t>(1 - actor);
  opponent_placement.flags &=
      ~static_cast<MaterialFlags>(MaterialFlag::kSnakeMarked);
  owned_placement.flags &=
      ~static_cast<MaterialFlags>(MaterialFlag::kSnakeMarked);
  const bool actor_pair =
      incoming.item.scientific_symbol > 0 &&
      incoming.item.scientific_symbol != outgoing.item.scientific_symbol &&
      !actor_pair_before &&
      ScientificSymbolCount(data, actor, incoming.item.scientific_symbol) > 1;
  const bool opponent_pair =
      outgoing.item.scientific_symbol > 0 &&
      outgoing.item.scientific_symbol != incoming.item.scientific_symbol &&
      !opponent_pair_before &&
      ScientificSymbolCount(data, 1 - actor,
                            outgoing.item.scientific_symbol) > 1;
  if (ApplyImmediateTerminal(data)) return;
  if (opponent_pair) {
    data.pending.push_back(
        {NodeKind::kChooseProgressToken, 1 - actor, source});
  }
  if (actor_pair) {
    data.pending.push_back(
        {NodeKind::kChooseProgressToken, actor, source});
  }
  ContinuePending(data);
}

void ApplyDestroyConstructedWonderChoice(
    DuelStateData& data, Action action,
    const generated::CanonicalAction& canonical) {
  const Player actor = data.current.actor;
  const MaterialIndex wonder =
      Material(MaterialKind::kWonder, canonical.arguments[0]);
  const auto foundation = WonderFoundation(data, wonder);
  SPIEL_CHECK_TRUE(foundation.has_value());
  const auto foundation_ref = ToMaterialRef(*foundation);
  SPIEL_CHECK_TRUE(foundation_ref.has_value());
  AppendPublicAction(data, actor, action);
  data.materials[*foundation] = {
      Zone::kDiscard, foundation_ref->id, -1, kKnownToBoth,
      static_cast<MaterialFlags>(MaterialFlag::kFaceUp)};
  data.materials[wonder] = {
      Zone::kBox, 0, -1, kKnownToBoth,
      static_cast<MaterialFlags>(MaterialFlag::kFaceUp)};
  ContinuePending(data);
}

void ApplyDiscardAgeCardChoice(
    DuelStateData& data, Action action,
    const generated::CanonicalAction& canonical) {
  const Player actor = data.current.actor;
  const auto building = DraftBuildingAtSlot(data, canonical.arguments[0]);
  SPIEL_CHECK_TRUE(building.has_value());
  const auto building_ref = ToMaterialRef(*building);
  SPIEL_CHECK_TRUE(building_ref.has_value());
  const std::int16_t draft_position = data.materials[*building].position;
  AppendPublicAction(data, actor, action);
  data.materials[*building] = {
      Zone::kDiscard, building_ref->id, -1, kKnownToBoth,
      static_cast<MaterialFlags>(MaterialFlag::kFaceUp)};
  AppendDiscovery(data, actor, *building);
  if (!BeginSelectedCardTokenResolution(data, actor, draft_position)) {
    ContinuePending(data);
  }
}

void ApplyDeconstructWonderChoice(
    DuelStateData& data, Action action,
    const generated::CanonicalAction& canonical) {
  const Player actor = data.current.actor;
  const MaterialIndex wonder =
      Material(MaterialKind::kWonder, canonical.arguments[0]);
  const auto foundation = WonderFoundation(data, wonder);
  SPIEL_CHECK_TRUE(foundation.has_value());
  const auto foundation_ref = ToMaterialRef(*foundation);
  SPIEL_CHECK_TRUE(foundation_ref.has_value());
  AppendPublicAction(data, actor, action);
  data.materials[*foundation] = {
      Zone::kDiscard, foundation_ref->id, -1, kKnownToBoth,
      static_cast<MaterialFlags>(MaterialFlag::kFaceUp)};
  MaterialPlacement& placement = data.materials[wonder];
  placement.flags &=
      ~static_cast<MaterialFlags>(MaterialFlag::kConstructed);
  ContinuePending(data);
}

void ApplyConstructWonderWithDiscardedBuildingChoice(
    DuelStateData& data, Action action,
    const generated::CanonicalAction& canonical,
    std::optional<ChanceScope>* runtime_shuffle) {
  const Player actor = data.current.actor;
  const MaterialIndex building =
      Material(MaterialKind::kBuilding, canonical.arguments[0]);
  const MaterialIndex wonder =
      Material(MaterialKind::kWonder, canonical.arguments[1]);
  AppendPublicAction(data, actor, action);
  ResolveConstructedWonder(data, actor, building, wonder, runtime_shuffle);
}

void ApplyTakeUnconstructedWonderChoice(
    DuelStateData& data, Action action,
    const generated::CanonicalAction& canonical) {
  const Player actor = data.current.actor;
  const MaterialIndex wonder =
      Material(MaterialKind::kWonder, canonical.arguments[0]);
  AppendPublicAction(data, actor, action);
  MaterialPlacement& placement = data.materials[wonder];
  const std::int16_t position = NextWonderPosition(data, actor);
  placement.owner = static_cast<std::int8_t>(actor);
  placement.position = position;
  ContinuePending(data);
}

void ApplyPlaceMinervaTokenChoice(
    DuelStateData& data, Action action,
    const generated::CanonicalAction& canonical) {
  const Player actor = data.current.actor;
  SPIEL_CHECK_NE(canonical.arguments[0], data.tracks.conflict_position);
  AppendPublicAction(data, actor, action);
  data.tracks.minerva_position =
      static_cast<std::int8_t>(canonical.arguments[0]);
  ContinuePending(data);
}

void ApplyDiscardMilitaryTokenChoice(
    DuelStateData& data, Action action,
    const generated::CanonicalAction& canonical) {
  const Player actor = data.current.actor;
  const NodeSource source = data.current.source;
  const std::size_t token =
      static_cast<std::size_t>(canonical.arguments[0] - 1);
  AppendPublicAction(data, actor, action);
  SPIEL_CHECK_TRUE(data.tracks.military_tokens[token] ==
                   MilitaryTokenState::kAvailable);
  data.tracks.military_tokens[token] = MilitaryTokenState::kDiscarded;
  if (AvailableMilitaryTokens(data).empty()) {
    ContinuePending(data);
  } else {
    data.current = {NodeKind::kApplyMilitaryToken, actor, source};
    data.terminal = {TerminalReason::kNone, kInvalidPlayer};
  }
}

void ApplyMilitaryTokenChoice(
    DuelStateData& data, Action action,
    const generated::CanonicalAction& canonical) {
  const Player actor = data.current.actor;
  const std::size_t token =
      static_cast<std::size_t>(canonical.arguments[0] - 1);
  AppendPublicAction(data, actor, action);
  SPIEL_CHECK_TRUE(data.tracks.military_tokens[token] ==
                   MilitaryTokenState::kAvailable);
  data.tracks.military_tokens[token] = MilitaryTokenState::kApplied;
  if (!BeginMilitaryTokenEffect(data, actor, token)) {
    ContinuePending(data);
  }
}

void ApplyStartPlayerChoice(DuelStateData& data, Action action,
                            const generated::CanonicalAction& canonical) {
  const Player actor = data.current.actor;
  const Player selected = canonical.arguments[0];
  AppendPublicAction(data, actor, action);
  data.tracks.age_start_player = selected;
  BeginPlayerTurn(data, selected);
}

std::optional<MaterialRef> NodeSourceMaterialRef(NodeSource source) {
  const std::optional<MaterialIndex> material =
      DecodeMaterialNodeSource(source);
  if (!material) return std::nullopt;
  const std::optional<MaterialRef> ref = ToMaterialRef(*material);
  SPIEL_CHECK_TRUE(ref.has_value());
  return ref;
}

bool NodeSourceIs(NodeSource source, MaterialKind kind, std::int16_t id) {
  const std::optional<MaterialRef> ref = NodeSourceMaterialRef(source);
  return ref && ref->kind == kind && ref->id == id;
}

bool NodeSourceIsBuildingSubtype(NodeSource source,
                                 generated::BuildingSubtype subtype) {
  const std::optional<MaterialRef> ref = NodeSourceMaterialRef(source);
  return ref && ref->kind == MaterialKind::kBuilding &&
         generated::kBuildings[ref->id - 1].subtype == subtype;
}

const generated::CanonicalAction& PendingPaymentConstructionAction(
    const DuelStateData& data) {
  SPIEL_CHECK_TRUE(data.current.kind == NodeKind::kChoosePaymentPlan);
  SPIEL_CHECK_TRUE(IsPlayer(data.current.actor));
  SPIEL_CHECK_TRUE(!data.visible_history[0].empty());
  SPIEL_CHECK_TRUE(!data.visible_history[1].empty());
  const VisibleEvent& first = data.visible_history[0].back();
  const VisibleEvent& second = data.visible_history[1].back();
  SPIEL_CHECK_TRUE(first == second);
  SPIEL_CHECK_TRUE(first.kind == VisibleEventKind::kObservedAction);
  SPIEL_CHECK_EQ(first.actor, data.current.actor);
  const generated::CanonicalAction* canonical =
      generated::DecodeAction(first.action);
  SPIEL_CHECK_TRUE(canonical != nullptr);
  SPIEL_CHECK_TRUE(canonical->kind ==
                   generated::ActionKind::kConstructBuilding);
  const std::optional<MaterialRef> source =
      NodeSourceMaterialRef(data.current.source);
  SPIEL_CHECK_TRUE(source.has_value());
  SPIEL_CHECK_TRUE(source->kind == MaterialKind::kBuilding);
  SPIEL_CHECK_EQ(source->id, canonical->arguments[0]);
  return *canonical;
}

std::vector<rules::PaymentPlan> PendingPaymentPlans(
    const DuelStateData& data) {
  const generated::CanonicalAction& canonical =
      PendingPaymentConstructionAction(data);
  return rules::MinimumPaymentPlans(
      data, data.current.actor,
      Material(MaterialKind::kBuilding, canonical.arguments[0]));
}

bool RequiresPaymentChoice(const DuelStateData& data, Player actor,
                           const std::vector<rules::PaymentPlan>& plans) {
  // BGA PaymentPlan.php deterministically takes the first minimum-cost plan
  // (no ChoosePaymentPlan decision node exists in BGA Seven Wonders Duel).
  (void)data;
  (void)actor;
  (void)plans;
  return false;
}

int NodeSourceMilitary(NodeSource source) {
  const std::optional<MaterialRef> ref = NodeSourceMaterialRef(source);
  if (!ref) return 0;
  switch (ref->kind) {
    case MaterialKind::kWonder:
      return generated::kWonders[ref->id - 1].item.military;
    case MaterialKind::kBuilding:
      return generated::kBuildings[ref->id - 1].item.military;
    case MaterialKind::kProgress:
      return generated::kProgressTokens[ref->id - 1].military;
    case MaterialKind::kDivinity:
      return generated::kDivinities[ref->id - 1].item.military;
    case MaterialKind::kConspiracy:
      return generated::kConspiracies[ref->id - 1].military;
    case MaterialKind::kDecree:
      return ref->id == 9 ? 2 : 0;
    case MaterialKind::kMythology:
    case MaterialKind::kOffering:
    case MaterialKind::kCount:
      return 0;
  }
  return 0;
}

int EffectiveNodeSourceMilitary(const DuelStateData& data, Player actor,
                                NodeSource source) {
  int military = NodeSourceMilitary(source);
  const std::optional<MaterialRef> ref = NodeSourceMaterialRef(source);
  if (ref && ref->kind == MaterialKind::kBuilding &&
      generated::kBuildings[ref->id - 1].type ==
          generated::BuildingType::kRed &&
      IsOwnedBy(data, Material(MaterialKind::kProgress, 8), actor)) {
    ++military;
  }
  return military;
}

bool NodeSourceHasMilitary(NodeSource source) {
  return NodeSourceMilitary(source) > 0;
}

void ValidateNode(const NodeFrame& node) {
  SPIEL_CHECK_GE(static_cast<int>(node.kind), 0);
  SPIEL_CHECK_LT(static_cast<int>(node.kind),
                 static_cast<int>(NodeKind::kCount));
  SPIEL_CHECK_LE(node.source, kMaxNodeSource);
  switch (node.kind) {
    case NodeKind::kTerminal:
      SPIEL_CHECK_EQ(node.actor, kTerminalPlayerId);
      SPIEL_CHECK_EQ(node.source, kNoNodeSource);
      break;
    case NodeKind::kChance:
      SPIEL_CHECK_EQ(node.actor, kChancePlayerId);
      SPIEL_CHECK_EQ(node.source, kNoNodeSource);
      break;
    case NodeKind::kAwaitingSetup:
    case NodeKind::kSelectWonder:
    case NodeKind::kSelectStartPlayer:
    case NodeKind::kPlayerTurn:
    case NodeKind::kTriggerPreparedConspiracy:
      SPIEL_CHECK_TRUE(IsPlayer(node.actor));
      SPIEL_CHECK_EQ(node.source, kNoNodeSource);
      break;
    case NodeKind::kChooseProgressToken: {
      SPIEL_CHECK_TRUE(IsPlayer(node.actor));
      const std::optional<MaterialRef> ref =
          NodeSourceMaterialRef(node.source);
      bool valid = false;
      if (ref) {
        if (ref->kind == MaterialKind::kBuilding) {
          valid = generated::kBuildings[ref->id - 1]
                      .item.scientific_symbol > 0;
        } else if (ref->kind == MaterialKind::kProgress) {
          valid = generated::kProgressTokens[ref->id - 1]
                      .scientific_symbol > 0;
        } else if (ref->kind == MaterialKind::kDivinity) {
          valid = ref->id == 3 ||
                  generated::kDivinities[ref->id - 1]
                          .item.scientific_symbol > 0;
        } else if (ref->kind == MaterialKind::kConspiracy) {
          valid = ref->id == 14;
        }
      }
      SPIEL_CHECK_TRUE(valid);
      break;
    }
    case NodeKind::kChooseDiscardedBuilding:
      SPIEL_CHECK_TRUE(IsPlayer(node.actor));
      SPIEL_CHECK_TRUE(NodeSourceIs(node.source, MaterialKind::kWonder, 5) ||
                       NodeSourceIs(node.source, MaterialKind::kDivinity, 8));
      break;
    case NodeKind::kChooseProgressTokenFromBox:
      SPIEL_CHECK_TRUE(IsPlayer(node.actor));
      SPIEL_CHECK_TRUE(NodeSourceIs(node.source, MaterialKind::kWonder, 6) ||
                       NodeSourceIs(node.source, MaterialKind::kConspiracy,
                                    10));
      break;
    case NodeKind::kChooseAndPlaceDivinity: {
      SPIEL_CHECK_TRUE(IsPlayer(node.actor));
      const std::optional<MaterialRef> ref =
          NodeSourceMaterialRef(node.source);
      SPIEL_CHECK_TRUE(ref && ref->kind == MaterialKind::kMythology);
      break;
    }
    case NodeKind::kChooseOpponentBuilding:
      SPIEL_CHECK_TRUE(IsPlayer(node.actor));
      SPIEL_CHECK_TRUE(NodeSourceIs(node.source, MaterialKind::kWonder, 9) ||
                       NodeSourceIs(node.source, MaterialKind::kWonder, 12) ||
                       NodeSourceIs(node.source, MaterialKind::kConspiracy,
                                    3) ||
                       NodeSourceIs(node.source, MaterialKind::kConspiracy,
                                    4));
      break;
    case NodeKind::kChooseConspiracy:
    case NodeKind::kChooseConspireRemnantPosition:
      SPIEL_CHECK_TRUE(IsPlayer(node.actor));
      SPIEL_CHECK_TRUE(NodeSourceIs(node.source, MaterialKind::kWonder, 13) ||
                       NodeSourceIsBuildingSubtype(
                           node.source,
                           generated::BuildingSubtype::kConspirator));
      break;
    case NodeKind::kTriggerUnpreparedConspiracy:
      SPIEL_CHECK_TRUE(IsPlayer(node.actor));
      SPIEL_CHECK_TRUE(
          NodeSourceIs(node.source, MaterialKind::kWonder, 13));
      break;
    case NodeKind::kChooseConspiratorAction:
      SPIEL_CHECK_TRUE(IsPlayer(node.actor));
      SPIEL_CHECK_TRUE(NodeSourceIsBuildingSubtype(
          node.source, generated::BuildingSubtype::kConspirator));
      break;
    case NodeKind::kSenateActionsLeft:
    case NodeKind::kSenateActionsCenter:
    case NodeKind::kSenateActionsRight: {
      SPIEL_CHECK_TRUE(IsPlayer(node.actor));
      const std::optional<MaterialRef> ref =
          NodeSourceMaterialRef(node.source);
      SPIEL_CHECK_TRUE(ref && ref->kind == MaterialKind::kBuilding);
      const generated::BuildingData& building =
          generated::kBuildings[ref->id - 1];
      SPIEL_CHECK_TRUE(building.subtype ==
                       generated::BuildingSubtype::kPolitician);
      const int section =
          node.kind == NodeKind::kSenateActionsLeft
              ? 1
              : node.kind == NodeKind::kSenateActionsCenter ? 2 : 3;
      SPIEL_CHECK_EQ(building.senate_section, section);
      break;
    }
    case NodeKind::kPlaceInfluence:
      SPIEL_CHECK_TRUE(IsPlayer(node.actor));
      SPIEL_CHECK_TRUE(NodeSourceIs(node.source, MaterialKind::kWonder, 14) ||
                       NodeSourceIs(node.source, MaterialKind::kConspiracy,
                                    9) ||
                       NodeSourceIsBuildingSubtype(
                           node.source,
                           generated::BuildingSubtype::kConspirator));
      break;
    case NodeKind::kPlaceInfluenceForced: {
      SPIEL_CHECK_TRUE(IsPlayer(node.actor));
      const std::optional<std::size_t> token =
          DecodeMilitaryTokenNodeSource(node.source);
      SPIEL_CHECK_TRUE(token && (*token == 1 || *token == 2));
      break;
    }
    case NodeKind::kMoveInfluence: {
      SPIEL_CHECK_TRUE(IsPlayer(node.actor));
      const std::optional<std::size_t> token =
          DecodeMilitaryTokenNodeSource(node.source);
      const bool conspiracy =
          NodeSourceIs(node.source, MaterialKind::kConspiracy, 1) ||
          NodeSourceIs(node.source, MaterialKind::kConspiracy, 2) ||
          NodeSourceIs(node.source, MaterialKind::kConspiracy, 3) ||
          NodeSourceIs(node.source, MaterialKind::kConspiracy, 4) ||
          NodeSourceIs(node.source, MaterialKind::kConspiracy, 9) ||
          NodeSourceIs(node.source, MaterialKind::kConspiracy, 11) ||
          NodeSourceIs(node.source, MaterialKind::kConspiracy, 14) ||
          NodeSourceIs(node.source, MaterialKind::kConspiracy, 15);
      SPIEL_CHECK_TRUE(NodeSourceIs(node.source, MaterialKind::kWonder, 14) ||
                       conspiracy ||
                       (token && (*token == 0 || *token == 3)));
      break;
    }
    case NodeKind::kChooseDivinityDeck:
    case NodeKind::kChooseDivinityFromDeck:
      SPIEL_CHECK_TRUE(IsPlayer(node.actor));
      SPIEL_CHECK_TRUE(
          NodeSourceIs(node.source, MaterialKind::kWonder, 16));
      break;
    case NodeKind::kChooseEnkiProgressToken:
      SPIEL_CHECK_TRUE(IsPlayer(node.actor));
      SPIEL_CHECK_TRUE(
          NodeSourceIs(node.source, MaterialKind::kDivinity, 1));
      break;
    case NodeKind::kPlaceSnakeToken:
      SPIEL_CHECK_TRUE(IsPlayer(node.actor));
      SPIEL_CHECK_TRUE(
          NodeSourceIs(node.source, MaterialKind::kDivinity, 3));
      break;
    case NodeKind::kTakeBuilding:
      SPIEL_CHECK_TRUE(IsPlayer(node.actor));
      SPIEL_CHECK_TRUE(NodeSourceIs(node.source, MaterialKind::kDivinity, 5) ||
                       NodeSourceIs(node.source, MaterialKind::kConspiracy,
                                    13));
      break;
    case NodeKind::kDiscardAgeCard:
      SPIEL_CHECK_TRUE(IsPlayer(node.actor));
      SPIEL_CHECK_TRUE(
          NodeSourceIs(node.source, MaterialKind::kDivinity, 9));
      break;
    case NodeKind::kDeconstructWonder:
      SPIEL_CHECK_TRUE(IsPlayer(node.actor));
      SPIEL_CHECK_TRUE(
          NodeSourceIs(node.source, MaterialKind::kDivinity, 10));
      break;
    case NodeKind::kConstructWonderWithDiscardedBuilding:
      SPIEL_CHECK_TRUE(IsPlayer(node.actor));
      SPIEL_CHECK_TRUE(
          NodeSourceIs(node.source, MaterialKind::kDivinity, 11));
      break;
    case NodeKind::kTakeUnconstructedWonder:
      SPIEL_CHECK_TRUE(IsPlayer(node.actor));
      SPIEL_CHECK_TRUE(
          NodeSourceIs(node.source, MaterialKind::kDivinity, 12) ||
          NodeSourceIs(node.source, MaterialKind::kConspiracy, 1));
      break;
    case NodeKind::kPlaceMinervaToken:
      SPIEL_CHECK_TRUE(IsPlayer(node.actor));
      SPIEL_CHECK_TRUE(
          NodeSourceIs(node.source, MaterialKind::kDivinity, 14));
      break;
    case NodeKind::kDiscardMilitaryToken:
    case NodeKind::kApplyMilitaryToken:
      SPIEL_CHECK_TRUE(IsPlayer(node.actor));
      SPIEL_CHECK_TRUE(
          NodeSourceIs(node.source, MaterialKind::kDivinity, 15));
      break;
    case NodeKind::kChooseDivinityFromTopCards:
      SPIEL_CHECK_TRUE(IsPlayer(node.actor));
      SPIEL_CHECK_TRUE(
          NodeSourceIs(node.source, MaterialKind::kDivinity, 16));
      break;
    case NodeKind::kRemoveInfluence:
      SPIEL_CHECK_TRUE(IsPlayer(node.actor));
      if (const std::optional<std::size_t> token =
              DecodeMilitaryTokenNodeSource(node.source)) {
        SPIEL_CHECK_TRUE(*token == 0 || *token == 3);
      } else {
        SPIEL_CHECK_TRUE(
            NodeSourceIs(node.source, MaterialKind::kConspiracy, 9));
      }
      break;
    case NodeKind::kConstructBuildingFromBox:
      SPIEL_CHECK_TRUE(IsPlayer(node.actor));
      SPIEL_CHECK_TRUE(
          NodeSourceIs(node.source, MaterialKind::kConspiracy, 8));
      break;
    case NodeKind::kConstructLastRowBuilding:
      SPIEL_CHECK_TRUE(IsPlayer(node.actor));
      SPIEL_CHECK_TRUE(
          NodeSourceIs(node.source, MaterialKind::kConspiracy, 7));
      break;
    case NodeKind::kDiscardAvailableCardRequired:
    case NodeKind::kDiscardAvailableCardOptional:
      SPIEL_CHECK_TRUE(IsPlayer(node.actor));
      SPIEL_CHECK_TRUE(
          NodeSourceIs(node.source, MaterialKind::kConspiracy, 11));
      break;
    case NodeKind::kLockProgressToken:
      SPIEL_CHECK_TRUE(IsPlayer(node.actor));
      SPIEL_CHECK_TRUE(
          NodeSourceIs(node.source, MaterialKind::kConspiracy, 5));
      break;
    case NodeKind::kMoveDecree:
      SPIEL_CHECK_TRUE(IsPlayer(node.actor));
      SPIEL_CHECK_TRUE(
          NodeSourceIs(node.source, MaterialKind::kConspiracy, 15));
      break;
    case NodeKind::kSwapBuilding:
      SPIEL_CHECK_TRUE(IsPlayer(node.actor));
      SPIEL_CHECK_TRUE(
          NodeSourceIs(node.source, MaterialKind::kConspiracy, 14));
      break;
    case NodeKind::kDestroyConstructedWonder:
      SPIEL_CHECK_TRUE(IsPlayer(node.actor));
      SPIEL_CHECK_TRUE(
          NodeSourceIs(node.source, MaterialKind::kConspiracy, 16));
      break;
    case NodeKind::kResolveMilitaryStep:
    case NodeKind::kEndMilitaryBatch:
    case NodeKind::kCheckImmediateTerminal:
      SPIEL_CHECK_TRUE(IsPlayer(node.actor));
      SPIEL_CHECK_TRUE(NodeSourceHasMilitary(node.source));
      break;
    case NodeKind::kRevealDraftAfterConspiracyDiscard:
      SPIEL_CHECK_TRUE(IsPlayer(node.actor));
      SPIEL_CHECK_TRUE(
          NodeSourceIs(node.source, MaterialKind::kConspiracy, 7) ||
          NodeSourceIs(node.source, MaterialKind::kConspiracy, 11));
      break;
    case NodeKind::kChoosePaymentPlan:
      SPIEL_CHECK_TRUE(IsPlayer(node.actor));
      SPIEL_CHECK_TRUE(
          NodeSourceIsBuildingSubtype(node.source,
                                      generated::BuildingSubtype::kNone) ||
          NodeSourceIsBuildingSubtype(
              node.source, generated::BuildingSubtype::kPolitician) ||
          NodeSourceIsBuildingSubtype(
              node.source, generated::BuildingSubtype::kConspirator));
      break;
    case NodeKind::kCount:
      SpielFatalError("Invalid node kind");
  }
}

void ValidateEvent(const VisibleEvent& event) {
  SPIEL_CHECK_GE(static_cast<int>(event.kind), 0);
  SPIEL_CHECK_LT(static_cast<int>(event.kind),
                 static_cast<int>(VisibleEventKind::kCount));
  switch (event.kind) {
    case VisibleEventKind::kObservedAction:
      SPIEL_CHECK_TRUE(IsPlayer(event.actor));
      SPIEL_CHECK_TRUE(DecodePlayerAction(event.action).has_value());
      SPIEL_CHECK_EQ(event.material, kNoMaterialIndex);
      SPIEL_CHECK_TRUE(event.zone == Zone::kBox);
      SPIEL_CHECK_EQ(event.position, 0);
      SPIEL_CHECK_EQ(event.owner, -1);
      SPIEL_CHECK_EQ(event.flags, 0);
      break;
    case VisibleEventKind::kPrivateActionOccurred:
      SPIEL_CHECK_TRUE(IsPlayer(event.actor));
      SPIEL_CHECK_EQ(event.action, kInvalidAction);
      SPIEL_CHECK_EQ(event.material, kNoMaterialIndex);
      SPIEL_CHECK_TRUE(
          (event.zone == Zone::kBox && event.position == 0) ||
          (event.zone == Zone::kPantheon && event.position >= 1 &&
           event.position <= 6) ||
          (event.zone == Zone::kConspiracyFoundation &&
           event.position >= 1 && event.position <= 16));
      SPIEL_CHECK_EQ(event.owner, -1);
      SPIEL_CHECK_EQ(event.flags, 0);
      break;
    case VisibleEventKind::kMaterialDiscovered:
      SPIEL_CHECK_TRUE(IsPlayer(event.actor) ||
                       event.actor == kChancePlayerId);
      SPIEL_CHECK_EQ(event.action, kInvalidAction);
      SPIEL_CHECK_LT(event.material, generated::kMaterialCount);
      SPIEL_CHECK_GE(static_cast<int>(event.zone), 0);
      SPIEL_CHECK_LT(static_cast<int>(event.zone),
                     static_cast<int>(Zone::kCount));
      SPIEL_CHECK_GE(event.owner, -1);
      SPIEL_CHECK_LE(event.owner, 1);
      SPIEL_CHECK_EQ(event.flags & ~kPublicMaterialFlags, 0);
      break;
    case VisibleEventKind::kCount:
      SpielFatalError("Invalid visible event kind");
  }
}

MaterialKind ScopeMaterialKind(ChanceScope scope) {
  const std::size_t index = static_cast<std::size_t>(scope);
  if (index <= 3) return MaterialKind::kWonder;
  if (index <= 12) return MaterialKind::kBuilding;
  if (index <= 14) return MaterialKind::kProgress;
  if (index <= 19) return MaterialKind::kDivinity;
  if (index <= 21) return MaterialKind::kMythology;
  if (index == 22) return MaterialKind::kOffering;
  if (index <= 24) return MaterialKind::kDecree;
  if (index == 25) return MaterialKind::kConspiracy;
  return MaterialKind::kProgress;
}

std::vector<MaterialIndex> MaterialsInZone(const DuelStateData& data,
                                           MaterialKind kind, Zone zone) {
  std::vector<MaterialIndex> materials;
  for (MaterialIndex material : Materials(kind)) {
    if (data.materials[material].zone == zone) materials.push_back(material);
  }
  std::sort(materials.begin(), materials.end());
  return materials;
}

std::vector<MaterialIndex> ExpectedSetupCandidates(
    const DuelStateData& data, ChanceScope scope) {
  std::vector<MaterialIndex> candidates;
  switch (scope) {
    case ChanceScope::kSetupWonderInitialPool:
      candidates = EnabledMaterials(data, MaterialKind::kWonder);
      break;
    case ChanceScope::kSetupWonderSelectedPool:
      candidates = Prefix(
          OrderedPlacements(data, MaterialKind::kWonder, Zone::kDeck), 8);
      break;
    case ChanceScope::kSetupWonderRound1:
      candidates = MaterialsInZone(data, MaterialKind::kWonder, Zone::kDeck);
      break;
    case ChanceScope::kSetupWonderRound2:
      for (MaterialIndex material : Materials(MaterialKind::kWonder)) {
        const MaterialPlacement& placement = data.materials[material];
        if (placement.zone == Zone::kSelection &&
            placement.known_to == kKnownToNone) {
          candidates.push_back(material);
        }
      }
      break;
    case ChanceScope::kSetupSenatorDeck:
      if (data.has_agora()) candidates = BuildingsByAge(5);
      break;
    case ChanceScope::kSetupAge1Base:
      candidates = BuildingsByAge(1);
      break;
    case ChanceScope::kSetupAge1Senators:
      if (data.has_agora()) {
        candidates = PlacedBuildings(
            data, Zone::kDeck,
            [](const generated::BuildingData& building) {
              return building.age == 1;
            });
        Append(candidates,
               Prefix(PlacedBuildings(
                          data, Zone::kDeck,
                          [](const generated::BuildingData& building) {
                            return building.age == 5;
                          }),
                      5));
      }
      break;
    case ChanceScope::kSetupAge2Base:
      candidates = BuildingsByAge(2);
      break;
    case ChanceScope::kSetupAge2Senators:
      if (data.has_agora()) {
        candidates = PlacedBuildings(
            data, Zone::kDeck,
            [](const generated::BuildingData& building) {
              return building.age == 2;
            });
        Append(candidates,
               Prefix(PlacedBuildings(
                          data, Zone::kDeck,
                          [](const generated::BuildingData& building) {
                            return building.age == 5;
                          }),
                      5));
      }
      break;
    case ChanceScope::kSetupAge3Base:
      candidates = BuildingsByAge(3);
      break;
    case ChanceScope::kSetupGrandTemples:
      candidates = BuildingsByAge(data.has_pantheon() ? 6 : 4);
      break;
    case ChanceScope::kSetupAge3GrandTemples: {
      const int purple_age = data.has_pantheon() ? 6 : 4;
      candidates = PlacedBuildings(
          data, Zone::kDeck,
          [purple_age](const generated::BuildingData& building) {
            return building.age == 3 || building.age == purple_age;
          });
      break;
    }
    case ChanceScope::kSetupAge3Senators:
      if (data.has_agora()) {
        const int purple_age = data.has_pantheon() ? 6 : 4;
        candidates = PlacedBuildings(
            data, Zone::kDeck,
            [purple_age](const generated::BuildingData& building) {
              return building.age == 3 || building.age == 5 ||
                     building.age == purple_age;
            });
      }
      break;
    case ChanceScope::kSetupProgressInitialPool:
      candidates = EnabledMaterials(data, MaterialKind::kProgress);
      break;
    case ChanceScope::kSetupProgressBoard:
      candidates = MaterialsInZone(data, MaterialKind::kProgress, Zone::kDeck);
      break;
    case ChanceScope::kSetupMythologyDeck1:
    case ChanceScope::kSetupMythologyDeck2:
    case ChanceScope::kSetupMythologyDeck3:
    case ChanceScope::kSetupMythologyDeck4:
    case ChanceScope::kSetupMythologyDeck5:
      if (data.has_pantheon()) {
        candidates = DivinitiesByType(
            static_cast<int>(scope) -
            static_cast<int>(ChanceScope::kSetupMythologyDeck1) + 1);
      }
      break;
    case ChanceScope::kSetupMythologyTokenInitialPool:
      if (data.has_pantheon()) candidates = Materials(MaterialKind::kMythology);
      break;
    case ChanceScope::kSetupMythologyTokenBoard:
      if (data.has_pantheon()) {
        candidates =
            MaterialsInZone(data, MaterialKind::kMythology, Zone::kDeck);
      }
      break;
    case ChanceScope::kSetupOfferingTokenBoard:
      if (data.has_pantheon()) candidates = Materials(MaterialKind::kOffering);
      break;
    case ChanceScope::kSetupDecreeInitialPool:
      if (data.has_agora()) candidates = Materials(MaterialKind::kDecree);
      break;
    case ChanceScope::kSetupDecreeBoard:
      if (data.has_agora()) {
        candidates = MaterialsInZone(data, MaterialKind::kDecree, Zone::kDeck);
      }
      break;
    case ChanceScope::kSetupConspiracyDeck:
      if (data.has_agora()) candidates = Materials(MaterialKind::kConspiracy);
      break;
    default:
      SpielFatalError("Invalid setup chance scope");
  }
  std::sort(candidates.begin(), candidates.end());
  return candidates;
}

std::vector<MaterialIndex> ProgressBoxCandidates(const DuelStateData& data) {
  std::vector<MaterialIndex> candidates;
  for (MaterialIndex material : Materials(MaterialKind::kProgress)) {
    const MaterialPlacement& placement = data.materials[material];
    if (placement.zone == Zone::kBox) {
      SPIEL_CHECK_EQ(placement.position, 0);
      SPIEL_CHECK_EQ(placement.owner, -1);
      SPIEL_CHECK_LE(placement.known_to, kKnownToBoth);
      SPIEL_CHECK_EQ(placement.flags, 0);
      candidates.push_back(material);
    }
  }
  return candidates;
}

std::vector<MaterialIndex> ExpectedRuntimePendingCandidates(
    const DuelStateData& data, const PendingShuffle& pending) {
  if (pending.scope == ChanceScope::kGreatLibraryBox ||
      pending.scope == ChanceScope::kEnkiBox) {
    return ProgressBoxCandidates(data);
  }
  int position_floor = 0;
  switch (pending.scope) {
    case ChanceScope::kGreatLibrarySelection:
      position_floor = 2700;
      break;
    case ChanceScope::kObscurantismSelection:
      position_floor = 2900;
      break;
    case ChanceScope::kEspionageSelection:
      position_floor = 3000;
      break;
    default:
      SpielFatalError("Invalid runtime chance scope");
  }
  std::vector<MaterialIndex> candidates;
  for (MaterialIndex material : Materials(MaterialKind::kProgress)) {
    const MaterialPlacement& placement = data.materials[material];
    if (placement.zone == Zone::kSelection &&
        placement.position > position_floor &&
        placement.position <= position_floor + 10) {
      SPIEL_CHECK_EQ(placement.owner, -1);
      SPIEL_CHECK_EQ(placement.known_to, KnownToPlayer(pending.owner));
      SPIEL_CHECK_EQ(placement.flags, 0);
      candidates.push_back(material);
    }
  }
  return candidates;
}

void ValidateTerminalForNode(const NodeFrame& node,
                             const TerminalResult& terminal) {
  SPIEL_CHECK_GE(static_cast<int>(terminal.reason), 0);
  SPIEL_CHECK_LT(static_cast<int>(terminal.reason),
                 static_cast<int>(TerminalReason::kCount));
  SPIEL_CHECK_TRUE(terminal.winner == kInvalidPlayer ||
                   IsPlayer(terminal.winner));
  if (node.kind == NodeKind::kTerminal) {
    SPIEL_CHECK_TRUE(terminal.reason != TerminalReason::kNone);
    if (terminal.reason == TerminalReason::kDraw) {
      SPIEL_CHECK_EQ(terminal.winner, kInvalidPlayer);
    } else {
      SPIEL_CHECK_TRUE(IsPlayer(terminal.winner));
    }
  } else {
    SPIEL_CHECK_TRUE(terminal.reason == TerminalReason::kNone);
    SPIEL_CHECK_EQ(terminal.winner, kInvalidPlayer);
  }
}

bool IsPausedMilitaryTokenContinuation(const DuelStateData& data,
                                       std::size_t batch_end) {
  NodeFrame continuation = data.current;
  bool deferred = false;
  std::optional<std::size_t> token =
      DecodeMilitaryTokenNodeSource(continuation.source);
  if (!token && data.current.kind == NodeKind::kChooseOpponentBuilding &&
      batch_end + 1 < data.pending.size()) {
    continuation = data.pending.back();
    token = DecodeMilitaryTokenNodeSource(continuation.source);
    deferred = token.has_value();
  }
  if (!token ||
      data.tracks.military_tokens[*token] != MilitaryTokenState::kApplied) {
    return false;
  }
  if (continuation.actor != data.pending[batch_end].actor) return false;
  if (continuation.actor != MilitaryTokenTriggerActor(data, *token)) {
    return false;
  }
  const std::optional<std::size_t> position_token =
      MilitaryTokenAtPosition(data.tracks.conflict_position);
  if (!position_token || *position_token != *token) return false;
  const bool compatible =
      ((*token == 1 || *token == 2) &&
       continuation.kind == NodeKind::kPlaceInfluenceForced) ||
      ((*token == 0 || *token == 3) &&
       (continuation.kind == NodeKind::kMoveInfluence ||
        continuation.kind == NodeKind::kRemoveInfluence));
  if (!compatible) return false;
  if (deferred) {
    if (continuation.kind != NodeKind::kRemoveInfluence) {
      return batch_end + 2 == data.pending.size();
    }
    return batch_end + 3 == data.pending.size() &&
           data.pending[batch_end + 1] ==
               NodeFrame{NodeKind::kMoveInfluence, continuation.actor,
                         continuation.source};
  }
  if (batch_end + 1 == data.pending.size()) return true;
  return continuation.kind == NodeKind::kRemoveInfluence &&
         batch_end + 2 == data.pending.size() &&
         data.pending[batch_end + 1] ==
             NodeFrame{NodeKind::kMoveInfluence, continuation.actor,
                       continuation.source};
}

std::optional<NodeFrame> MilitaryBatchFrameBefore(
    const DuelStateData& data, std::size_t index) {
  while (index > 0) {
    const NodeFrame& frame = data.pending[--index];
    if (frame.kind == NodeKind::kResolveMilitaryStep ||
        frame.kind == NodeKind::kEndMilitaryBatch) {
      return frame;
    }
  }
  return std::nullopt;
}

bool HasNeptuneApplicationInHistory(const DuelStateData& data, Player viewer,
                                    Player actor, std::size_t applied_token,
                                    std::size_t discarded_token) {
  const auto& history = data.visible_history[viewer];
  for (std::size_t index = history.size(); index > 0; --index) {
    const VisibleEvent& event = history[index - 1];
    if (event.kind != VisibleEventKind::kObservedAction ||
        event.actor != actor) {
      continue;
    }
    const generated::CanonicalAction* applied =
        generated::DecodeAction(event.action);
    SPIEL_CHECK_TRUE(applied != nullptr);
    if (applied->kind != generated::ActionKind::kApplyMilitaryToken ||
        applied->arguments[0] !=
            static_cast<std::int16_t>(applied_token + 1)) {
      continue;
    }
    for (std::size_t previous = index - 1; previous > 0; --previous) {
      const VisibleEvent& candidate = history[previous - 1];
      if (candidate.kind != VisibleEventKind::kObservedAction) continue;
      const generated::CanonicalAction* discarded =
          generated::DecodeAction(candidate.action);
      SPIEL_CHECK_TRUE(discarded != nullptr);
      return candidate.actor == actor &&
             discarded->kind ==
                 generated::ActionKind::kDiscardMilitaryToken &&
             discarded->arguments[0] ==
                 static_cast<std::int16_t>(discarded_token + 1);
    }
    return false;
  }
  return false;
}

void ValidateNeptuneMilitaryTokenContext(const DuelStateData& data,
                                         const NodeFrame& node,
                                         std::size_t applied_token) {
  SPIEL_CHECK_TRUE(data.pending_turn.has_value());
  SPIEL_CHECK_EQ(data.pending_turn->actor, node.actor);
  SPIEL_CHECK_TRUE(IsOwnedBy(
      data, Material(MaterialKind::kDivinity, 15), node.actor));
  std::optional<std::size_t> discarded_token;
  for (std::size_t token = 0; token < data.tracks.military_tokens.size();
       ++token) {
    if (data.tracks.military_tokens[token] !=
        MilitaryTokenState::kDiscarded) {
      continue;
    }
    SPIEL_CHECK_TRUE(!discarded_token.has_value());
    discarded_token = token;
  }
  SPIEL_CHECK_TRUE(discarded_token.has_value());
  SPIEL_CHECK_NE(*discarded_token, applied_token);
  for (Player viewer = 0; viewer < 2; ++viewer) {
    SPIEL_CHECK_TRUE(HasNeptuneApplicationInHistory(
        data, viewer, node.actor, applied_token, *discarded_token));
  }
}

bool IsSenateActionNode(NodeKind kind) {
  return kind == NodeKind::kSenateActionsLeft ||
         kind == NodeKind::kSenateActionsCenter ||
         kind == NodeKind::kSenateActionsRight;
}

bool AllowsRepeatedNodeFrame(NodeKind kind) {
  return kind == NodeKind::kResolveMilitaryStep ||
         kind == NodeKind::kEndMilitaryBatch ||
         kind == NodeKind::kCheckImmediateTerminal;
}

void ValidateContinuationMultiplicity(const DuelStateData& data) {
  std::vector<NodeFrame> frames{data.current};
  frames.insert(frames.end(), data.pending.begin(), data.pending.end());
  std::optional<NodeFrame> senate_frame;
  for (const NodeFrame& frame : frames) {
    if (AllowsRepeatedNodeFrame(frame.kind)) continue;
    const int count = static_cast<int>(
        std::count(frames.begin(), frames.end(), frame));
    if (!IsSenateActionNode(frame.kind)) {
      if (frame.kind == NodeKind::kDiscardAvailableCardOptional &&
          NodeSourceIs(frame.source, MaterialKind::kConspiracy, 11) &&
          count == 2) {
        SPIEL_CHECK_TRUE(data.current != frame);
        SPIEL_CHECK_EQ(
            std::count(data.pending.begin(), data.pending.end(), frame), 2);
        SPIEL_CHECK_EQ(
            std::count(data.pending.begin(), data.pending.end(),
                       NodeFrame{NodeKind::kRevealDraftAfterConspiracyDiscard,
                                 frame.actor, frame.source}),
            1);
        continue;
      }
      SPIEL_CHECK_EQ(count, 1);
      continue;
    }
    if (senate_frame) {
      SPIEL_CHECK_TRUE(frame == *senate_frame);
    } else {
      senate_frame = frame;
    }
    SPIEL_CHECK_LE(count, 3);
    const std::optional<MaterialIndex> material =
        DecodeMaterialNodeSource(frame.source);
    SPIEL_CHECK_TRUE(material.has_value());
    const int blue = rules::BuiltBuildingCount(
                         data, frame.actor, generated::BuildingType::kBlue) +
                     (rules::ControlsDecree(data, frame.actor, 12) ? 2 : 0);
    const int actions = blue >= 4 ? 3 : blue >= 2 ? 2 : 1;
    SPIEL_CHECK_LE(count, actions);
  }
}

void ValidatePendingStructure(const DuelStateData& data) {
  const std::vector<NodeFrame>& pending = data.pending;
  ValidateContinuationMultiplicity(data);
  std::array<int, 4> token_moves{};
  std::array<int, generated::kMaterialCount> military_batches{};
  for (std::size_t index = 0; index < pending.size(); ++index) {
    const NodeFrame& node = pending[index];
    if (node.kind == NodeKind::kMoveInfluence) {
      if (const std::optional<std::size_t> token =
              DecodeMilitaryTokenNodeSource(node.source)) {
        SPIEL_CHECK_TRUE(*token == 0 || *token == 3);
        SPIEL_CHECK_EQ(++token_moves[*token], 1);
        if (const std::optional<NodeFrame> military_frame =
                MilitaryBatchFrameBefore(data, index)) {
          SPIEL_CHECK_EQ(military_frame->actor, node.actor);
          SPIEL_CHECK_EQ(node.actor,
                         MilitaryTokenTriggerActor(data, *token));
          const std::optional<std::size_t> position_token =
              MilitaryTokenAtPosition(data.tracks.conflict_position);
          SPIEL_CHECK_TRUE(position_token.has_value());
          SPIEL_CHECK_EQ(*position_token, *token);
        } else {
          ValidateNeptuneMilitaryTokenContext(data, node, *token);
        }
      }
    }
    if (node.kind == NodeKind::kEndMilitaryBatch ||
        node.kind == NodeKind::kResolveMilitaryStep) {
      SpielFatalError("Invalid military pending stack");
    }
    if (node.kind != NodeKind::kCheckImmediateTerminal) continue;
    if (const std::optional<MaterialIndex> source =
            DecodeMaterialNodeSource(node.source);
        source &&
        !NodeSourceIs(node.source, MaterialKind::kDecree, 9)) {
      SPIEL_CHECK_EQ(++military_batches[*source], 1);
    }
    if (index + 1 >= pending.size() ||
        pending[index + 1] !=
            NodeFrame{NodeKind::kEndMilitaryBatch, node.actor,
                      node.source}) {
      SpielFatalError("Invalid military pending stack");
    }
    ++index;
    int steps = 0;
    while (index + 1 < pending.size() &&
           pending[index + 1].kind == NodeKind::kResolveMilitaryStep) {
      ++index;
      ++steps;
      if (pending[index].actor != node.actor ||
          pending[index].source != node.source) {
        SpielFatalError("Invalid military pending frame");
      }
    }
    SPIEL_CHECK_LT(
        steps, EffectiveNodeSourceMilitary(data, node.actor, node.source));
    if (steps == 0 && !IsPausedMilitaryTokenContinuation(data, index)) {
      SpielFatalError("Invalid empty military pending batch");
    }
  }
}

void ValidateNodeSourceState(const DuelStateData& data,
                             const NodeFrame& node) {
  if (node.source == kNoNodeSource) return;
  if (node.kind == NodeKind::kChoosePaymentPlan) {
    const std::optional<MaterialIndex> material =
        DecodeMaterialNodeSource(node.source);
    SPIEL_CHECK_TRUE(material.has_value());
    const std::optional<MaterialRef> ref = ToMaterialRef(*material);
    SPIEL_CHECK_TRUE(ref.has_value());
    SPIEL_CHECK_TRUE(ref->kind == MaterialKind::kBuilding);
    const MaterialPlacement& placement = data.materials[*material];
    SPIEL_CHECK_TRUE(placement.zone == Zone::kDraftPool);
    SPIEL_CHECK_EQ(placement.known_to, kKnownToBoth);
    SPIEL_CHECK_TRUE(HasFlag(placement, MaterialFlag::kFaceUp));
    return;
  }
  if (const std::optional<std::size_t> token =
          DecodeMilitaryTokenNodeSource(node.source)) {
    SPIEL_CHECK_TRUE(data.tracks.military_tokens[*token] ==
                     MilitaryTokenState::kApplied);
    return;
  }
  const std::optional<MaterialIndex> material =
      DecodeMaterialNodeSource(node.source);
  SPIEL_CHECK_TRUE(material.has_value());
  const std::optional<MaterialRef> ref = ToMaterialRef(*material);
  SPIEL_CHECK_TRUE(ref.has_value());
  const MaterialPlacement& placement = data.materials[*material];
  SPIEL_CHECK_EQ(placement.known_to, kKnownToBoth);
  SPIEL_CHECK_TRUE(HasFlag(placement, MaterialFlag::kFaceUp));
  switch (ref->kind) {
    case MaterialKind::kBuilding:
      SPIEL_CHECK_TRUE(IsConstructedBy(data, *material, node.actor));
      break;
    case MaterialKind::kWonder: {
      const bool wonder_draft_effect =
          (ref->id == 13 &&
           (node.kind == NodeKind::kChooseConspiracy ||
            node.kind == NodeKind::kChooseConspireRemnantPosition) &&
           !HasFlag(placement, MaterialFlag::kConstructed)) ||
          (ref->id == 14 && node.kind == NodeKind::kPlaceInfluence &&
           !HasFlag(placement, MaterialFlag::kConstructed));
      if (wonder_draft_effect) {
        SPIEL_CHECK_TRUE(IsOwnedBy(data, *material, node.actor));
        SPIEL_CHECK_TRUE(!HasFlag(placement, MaterialFlag::kConstructed));
        SPIEL_CHECK_TRUE(!data.pending_turn.has_value());
        SPIEL_CHECK_TRUE(!data.pending.empty());
        SPIEL_CHECK_TRUE((data.pending.back() ==
                          NodeFrame{NodeKind::kSelectWonder, node.actor}));
      } else {
        SPIEL_CHECK_TRUE(IsConstructedBy(data, *material, node.actor));
      }
      break;
    }
    case MaterialKind::kProgress:
    case MaterialKind::kDivinity:
    case MaterialKind::kMythology:
      SPIEL_CHECK_TRUE(IsOwnedBy(data, *material, node.actor));
      break;
    case MaterialKind::kConspiracy:
      SPIEL_CHECK_TRUE(placement.zone == Zone::kPlayerArea);
      SPIEL_CHECK_TRUE(IsPlayer(placement.owner));
      SPIEL_CHECK_TRUE(HasFlag(placement, MaterialFlag::kTriggered));
      if (node.kind != NodeKind::kChooseProgressToken || ref->id != 14) {
        SPIEL_CHECK_EQ(placement.owner, node.actor);
      }
      break;
    case MaterialKind::kDecree:
      SPIEL_CHECK_TRUE(placement.zone == Zone::kBoard);
      SPIEL_CHECK_EQ(placement.owner, -1);
      break;
    case MaterialKind::kOffering:
    case MaterialKind::kCount:
      SpielFatalError("Invalid material node source");
  }
}

bool HasTriggeredConspiracy(const DuelStateData& data, Player actor,
                            std::int16_t id) {
  const MaterialPlacement& placement =
      data.materials[Material(MaterialKind::kConspiracy, id)];
  return placement.zone == Zone::kPlayerArea && placement.owner == actor &&
         placement.known_to == kKnownToBoth &&
         HasFlag(placement, MaterialFlag::kFaceUp) &&
         HasFlag(placement, MaterialFlag::kTriggered);
}

void ValidateResolutionContext(const DuelStateData& data, Player actor) {
  if (data.pending_turn) {
    SPIEL_CHECK_EQ(data.pending_turn->actor, actor);
    return;
  }
  SPIEL_CHECK_TRUE(!data.pending.empty());
  SPIEL_CHECK_TRUE((data.pending.front() ==
                    NodeFrame{NodeKind::kPlayerTurn, actor}));
}

void ValidateProgressResolutionContext(const DuelStateData& data,
                                       const NodeFrame& node) {
  if (NodeSourceIs(node.source, MaterialKind::kConspiracy, 14)) {
    const std::optional<MaterialIndex> source =
        DecodeMaterialNodeSource(node.source);
    SPIEL_CHECK_TRUE(source.has_value());
    const Player owner = data.materials[*source].owner;
    SPIEL_CHECK_TRUE(IsPlayer(owner));
    ValidateResolutionContext(data, owner);
    return;
  }
  const std::optional<MaterialRef> source = NodeSourceMaterialRef(node.source);
  if (source && source->kind == MaterialKind::kProgress) {
    const auto coercion = std::find_if(
        data.pending.begin(), data.pending.end(), [](const NodeFrame& pending) {
          return pending.kind == NodeKind::kMoveInfluence &&
                 NodeSourceIs(pending.source, MaterialKind::kConspiracy, 14);
        });
    if (coercion != data.pending.end()) {
      SPIEL_CHECK_TRUE(HasTriggeredConspiracy(data, coercion->actor, 14));
      ValidateResolutionContext(data, coercion->actor);
      return;
    }
  }
  ValidateResolutionContext(data, node.actor);
}

void ValidateMilitaryTokenContext(const DuelStateData& data,
                                  const NodeFrame& node) {
  const std::optional<std::size_t> token =
      DecodeMilitaryTokenNodeSource(node.source);
  SPIEL_CHECK_TRUE(token.has_value());
  if (const std::optional<NodeFrame> military_frame =
          ActiveMilitaryBatchFrame(data)) {
    SPIEL_CHECK_EQ(military_frame->actor, node.actor);
    SPIEL_CHECK_EQ(node.actor, MilitaryTokenTriggerActor(data, *token));
    const std::optional<std::size_t> position_token =
        MilitaryTokenAtPosition(data.tracks.conflict_position);
    SPIEL_CHECK_TRUE(position_token.has_value());
    SPIEL_CHECK_EQ(*position_token, *token);
  } else {
    ValidateNeptuneMilitaryTokenContext(data, node, *token);
  }
  const int move_continuations = static_cast<int>(std::count(
      data.pending.begin(), data.pending.end(),
      NodeFrame{NodeKind::kMoveInfluence, node.actor, node.source}));
  if (node.kind == NodeKind::kRemoveInfluence) {
    SPIEL_CHECK_EQ(move_continuations, 1);
    SPIEL_CHECK_TRUE(!data.pending.empty());
    SPIEL_CHECK_TRUE((data.pending.back() ==
                      NodeFrame{NodeKind::kMoveInfluence, node.actor,
                                node.source}));
  } else {
    SPIEL_CHECK_EQ(move_continuations, 0);
  }
}

void ValidateConspiracyContext(const DuelStateData& data,
                               const NodeFrame& node,
                               std::int16_t id) {
  SPIEL_CHECK_TRUE(
      NodeSourceIs(node.source, MaterialKind::kConspiracy, id));
  ValidateResolutionContext(data, node.actor);
  SPIEL_CHECK_TRUE(HasTriggeredConspiracy(data, node.actor, id));
}

void ValidateStateData(const DuelStateData& data) {
  SPIEL_CHECK_LE(data.expansion_mask, kExpBoth);
  ValidateNode(data.current);
  ValidateNodeSourceState(data, data.current);
  SPIEL_CHECK_TRUE(data.current.kind != NodeKind::kAwaitingSetup);
  if (data.has_pantheon()) {
    for (int type = 1; type <= 5; ++type) {
      DivinityDeckCandidates(data, type);
    }
  }
  SPIEL_CHECK_LE(data.pending.size(), kMaxPendingNodes);
  for (const NodeFrame& node : data.pending) {
    ValidateNode(node);
    ValidateNodeSourceState(data, node);
  }
  ValidatePendingStructure(data);
  SPIEL_CHECK_GE(static_cast<int>(data.pending_opponent_building_type), 0);
  SPIEL_CHECK_LE(static_cast<int>(data.pending_opponent_building_type),
                 static_cast<int>(generated::BuildingType::kSenator));
  const bool has_opponent_building_choice =
      data.current.kind == NodeKind::kChooseOpponentBuilding ||
      std::find_if(data.pending.begin(), data.pending.end(),
                   [](const NodeFrame& node) {
                     return node.kind == NodeKind::kChooseOpponentBuilding;
                   }) != data.pending.end();
  if (has_opponent_building_choice) {
    SPIEL_CHECK_TRUE(data.pending_opponent_building_type !=
                     generated::BuildingType::kNone);
  } else {
    SPIEL_CHECK_TRUE(data.pending_opponent_building_type ==
                     generated::BuildingType::kNone);
  }
  if (data.pending_turn) {
    SPIEL_CHECK_TRUE(IsPlayer(data.pending_turn->actor));
  }
  if (data.may_trigger_prepared_conspiracy) {
    SPIEL_CHECK_TRUE(data.has_agora());
    SPIEL_CHECK_TRUE(data.current.kind == NodeKind::kPlayerTurn);
    SPIEL_CHECK_TRUE(!PreparedConspiracyCandidates(
                          data, data.current.actor)
                          .empty());
  }
  switch (data.current.kind) {
    case NodeKind::kSelectWonder:
      SPIEL_CHECK_TRUE(!data.pending_turn.has_value());
      SPIEL_CHECK_TRUE(data.pending.empty());
      SPIEL_CHECK_TRUE(HasSelectableWonder(data));
      break;
    case NodeKind::kChooseProgressToken: {
      ValidateProgressResolutionContext(data, data.current);
      SPIEL_CHECK_TRUE(HasBoardProgressToken(data));
      break;
    }
    case NodeKind::kChooseDiscardedBuilding:
      SPIEL_CHECK_TRUE(data.pending_turn.has_value());
      SPIEL_CHECK_EQ(data.pending_turn->actor, data.current.actor);
      SPIEL_CHECK_TRUE(!DiscardedBuildingCandidates(data).empty());
      break;
    case NodeKind::kChooseProgressTokenFromBox:
      if (NodeSourceIs(data.current.source, MaterialKind::kConspiracy, 10)) {
        ValidateConspiracyContext(data, data.current, 10);
        SPIEL_CHECK_TRUE(
            !EspionageSelectionCandidates(data, data.current.actor).empty());
      } else {
        SPIEL_CHECK_TRUE(
            NodeSourceIs(data.current.source, MaterialKind::kWonder, 6));
        SPIEL_CHECK_TRUE(data.pending_turn.has_value());
        SPIEL_CHECK_EQ(data.pending_turn->actor, data.current.actor);
        SPIEL_CHECK_TRUE(!GreatLibrarySelectionCandidates(
                              data, data.current.actor)
                              .empty());
      }
      break;
    case NodeKind::kChooseAndPlaceDivinity:
      ValidateResolutionContext(data, data.current.actor);
      SPIEL_CHECK_TRUE(
          !MythologySelectionCandidates(data, data.current.actor).empty());
      SPIEL_CHECK_TRUE(HasEmptyPantheonSpace(data));
      break;
    case NodeKind::kChooseOpponentBuilding: {
      const generated::BuildingType type =
          data.pending_opponent_building_type;
      const bool conspiracy_source =
          NodeSourceIs(data.current.source, MaterialKind::kConspiracy, 3) ||
          NodeSourceIs(data.current.source, MaterialKind::kConspiracy, 4);
      if (conspiracy_source) {
        const std::int16_t conspiracy_id =
            NodeSourceIs(data.current.source, MaterialKind::kConspiracy, 3)
                ? 3
                : 4;
        SPIEL_CHECK_TRUE(type == (conspiracy_id == 3
                                      ? generated::BuildingType::kBlue
                                      : generated::BuildingType::kYellow));
        ValidateConspiracyContext(data, data.current, conspiracy_id);
        SPIEL_CHECK_TRUE(!data.pending.empty());
        SPIEL_CHECK_TRUE((data.pending.back() ==
                          NodeFrame{NodeKind::kMoveInfluence,
                                    data.current.actor,
                                    data.current.source}));
      } else {
        const std::int16_t wonder_id =
            NodeSourceIs(data.current.source, MaterialKind::kWonder, 9)
                ? 9
                : 12;
        SPIEL_CHECK_TRUE(
            type == generated::kWonders[wonder_id - 1]
                        .discard_opponent_building);
        SPIEL_CHECK_TRUE(data.pending_turn.has_value());
        SPIEL_CHECK_EQ(data.pending_turn->actor, data.current.actor);
      }
      SPIEL_CHECK_TRUE(!OpponentBuildingCandidates(
                            data, data.current.actor, type)
                            .empty());
      break;
    }
    case NodeKind::kChooseConspiracy: {
      const bool wonder_source =
          NodeSourceIs(data.current.source, MaterialKind::kWonder, 13);
      if (!wonder_source) {
        SPIEL_CHECK_TRUE(data.pending_turn.has_value());
        SPIEL_CHECK_EQ(data.pending_turn->actor, data.current.actor);
        SPIEL_CHECK_TRUE(data.pending.empty());
      } else {
        SPIEL_CHECK_TRUE(!data.pending_turn.has_value());
        SPIEL_CHECK_EQ(data.pending.size(), 1);
        SPIEL_CHECK_TRUE((data.pending.back() ==
                          NodeFrame{NodeKind::kSelectWonder,
                                    data.current.actor}));
      }
      const std::size_t candidates =
          CuriaSelectionCandidates(data, data.current.actor).size();
      SPIEL_CHECK_GE(candidates, 1);
      SPIEL_CHECK_LE(candidates, 2);
      break;
    }
    case NodeKind::kChooseConspireRemnantPosition:
      if (!NodeSourceIs(data.current.source, MaterialKind::kWonder, 13)) {
        SPIEL_CHECK_TRUE(data.pending_turn.has_value());
        SPIEL_CHECK_EQ(data.pending_turn->actor, data.current.actor);
        SPIEL_CHECK_TRUE(data.pending.empty());
      } else {
        SPIEL_CHECK_TRUE(!data.pending_turn.has_value());
        SPIEL_CHECK_EQ(data.pending.size(), 1);
        SPIEL_CHECK_TRUE((data.pending.back() ==
                          NodeFrame{NodeKind::kSelectWonder,
                                    data.current.actor}));
      }
      SPIEL_CHECK_EQ(CuriaSelectionCandidates(data, data.current.actor).size(),
                     1);
      break;
    case NodeKind::kTriggerPreparedConspiracy:
      SPIEL_CHECK_TRUE(!data.pending_turn.has_value());
      SPIEL_CHECK_EQ(data.pending.size(), 1);
      SPIEL_CHECK_TRUE((data.pending.back() ==
                        NodeFrame{NodeKind::kPlayerTurn,
                                  data.current.actor}));
      SPIEL_CHECK_TRUE(!PreparedConspiracyCandidates(
                            data, data.current.actor)
                            .empty());
      break;
    case NodeKind::kTriggerUnpreparedConspiracy:
      SPIEL_CHECK_TRUE(data.pending_turn.has_value());
      SPIEL_CHECK_EQ(data.pending_turn->actor, data.current.actor);
      SPIEL_CHECK_TRUE(!UnpreparedConspiracyCandidates(
                            data, data.current.actor)
                            .empty());
      break;
    case NodeKind::kChooseConspiratorAction:
      SPIEL_CHECK_TRUE(data.pending_turn.has_value());
      SPIEL_CHECK_EQ(data.pending_turn->actor, data.current.actor);
      break;
    case NodeKind::kSenateActionsLeft:
    case NodeKind::kSenateActionsCenter:
    case NodeKind::kSenateActionsRight:
      SPIEL_CHECK_TRUE(data.pending_turn.has_value());
      SPIEL_CHECK_EQ(data.pending_turn->actor, data.current.actor);
      break;
    case NodeKind::kPlaceInfluence:
      if (NodeSourceIs(data.current.source, MaterialKind::kConspiracy, 9)) {
        ValidateConspiracyContext(data, data.current, 9);
      } else if (NodeSourceIs(data.current.source, MaterialKind::kWonder,
                              14) &&
                 !IsConstructedBy(
                     data, Material(MaterialKind::kWonder, 14),
                     data.current.actor)) {
        SPIEL_CHECK_TRUE(!data.pending_turn.has_value());
        SPIEL_CHECK_EQ(data.pending.size(), 1);
        SPIEL_CHECK_TRUE((data.pending.back() ==
                          NodeFrame{NodeKind::kSelectWonder,
                                    data.current.actor}));
      } else {
        SPIEL_CHECK_TRUE(data.pending_turn.has_value());
        SPIEL_CHECK_EQ(data.pending_turn->actor, data.current.actor);
      }
      break;
    case NodeKind::kPlaceInfluenceForced:
      SPIEL_CHECK_GT(data.senate_reserve[data.current.actor], 0);
      ValidateMilitaryTokenContext(data, data.current);
      break;
    case NodeKind::kMoveInfluence: {
      SPIEL_CHECK_TRUE(HasOwnedInfluence(data, data.current.actor));
      if (DecodeMilitaryTokenNodeSource(data.current.source)) {
        ValidateMilitaryTokenContext(data, data.current);
      } else if (const std::optional<MaterialRef> ref =
                     NodeSourceMaterialRef(data.current.source);
                 ref && ref->kind == MaterialKind::kConspiracy) {
        SPIEL_CHECK_TRUE(!ActiveMilitaryBatchFrame(data).has_value());
        ValidateConspiracyContext(data, data.current, ref->id);
      } else {
        SPIEL_CHECK_TRUE(!ActiveMilitaryBatchFrame(data).has_value());
        ValidateResolutionContext(data, data.current.actor);
      }
      break;
    }
    case NodeKind::kRemoveInfluence: {
      SPIEL_CHECK_TRUE(HasOwnedInfluence(data, 1 - data.current.actor));
      if (DecodeMilitaryTokenNodeSource(data.current.source)) {
        ValidateMilitaryTokenContext(data, data.current);
      } else {
        SPIEL_CHECK_TRUE(!ActiveMilitaryBatchFrame(data).has_value());
        ValidateConspiracyContext(data, data.current, 9);
      }
      break;
    }
    case NodeKind::kMoveDecree: {
      ValidateConspiracyContext(data, data.current, 15);
      SPIEL_CHECK_TRUE(!DecreeMoveCandidates(data).empty());
      break;
    }
    case NodeKind::kChooseDivinityDeck: {
      SPIEL_CHECK_TRUE(data.pending_turn.has_value());
      SPIEL_CHECK_TRUE(data.pending.empty());
      SPIEL_CHECK_EQ(data.pending_turn->actor, data.current.actor);
      bool has_deck = false;
      for (int type = 1; type <= 5; ++type) {
        has_deck = has_deck || !DivinityDeckCandidates(data, type).empty();
      }
      SPIEL_CHECK_TRUE(has_deck);
      break;
    }
    case NodeKind::kChooseDivinityFromDeck:
      SPIEL_CHECK_TRUE(data.pending_turn.has_value());
      SPIEL_CHECK_TRUE(data.pending.empty());
      SPIEL_CHECK_EQ(data.pending_turn->actor, data.current.actor);
      SPIEL_CHECK_TRUE(!DivineTheaterCandidates(data).empty());
      break;
    case NodeKind::kChooseEnkiProgressToken:
      SPIEL_CHECK_TRUE(data.pending_turn.has_value());
      SPIEL_CHECK_TRUE(data.pending.empty());
      SPIEL_CHECK_EQ(data.pending_turn->actor, data.current.actor);
      SPIEL_CHECK_TRUE(IsOwnedBy(
          data, Material(MaterialKind::kDivinity, 1), data.current.actor));
      SPIEL_CHECK_TRUE(!EnkiRewardCandidates(data).empty());
      break;
    case NodeKind::kPlaceSnakeToken:
      SPIEL_CHECK_TRUE(data.pending_turn.has_value());
      SPIEL_CHECK_TRUE(data.pending.empty());
      SPIEL_CHECK_EQ(data.pending_turn->actor, data.current.actor);
      SPIEL_CHECK_TRUE(IsOwnedBy(
          data, Material(MaterialKind::kDivinity, 3), data.current.actor));
      SPIEL_CHECK_TRUE(std::none_of(
          data.materials.begin(), data.materials.end(),
          [](const MaterialPlacement& placement) {
            return HasFlag(placement, MaterialFlag::kSnakeMarked);
          }));
      SPIEL_CHECK_TRUE(
          !NisabaBuildingCandidates(data, data.current.actor).empty());
      break;
    case NodeKind::kTakeBuilding:
      if (NodeSourceIs(data.current.source, MaterialKind::kConspiracy, 13)) {
        ValidateConspiracyContext(data, data.current, 13);
      } else {
        SPIEL_CHECK_TRUE(
            NodeSourceIs(data.current.source, MaterialKind::kDivinity, 5));
        SPIEL_CHECK_TRUE(data.pending_turn.has_value());
        SPIEL_CHECK_TRUE(data.pending.empty());
        SPIEL_CHECK_EQ(data.pending_turn->actor, data.current.actor);
        SPIEL_CHECK_TRUE(IsOwnedBy(
            data, Material(MaterialKind::kDivinity, 5),
            data.current.actor));
      }
      SPIEL_CHECK_TRUE(
          !BaalBuildingCandidates(data, data.current.actor).empty());
      break;
    case NodeKind::kDiscardAgeCard:
      SPIEL_CHECK_TRUE(data.pending_turn.has_value());
      SPIEL_CHECK_TRUE(data.pending.empty());
      SPIEL_CHECK_EQ(data.pending_turn->actor, data.current.actor);
      SPIEL_CHECK_TRUE(IsOwnedBy(
          data, Material(MaterialKind::kDivinity, 9), data.current.actor));
      SPIEL_CHECK_TRUE(!ZeusDraftCandidates(data).empty());
      break;
    case NodeKind::kDeconstructWonder:
      SPIEL_CHECK_TRUE(data.pending_turn.has_value());
      SPIEL_CHECK_TRUE(data.pending.empty());
      SPIEL_CHECK_EQ(data.pending_turn->actor, data.current.actor);
      SPIEL_CHECK_TRUE(IsOwnedBy(
          data, Material(MaterialKind::kDivinity, 10), data.current.actor));
      SPIEL_CHECK_TRUE(!ConstructedWonderCandidates(data).empty());
      break;
    case NodeKind::kConstructWonderWithDiscardedBuilding:
      SPIEL_CHECK_TRUE(data.pending_turn.has_value());
      SPIEL_CHECK_TRUE(data.pending.empty());
      SPIEL_CHECK_EQ(data.pending_turn->actor, data.current.actor);
      SPIEL_CHECK_TRUE(IsOwnedBy(
          data, Material(MaterialKind::kDivinity, 11), data.current.actor));
      SPIEL_CHECK_TRUE(!DiscardedBuildingCandidates(data).empty());
      SPIEL_CHECK_TRUE(!UnconstructedWonderCandidates(
                            data, data.current.actor)
                            .empty());
      break;
    case NodeKind::kTakeUnconstructedWonder:
      if (NodeSourceIs(data.current.source, MaterialKind::kConspiracy, 1)) {
        ValidateConspiracyContext(data, data.current, 1);
        SPIEL_CHECK_TRUE(!data.pending.empty());
        SPIEL_CHECK_TRUE((data.pending.back() ==
                          NodeFrame{NodeKind::kMoveInfluence,
                                    data.current.actor,
                                    data.current.source}));
      } else {
        SPIEL_CHECK_TRUE(
            NodeSourceIs(data.current.source, MaterialKind::kDivinity, 12));
        SPIEL_CHECK_TRUE(data.pending_turn.has_value());
        SPIEL_CHECK_TRUE(data.pending.empty());
        SPIEL_CHECK_EQ(data.pending_turn->actor, data.current.actor);
        SPIEL_CHECK_TRUE(IsOwnedBy(
            data, Material(MaterialKind::kDivinity, 12),
            data.current.actor));
      }
      SPIEL_CHECK_TRUE(!UnconstructedWonderCandidates(
                            data, 1 - data.current.actor)
                            .empty());
      break;
    case NodeKind::kPlaceMinervaToken:
      SPIEL_CHECK_TRUE(data.pending_turn.has_value());
      SPIEL_CHECK_TRUE(data.pending.empty());
      SPIEL_CHECK_EQ(data.pending_turn->actor, data.current.actor);
      SPIEL_CHECK_TRUE(IsOwnedBy(
          data, Material(MaterialKind::kDivinity, 14), data.current.actor));
      break;
    case NodeKind::kDiscardMilitaryToken:
      SPIEL_CHECK_TRUE(data.pending_turn.has_value());
      SPIEL_CHECK_TRUE(data.pending.empty());
      SPIEL_CHECK_EQ(data.pending_turn->actor, data.current.actor);
      SPIEL_CHECK_TRUE(IsOwnedBy(
          data, Material(MaterialKind::kDivinity, 15), data.current.actor));
      SPIEL_CHECK_TRUE(!AvailableMilitaryTokens(data).empty());
      break;
    case NodeKind::kApplyMilitaryToken:
      SPIEL_CHECK_TRUE(data.pending_turn.has_value());
      SPIEL_CHECK_TRUE(data.pending.empty());
      SPIEL_CHECK_EQ(data.pending_turn->actor, data.current.actor);
      SPIEL_CHECK_TRUE(IsOwnedBy(
          data, Material(MaterialKind::kDivinity, 15), data.current.actor));
      SPIEL_CHECK_TRUE(!AvailableMilitaryTokens(data).empty());
      SPIEL_CHECK_TRUE(std::find(data.tracks.military_tokens.begin(),
                                data.tracks.military_tokens.end(),
                                MilitaryTokenState::kDiscarded) !=
                       data.tracks.military_tokens.end());
      break;
    case NodeKind::kChooseDivinityFromTopCards:
      SPIEL_CHECK_TRUE(data.pending_turn.has_value());
      SPIEL_CHECK_TRUE(data.pending.empty());
      SPIEL_CHECK_EQ(data.pending_turn->actor, data.current.actor);
      SPIEL_CHECK_TRUE(IsOwnedBy(
          data, Material(MaterialKind::kDivinity, 16), data.current.actor));
      SPIEL_CHECK_TRUE(!GateCandidates(data).empty());
      break;
    case NodeKind::kPlayerTurn:
      SPIEL_CHECK_TRUE(!data.pending_turn.has_value());
      SPIEL_CHECK_TRUE(data.pending.empty());
      SPIEL_CHECK_TRUE(HasPublicAvailableDraftBuilding(data));
      break;
    case NodeKind::kChoosePaymentPlan: {
      SPIEL_CHECK_TRUE(!data.pending_turn.has_value());
      SPIEL_CHECK_TRUE(data.pending.empty());
      const generated::CanonicalAction& construction =
          PendingPaymentConstructionAction(data);
      const MaterialIndex building = Material(
          MaterialKind::kBuilding, construction.arguments[0]);
      const std::vector<MaterialIndex> available =
          rules::AvailableDraftBuildings(data, data.tracks.age);
      SPIEL_CHECK_TRUE(
          std::binary_search(available.begin(), available.end(), building));
      const std::vector<rules::PaymentPlan> plans = PendingPaymentPlans(data);
      SPIEL_CHECK_TRUE(
          RequiresPaymentChoice(data, data.current.actor, plans));
      std::set<int> trade_costs;
      std::set<generated::Resource> ignored_costs;
      for (const rules::PaymentPlan& plan : plans) {
        SPIEL_CHECK_LE(plan.coin_cost,
                       SpendableCoins(data, data.current.actor));
        SPIEL_CHECK_TRUE(plan.ignored_cost != generated::Resource::kCount);
        SPIEL_CHECK_TRUE(trade_costs.insert(plan.trade_cost).second);
        SPIEL_CHECK_TRUE(ignored_costs.insert(plan.ignored_cost).second);
      }
      break;
    }
    case NodeKind::kSelectStartPlayer:
    case NodeKind::kTerminal:
      SPIEL_CHECK_TRUE(!data.pending_turn.has_value());
      SPIEL_CHECK_TRUE(data.pending.empty());
      break;
    case NodeKind::kChance:
      SPIEL_CHECK_TRUE(data.pending_shuffle.has_value());
      if (data.pending_shuffle->scope == ChanceScope::kGreatLibraryBox ||
          data.pending_shuffle->scope ==
              ChanceScope::kGreatLibrarySelection) {
        const NodeFrame continuation{
            NodeKind::kChooseProgressTokenFromBox,
            data.pending_shuffle->owner,
            MaterialNodeSource(Material(MaterialKind::kWonder, 6))};
        SPIEL_CHECK_TRUE(
            data.pending_shuffle->continuation == continuation);
        SPIEL_CHECK_TRUE(data.pending_turn.has_value());
        SPIEL_CHECK_EQ(data.pending_turn->actor,
                       data.pending_shuffle->owner);
        SPIEL_CHECK_TRUE(data.pending.empty());
        ValidateNodeSourceState(data, continuation);
        break;
      }
      if (data.pending_shuffle->scope ==
          ChanceScope::kObscurantismSelection) {
        SPIEL_CHECK_TRUE((data.pending_shuffle->continuation ==
                          NodeFrame{NodeKind::kLockProgressToken,
                                    data.pending_shuffle->owner,
                                    MaterialNodeSource(Material(
                                        MaterialKind::kConspiracy, 5))}));
        ValidateConspiracyContext(
            data, data.pending_shuffle->continuation, 5);
        break;
      }
      if (data.pending_shuffle->scope ==
          ChanceScope::kEspionageSelection) {
        SPIEL_CHECK_TRUE((data.pending_shuffle->continuation ==
                          NodeFrame{NodeKind::kChooseProgressTokenFromBox,
                                    data.pending_shuffle->owner,
                                    MaterialNodeSource(Material(
                                        MaterialKind::kConspiracy, 10))}));
        ValidateConspiracyContext(
            data, data.pending_shuffle->continuation, 10);
        break;
      }
      SPIEL_CHECK_TRUE(data.pending.empty());
      SPIEL_CHECK_EQ(
          data.pending_turn.has_value(),
          data.pending_shuffle->continuation.kind ==
                  NodeKind::kChooseProgressTokenFromBox ||
              data.pending_shuffle->continuation.kind ==
                  NodeKind::kChooseDivinityFromDeck ||
              data.pending_shuffle->continuation.kind ==
                  NodeKind::kChooseDivinityFromTopCards);
      if (data.pending_turn) {
        SPIEL_CHECK_EQ(data.pending_turn->actor,
                       data.pending_shuffle->owner);
        if (data.pending_shuffle->continuation.kind ==
            NodeKind::kChooseProgressTokenFromBox) {
          SPIEL_CHECK_TRUE(
              data.pending_shuffle->scope == ChanceScope::kGreatLibraryBox ||
              data.pending_shuffle->scope ==
                  ChanceScope::kGreatLibrarySelection);
        } else {
          SPIEL_CHECK_TRUE(data.pending_shuffle->scope ==
                           ChanceScope::kEnkiBox);
        }
        SPIEL_CHECK_EQ(data.pending_shuffle->continuation.actor,
                       data.pending_turn->actor);
      }
      break;
    case NodeKind::kConstructBuildingFromBox:
      ValidateConspiracyContext(data, data.current, 8);
      SPIEL_CHECK_TRUE(
          !TreasonBuildingCandidates(data, data.current.actor).empty());
      break;
    case NodeKind::kConstructLastRowBuilding:
      ValidateConspiracyContext(data, data.current, 7);
      SPIEL_CHECK_TRUE(!LastRowBuildingCandidates(data).empty());
      break;
    case NodeKind::kLockProgressToken:
      ValidateConspiracyContext(data, data.current, 5);
      SPIEL_CHECK_TRUE(
          !LockProgressCandidates(data, data.current.actor).empty());
      break;
    case NodeKind::kDiscardAvailableCardRequired:
    case NodeKind::kDiscardAvailableCardOptional:
      ValidateConspiracyContext(data, data.current, 11);
      SPIEL_CHECK_TRUE(!ConspiracyDiscardCandidates(data).empty());
      break;
    case NodeKind::kSwapBuilding:
      ValidateConspiracyContext(data, data.current, 14);
      SPIEL_CHECK_TRUE(std::none_of(
          data.pending.begin(), data.pending.end(),
          [&](const NodeFrame& node) {
            return node.kind == NodeKind::kChooseProgressToken &&
                   node.source == data.current.source;
          }));
      SPIEL_CHECK_TRUE(
          !SwapBuildingCandidates(data, data.current.actor).empty());
      break;
    case NodeKind::kDestroyConstructedWonder:
      ValidateConspiracyContext(data, data.current, 16);
      SPIEL_CHECK_TRUE(!OpponentConstructedWonderCandidates(
                            data, data.current.actor)
                            .empty());
      break;
    case NodeKind::kResolveMilitaryStep:
    case NodeKind::kEndMilitaryBatch:
    case NodeKind::kCheckImmediateTerminal:
    case NodeKind::kRevealDraftAfterConspiracyDiscard:
      SpielFatalError("Internal pending node cannot be current");
      break;
    case NodeKind::kAwaitingSetup:
    case NodeKind::kCount:
      SpielFatalError("Invalid current node");
  }
  for (MaterialIndex material = 0; material < data.materials.size();
       ++material) {
    const MaterialPlacement& placement = data.materials[material];
    SPIEL_CHECK_GE(static_cast<int>(placement.zone), 0);
    SPIEL_CHECK_LT(static_cast<int>(placement.zone),
                   static_cast<int>(Zone::kCount));
    SPIEL_CHECK_GE(placement.owner, -1);
    SPIEL_CHECK_LE(placement.owner, 1);
    SPIEL_CHECK_EQ(placement.known_to & ~kKnownToBoth, 0);
    SPIEL_CHECK_EQ(placement.flags & ~kAllMaterialFlags, 0);
    if (!IsMaterialEnabled(data, material)) {
      SPIEL_CHECK_TRUE(placement.zone == Zone::kExcluded);
      SPIEL_CHECK_EQ(placement.position, 0);
      SPIEL_CHECK_EQ(placement.owner, -1);
      SPIEL_CHECK_EQ(placement.known_to, kKnownToBoth);
      SPIEL_CHECK_EQ(placement.flags, 0);
    } else {
      SPIEL_CHECK_TRUE(placement.zone != Zone::kExcluded);
      if (placement.zone == Zone::kDraftPool) {
        SPIEL_CHECK_TRUE(
            DecodeDraftPosition(placement.position, data.has_agora())
                .has_value());
      }
    }
  }
  int snake_markers = 0;
  for (MaterialIndex material = 0; material < generated::kMaterialCount;
       ++material) {
    const MaterialPlacement& placement = data.materials[material];
    if (!HasFlag(placement, MaterialFlag::kSnakeMarked)) continue;
    ++snake_markers;
    const auto ref = ToMaterialRef(material);
    SPIEL_CHECK_TRUE(ref.has_value());
    SPIEL_CHECK_TRUE(ref->kind == MaterialKind::kBuilding);
    SPIEL_CHECK_TRUE(generated::kBuildings[ref->id - 1].type ==
                     generated::BuildingType::kGreen);
    SPIEL_CHECK_TRUE(placement.zone == Zone::kPlayerArea);
    SPIEL_CHECK_EQ(placement.position, ref->id);
    SPIEL_CHECK_TRUE(IsPlayer(placement.owner));
    SPIEL_CHECK_EQ(placement.known_to, kKnownToBoth);
    SPIEL_CHECK_EQ(
        placement.flags,
        static_cast<MaterialFlags>(MaterialFlag::kFaceUp) |
            static_cast<MaterialFlags>(MaterialFlag::kConstructed) |
            static_cast<MaterialFlags>(MaterialFlag::kSnakeMarked));
    const MaterialPlacement& nisaba =
        data.materials[Material(MaterialKind::kDivinity, 3)];
    SPIEL_CHECK_TRUE(nisaba.zone == Zone::kPlayerArea);
    SPIEL_CHECK_EQ(nisaba.owner, 1 - placement.owner);
  }
  SPIEL_CHECK_LE(snake_markers, data.has_pantheon() ? 1 : 0);
  for (Player player = 0; player < 2; ++player) {
    SPIEL_CHECK_GE(data.players[player].coins, 0);
    SPIEL_CHECK_GE(data.players[player].astarte_coins, 0);
    SPIEL_CHECK_LE(data.players[player].astarte_coins,
                   data.has_pantheon() ? 7 : 0);
    if (data.players[player].astarte_coins > 0) {
      const MaterialPlacement& astarte =
          data.materials[Material(MaterialKind::kDivinity, 4)];
      SPIEL_CHECK_TRUE(astarte.zone == Zone::kPlayerArea);
      SPIEL_CHECK_EQ(astarte.owner, player);
      SPIEL_CHECK_EQ(astarte.known_to, kKnownToBoth);
      SPIEL_CHECK_EQ(
          astarte.flags,
          static_cast<MaterialFlags>(MaterialFlag::kFaceUp));
    }
    SPIEL_CHECK_LE(static_cast<std::int64_t>(data.players[player].coins) +
                       MaximumFutureCoinGain(data, player),
                   std::numeric_limits<std::int32_t>::max());
    int influence = data.senate_reserve[player];
    for (std::uint8_t count : data.senate_influence[player]) {
      influence += count;
    }
    SPIEL_CHECK_EQ(influence, data.has_agora() ? 12 : 0);
    SPIEL_CHECK_LE(data.visible_history[player].size(), kMaxVisibleEvents);
    for (const VisibleEvent& event : data.visible_history[player]) {
      ValidateEvent(event);
    }
  }
  SPIEL_CHECK_GE(data.tracks.age, 0);
  SPIEL_CHECK_LE(data.tracks.age, 3);
  SPIEL_CHECK_TRUE(data.tracks.game_start_player == kInvalidPlayer ||
                   data.tracks.game_start_player == 0 ||
                   data.tracks.game_start_player == 1);
  SPIEL_CHECK_TRUE(data.tracks.age_start_player == kInvalidPlayer ||
                   data.tracks.age_start_player == 0 ||
                   data.tracks.age_start_player == 1);
  SPIEL_CHECK_GE(data.tracks.conflict_position, -9);
  SPIEL_CHECK_LE(data.tracks.conflict_position, 9);
  if (data.tracks.minerva_position) {
    SPIEL_CHECK_TRUE(data.has_pantheon());
    SPIEL_CHECK_GE(*data.tracks.minerva_position, -9);
    SPIEL_CHECK_LE(*data.tracks.minerva_position, 9);
    SPIEL_CHECK_NE(*data.tracks.minerva_position, data.tracks.conflict_position);
  }
  for (MilitaryTokenState token : data.tracks.military_tokens) {
    SPIEL_CHECK_GE(static_cast<int>(token), 0);
    SPIEL_CHECK_LT(static_cast<int>(token),
                   static_cast<int>(MilitaryTokenState::kCount));
  }
  bool setup_counter_gap = false;
  std::size_t setup_invocations = 0;
  for (std::size_t scope = 0; scope < kSetupChanceScopeCount; ++scope) {
    const std::uint32_t count = data.chance_invocation_counters[scope];
    SPIEL_CHECK_LE(count, 1);
    if (count == 0) {
      setup_counter_gap = true;
    } else {
      SPIEL_CHECK_TRUE(!setup_counter_gap);
      ++setup_invocations;
    }
  }
  if (data.pending_shuffle) {
    const PendingShuffle& pending = *data.pending_shuffle;
    SPIEL_CHECK_TRUE(ValidScope(pending.scope));
    const std::size_t scope_index = static_cast<std::size_t>(pending.scope);
    const std::uint32_t invocation_count =
        data.chance_invocation_counters[scope_index];
    SPIEL_CHECK_GT(invocation_count, 0);
    SPIEL_CHECK_EQ(pending.invocation_index, invocation_count - 1);
    CheckUniqueMaterials(pending.initial_candidates);
    CheckUniqueMaterials(pending.outcome);
    CheckUniqueMaterials(pending.remaining);
    SPIEL_CHECK_TRUE(std::is_sorted(pending.initial_candidates.begin(),
                                    pending.initial_candidates.end()));
    SPIEL_CHECK_TRUE(
        std::is_sorted(pending.remaining.begin(), pending.remaining.end()));
    std::vector<MaterialIndex> reconstructed = pending.outcome;
    Append(reconstructed, pending.remaining);
    std::sort(reconstructed.begin(), reconstructed.end());
    SPIEL_CHECK_EQ(reconstructed, pending.initial_candidates);
    SPIEL_CHECK_GE(pending.remaining.size(), 2);
    ValidateNode(pending.continuation);
    ValidateNodeSourceState(data, pending.continuation);
    ValidateTerminalForNode(pending.continuation,
                            pending.continuation_terminal);
    const MaterialKind expected_kind = ScopeMaterialKind(pending.scope);
    for (MaterialIndex material : pending.initial_candidates) {
      const auto ref = ToMaterialRef(material);
      SPIEL_CHECK_TRUE(ref.has_value());
      SPIEL_CHECK_TRUE(ref->kind == expected_kind);
    }
    if (scope_index < kSetupChanceScopeCount) {
      SPIEL_CHECK_EQ(pending.invocation_index, 0);
      SPIEL_CHECK_EQ(setup_invocations, scope_index + 1);
      SPIEL_CHECK_EQ(pending.owner, kInvalidPlayer);
      SPIEL_CHECK_TRUE((pending.continuation ==
                        NodeFrame{NodeKind::kSelectWonder, 0}));
      SPIEL_CHECK_EQ(pending.initial_candidates,
                     ExpectedSetupCandidates(data, pending.scope));
    } else {
      const std::size_t max_box_progress =
          EnabledMaterials(data, MaterialKind::kProgress).size() - 5;
      SPIEL_CHECK_LE(pending.initial_candidates.size(), max_box_progress);
      SPIEL_CHECK_TRUE(IsPlayer(pending.owner));
      SPIEL_CHECK_TRUE(pending.continuation.kind != NodeKind::kChance);
      SPIEL_CHECK_TRUE(pending.continuation.kind != NodeKind::kAwaitingSetup);
      if (pending.scope == ChanceScope::kGreatLibrarySelection) {
        SPIEL_CHECK_LE(pending.initial_candidates.size(), 3);
      }
      SPIEL_CHECK_EQ(pending.initial_candidates,
                     ExpectedRuntimePendingCandidates(data, pending));
    }
  } else if (setup_invocations > 0) {
    SPIEL_CHECK_EQ(setup_invocations, kSetupChanceScopeCount);
  }
  SPIEL_CHECK_EQ(data.current.kind == NodeKind::kChance,
                 data.pending_shuffle.has_value());
  ValidateTerminalForNode(data.current, data.terminal);
}

void ValidateTransitionData(const DuelStateData& data) {
#if !defined(NDEBUG) || defined(DUEL_ENABLE_INVARIANT_CHECKS)
  ValidateStateData(data);
#else
  static_cast<void>(data);
#endif
}

std::vector<ProjectedPlacement> ProjectPlacements(const DuelStateData& data,
                                                  Player player) {
  std::vector<ProjectedPlacement> projected;
  projected.reserve(data.materials.size());
  const std::uint8_t player_bit = KnownToPlayer(player);
  for (std::size_t index = 0; index < data.materials.size(); ++index) {
    const MaterialPlacement& placement = data.materials[index];
    MaterialFlags visible_flags = placement.flags & kPublicMaterialFlags;
    if ((placement.known_to & player_bit) != 0) {
      visible_flags |= placement.flags & ~kPublicMaterialFlags;
    }
    projected.push_back({
        static_cast<std::uint16_t>(
            (placement.known_to & player_bit) != 0 ? index + 1 : 0),
        placement.zone,
        placement.position,
        placement.owner,
        visible_flags,
    });
  }
  std::sort(projected.begin(), projected.end());
  return projected;
}

class StableHashOutput {
 public:
  void push_back(char value) {
    hash_ ^= static_cast<std::uint8_t>(value);
    hash_ *= 0x100000001B3ULL;
  }

  void append(const char* begin, const char* end) {
    for (const char* current = begin; current != end; ++current) {
      push_back(*current);
    }
  }

  StableHashOutput& operator+=(std::string_view value) {
    append(value.data(), value.data() + value.size());
    return *this;
  }

  std::uint64_t value() const { return hash_; }

 private:
  std::uint64_t hash_ = 0xCBF29CE484222325ULL;
};

template <typename Output>
void AppendInteger(Output& output, long long value) {
  std::array<char, 32> buffer;
  const auto [end, error] =
      std::to_chars(buffer.data(), buffer.data() + buffer.size(), value);
  SPIEL_CHECK_TRUE(error == std::errc{});
  output.append(buffer.data(), end);
}

template <typename Output, typename Range>
void AppendIntegerArray(Output& output, const Range& values) {
  output.push_back('[');
  bool first = true;
  for (const auto value : values) {
    if (!first) output.push_back(',');
    first = false;
    AppendInteger(output, static_cast<long long>(value));
  }
  output.push_back(']');
}

template <typename Output>
void AppendNode(Output& output, const NodeFrame& node) {
  output.push_back('[');
  AppendInteger(output, static_cast<int>(node.kind));
  output.push_back(',');
  AppendInteger(output, node.actor);
  output.push_back(',');
  AppendInteger(output, node.source);
  output.push_back(']');
}

template <typename Output>
void AppendEvent(Output& output, const VisibleEvent& event) {
  output.push_back('[');
  AppendInteger(output, static_cast<int>(event.kind));
  output.push_back(',');
  AppendInteger(output, event.actor);
  output.push_back(',');
  if (event.action == kInvalidAction) {
    output += "null";
  } else {
    const std::optional<PlayerActionDescriptor> action =
        DecodePlayerAction(event.action);
    SPIEL_CHECK_TRUE(action.has_value());
    output.push_back('[');
    AppendInteger(output, action->kind);
    output.push_back(',');
    AppendInteger(output, action->argument_count);
    for (std::int16_t argument : action->arguments) {
      output.push_back(',');
      AppendInteger(output, argument);
    }
    output.push_back(']');
  }
  output.push_back(',');
  AppendInteger(output, event.material == kNoMaterialIndex
                            ? 0
                            : static_cast<int>(event.material) + 1);
  output.push_back(',');
  if (event.kind == VisibleEventKind::kMaterialDiscovered ||
      (event.kind == VisibleEventKind::kPrivateActionOccurred &&
       event.zone != Zone::kBox)) {
    output.push_back('[');
    AppendInteger(output, static_cast<int>(event.zone));
    output.push_back(',');
    AppendInteger(output, event.position);
    output.push_back(',');
    AppendInteger(output, event.owner);
    output.push_back(',');
    AppendInteger(output, event.flags);
    output.push_back(']');
  } else {
    output += "null";
  }
  output.push_back(']');
}

template <typename Output>
void AppendRefereePlayers(Output& output,
                          const DuelStateData& data) {
  output.push_back('[');
  for (Player player = 0; player < 2; ++player) {
    if (player != 0) output.push_back(',');
    const std::array<int, 10> score_categories =
        rules::ScoreCategories(data, player);
    output += "{\"produced_resources\":";
    AppendIntegerArray(output, rules::ProducedResources(data, player));
    output += ",\"science_symbols\":";
    AppendInteger(
        output, rules::DistinctScientificSymbols(data, player));
    output += ",\"score_categories\":";
    AppendIntegerArray(output, score_categories);
    output += ",\"score_total\":";
    AppendInteger(
        output,
        std::accumulate(score_categories.begin(), score_categories.end(), 0));
    output.push_back('}');
  }
  output.push_back(']');
}

template <typename Output>
void AppendPlayerView(Output& output, const DuelStateData& data,
                      Player player) {
  output += "{\"current\":";
  AppendNode(output, data.current);
  output += ",\"expansion_mask\":";
  AppendInteger(output, data.expansion_mask);
  output += ",\"materials\":[";
  const std::vector<ProjectedPlacement> materials =
      ProjectPlacements(data, player);
  for (std::size_t index = 0; index < materials.size(); ++index) {
    if (index != 0) output.push_back(',');
    const ProjectedPlacement& placement = materials[index];
    output.push_back('[');
    AppendInteger(output, placement.material);
    output.push_back(',');
    AppendInteger(output, static_cast<int>(placement.zone));
    output.push_back(',');
    AppendInteger(output, placement.position);
    output.push_back(',');
    AppendInteger(output, placement.owner);
    output.push_back(',');
    AppendInteger(output, placement.flags);
    output.push_back(']');
  }
  output += "],\"may_trigger_prepared_conspiracy\":";
  AppendInteger(output, data.may_trigger_prepared_conspiracy ? 1 : 0);
  output += ",\"pending\":[";
  for (std::size_t index = 0; index < data.pending.size(); ++index) {
    if (index != 0) output.push_back(',');
    AppendNode(output, data.pending[index]);
  }
  output += "],\"pending_opponent_building_type\":";
  AppendInteger(output,
                static_cast<int>(data.pending_opponent_building_type));
  output += ",\"pending_turn\":";
  if (data.pending_turn) {
    output.push_back('[');
    AppendInteger(output, data.pending_turn->actor);
    output.push_back(',');
    AppendInteger(output, data.pending_turn->extra_turn ? 1 : 0);
    output.push_back(']');
  } else {
    output += "null";
  }
  output += ",\"player\":";
  AppendInteger(output, player);
  output += ",\"players\":[[";
  AppendInteger(output, data.players[0].coins);
  output.push_back(',');
  AppendInteger(output, data.players[0].astarte_coins);
  output += "],[";
  AppendInteger(output, data.players[1].coins);
  output.push_back(',');
  AppendInteger(output, data.players[1].astarte_coins);
  output += "]],\"referee_players\":";
  AppendRefereePlayers(output, data);
  output += ",\"schema\":";
  AppendInteger(output, kStateFormatVersion);
  output += ",\"schema_hash\":\"";
  output += kObservationSchemaSha256;
  output += "\",\"senate\":[";
  AppendIntegerArray(output, data.senate_influence[0]);
  output.push_back(',');
  AppendIntegerArray(output, data.senate_influence[1]);
  output += "],\"senate_reserve\":";
  AppendIntegerArray(output, data.senate_reserve);
  output += ",\"terminal\":[";
  AppendInteger(output, static_cast<int>(data.terminal.reason));
  output.push_back(',');
  AppendInteger(output, data.terminal.winner);
  output += "],\"tracks\":[";
  AppendInteger(output, data.tracks.age);
  output.push_back(',');
  AppendInteger(output, data.tracks.game_start_player);
  output.push_back(',');
  AppendInteger(output, data.tracks.age_start_player);
  output.push_back(',');
  AppendInteger(output, data.tracks.conflict_position);
  output.push_back(',');
  if (data.tracks.minerva_position) {
    AppendInteger(output, *data.tracks.minerva_position);
  } else {
    output += "null";
  }
  output.push_back(',');
  output.push_back('[');
  for (std::size_t index = 0;
       index < data.tracks.military_tokens.size(); ++index) {
    if (index != 0) output.push_back(',');
    AppendInteger(
        output, static_cast<int>(data.tracks.military_tokens[index]));
  }
  output += "]]}";
}

template <typename Output>
void AppendInformationState(Output& output, const DuelStateData& data,
                            Player player) {
  output += "{\"history\":[";
  for (std::size_t index = 0;
       index < data.visible_history[player].size(); ++index) {
    if (index != 0) output.push_back(',');
    AppendEvent(output, data.visible_history[player][index]);
  }
  output += "],\"observation\":";
  AppendPlayerView(output, data, player);
  output += ",\"player\":";
  AppendInteger(output, player);
  output += ",\"schema\":";
  AppendInteger(output, kStateFormatVersion);
  output += ",\"schema_hash\":\"";
  output += kObservationSchemaSha256;
  output += "\"}";
}

std::string CanonicalInformationStateString(
    const DuelStateData& data, Player player) {
  std::string output;
  output.reserve(16384);
  AppendInformationState(output, data, player);
  return output;
}

std::uint64_t CanonicalInformationStateHash(
    const DuelStateData& data, Player player) {
  StableHashOutput output;
  AppendInformationState(output, data, player);
  return output.value();
}

}

const std::array<ChanceScopeDefinition, kChanceScopeCount>&
ChanceScopeRegistry() {
  return kChanceScopes;
}

std::string_view ChanceScopeRegistryCanonicalBytes() {
  static const std::string canonical = [] {
    std::string bytes =
        "version=" + std::to_string(kChanceScopeRegistryVersion) + "\n";
    for (std::size_t index = 0; index < kChanceScopes.size(); ++index) {
      const ChanceScopeDefinition& entry = kChanceScopes[index];
      bytes += std::to_string(index);
      bytes += "|";
      bytes += entry.deck;
      bytes += "|";
      bytes += entry.location;
      bytes += "|";
      bytes += entry.reason;
      bytes += "\n";
    }
    return bytes;
  }();
  return canonical;
}


std::uint64_t KnowledgeHash(const DuelState& state, Player viewer) {
  CheckPlayer(viewer);
  if (!state.knowledge_hash_cache_valid_.test(viewer)) {
    state.knowledge_hash_cache_[viewer] =
        state.InformationStateCanonicalHash(viewer);
    state.knowledge_hash_cache_valid_.set(viewer);
  }
  return state.knowledge_hash_cache_[viewer];
}

DuelState::DuelState(std::uint8_t expansion_mask)
    : DuelState(nullptr, false, expansion_mask) {}

DuelState::DuelState(DuelStateData data, bool validate)
    : State(nullptr), data_(std::move(data)) {
  if (validate) ValidateData(data_);
}

void DuelState::ResetToInitial() {
  ResetToInitial(data_.expansion_mask);
}

void DuelState::ResetToInitial(std::uint8_t expansion_mask) {
  const bool record_visible = record_visible_history_;
  const bool record_hist = record_history_;
  *this = DuelState(game_, chance_ledger_enabled_, expansion_mask);
  record_visible_history_ = record_visible;
  record_history_ = record_hist;
}

std::uint64_t DuelState::InformationStateCanonicalHash(Player player) const {
  CheckPlayer(player);
  return CanonicalInformationStateHash(data_, player);
}

DuelState::DuelState(std::shared_ptr<const Game> game,
                     std::uint8_t expansion_mask)
    : DuelState(std::move(game), false, expansion_mask) {}

DuelState::DuelState(std::shared_ptr<const Game> game,
                     bool enable_chance_ledger,
                     std::uint8_t expansion_mask)
    : State(std::move(game)), chance_ledger_enabled_(enable_chance_ledger) {
  SPIEL_CHECK_LE(expansion_mask, kExpBoth);
  data_.expansion_mask = expansion_mask;
  for (MaterialIndex material = 0; material < data_.materials.size();
       ++material) {
    if (!IsMaterialEnabled(data_, material)) {
      data_.materials[material] = {Zone::kExcluded, 0, -1, kKnownToBoth, 0};
    }
  }
  data_.players[0].coins = 7;
  data_.players[1].coins = 7;
  data_.senate_reserve = data_.has_agora()
                             ? std::array<std::uint8_t, 2>{12, 12}
                             : std::array<std::uint8_t, 2>{0, 0};
  data_.tracks.game_start_player = 0;
  data_.tracks.age_start_player = 0;
  data_.terminal = {TerminalReason::kNone, kInvalidPlayer};
  StartShuffle(
      ChanceScope::kSetupWonderInitialPool,
      ExpectedSetupCandidates(data_, ChanceScope::kSetupWonderInitialPool),
      {NodeKind::kSelectWonder, 0},
      {TerminalReason::kNone, kInvalidPlayer});
  ValidateData(data_);
}

DuelState::DuelState(std::shared_ptr<const Game> game, DuelStateData data,
                     std::vector<State::PlayerAction> history,
                     int move_number, bool enable_chance_ledger,
                     std::vector<ChanceInvocation> chance_ledger)
    : State(std::move(game)),
      data_(std::move(data)),
      chance_ledger_enabled_(enable_chance_ledger),
      chance_ledger_(std::move(chance_ledger)) {
  ValidateData(data_);
  SPIEL_CHECK_EQ(move_number, history.size());
  SPIEL_CHECK_LE(move_number, kMaxGameLength + kMaxChanceNodesInHistory);
  SPIEL_CHECK_LE(history.size(), static_cast<std::size_t>(kMaxGameLength + kMaxChanceNodesInHistory));
  std::size_t chance_actions = 0;
  for (const State::PlayerAction& entry : history) {
    if (entry.player == kChancePlayerId) {
      SPIEL_CHECK_GE(entry.action, 0);
      SPIEL_CHECK_LT(entry.action, kMaxChanceOutcomes);
      ++chance_actions;
    } else {
      SPIEL_CHECK_TRUE(IsPlayer(entry.player));
      SPIEL_CHECK_TRUE(DecodePlayerAction(entry.action).has_value());
    }
  }
  if (chance_actions > 0) {
    std::uint64_t invocations = 0;
    for (std::uint32_t count : data_.chance_invocation_counters) {
      invocations += count;
    }
    SPIEL_CHECK_GT(invocations, 0);
  }
  history_ = std::move(history);
  move_number_ = move_number;
}

void DuelState::ValidateData(const DuelStateData& data) {
  ValidateStateData(data);
}

void DuelState::StartShuffle(ChanceScope scope,
                             std::vector<MaterialIndex> candidates,
                             NodeFrame continuation,
                             TerminalResult continuation_terminal,
                             Player owner) {
  SPIEL_CHECK_TRUE(ValidScope(scope));
  SPIEL_CHECK_TRUE(!data_.pending_shuffle.has_value());
  CheckUniqueMaterials(candidates);
  std::sort(candidates.begin(), candidates.end());
  const std::size_t scope_index = static_cast<std::size_t>(scope);
  if (scope_index < kSetupChanceScopeCount) {
    SPIEL_CHECK_EQ(owner, kInvalidPlayer);
    SPIEL_CHECK_TRUE((continuation ==
                      NodeFrame{NodeKind::kSelectWonder, 0}));
  } else {
    SPIEL_CHECK_TRUE(IsPlayer(owner));
    SPIEL_CHECK_TRUE(continuation.kind != NodeKind::kChance);
    SPIEL_CHECK_TRUE(continuation.kind != NodeKind::kAwaitingSetup);
  }
  ValidateTerminalForNode(continuation, continuation_terminal);
  SPIEL_CHECK_LT(data_.chance_invocation_counters[scope_index],
                 std::numeric_limits<std::uint32_t>::max());
  if (scope_index < kSetupChanceScopeCount) {
    SPIEL_CHECK_EQ(candidates, ExpectedSetupCandidates(data_, scope));
  } else if (scope == ChanceScope::kGreatLibraryBox ||
             scope == ChanceScope::kEnkiBox ||
             scope == ChanceScope::kObscurantismSelection ||
             scope == ChanceScope::kEspionageSelection) {
    SPIEL_CHECK_EQ(candidates, ProgressBoxCandidates(data_));
  }
  if (scope == ChanceScope::kObscurantismSelection ||
      scope == ChanceScope::kEspionageSelection) {
    const int position_floor =
        scope == ChanceScope::kObscurantismSelection ? 2900 : 3000;
    PlaceOrder(data_, candidates, Zone::kSelection,
               static_cast<int>(position_floor + candidates.size()),
               KnownToPlayer(owner));
  }
  const std::uint32_t invocation_index =
      data_.chance_invocation_counters[scope_index]++;
  PendingShuffle pending{scope,
                         invocation_index,
                         candidates,
                         {},
                         candidates,
                         continuation,
                         continuation_terminal,
                         owner};
  if (pending.remaining.size() <= 1) {
    pending.outcome = pending.remaining;
    pending.remaining.clear();
    FinishShuffle(std::move(pending));
    return;
  }
  data_.pending_shuffle = std::move(pending);
  data_.current = {NodeKind::kChance, kChancePlayerId};
  data_.terminal = {TerminalReason::kNone, kInvalidPlayer};
}

void DuelState::FinishShuffle(PendingShuffle completed) {
  if (chance_ledger_enabled_) {
    chance_ledger_.push_back(
        {completed.scope, completed.invocation_index,
         completed.initial_candidates, completed.outcome,
         completed.initial_candidates.size() > 1, true});
  }
  if (static_cast<std::size_t>(completed.scope) < kSetupChanceScopeCount) {
    FinishSetupShuffle(completed);
    return;
  }
  const auto place_private = [&](int base) {
    for (std::size_t index = 0; index < completed.outcome.size(); ++index) {
      data_.materials[completed.outcome[index]] = {
          Zone::kSelection,
          static_cast<std::int16_t>(base + completed.outcome.size() - index),
          -1, KnownToPlayer(completed.owner), 0};
    }
  };
  switch (completed.scope) {
    case ChanceScope::kGreatLibraryBox: {
      const std::size_t count =
          std::min<std::size_t>(3, completed.outcome.size());
      const std::vector<MaterialIndex> selected =
          Prefix(completed.outcome, count);
      for (MaterialIndex material : completed.outcome) {
        data_.materials[material] = {Zone::kBox, 0, -1, kKnownToNone, 0};
      }
      PlaceOrder(data_, selected, Zone::kSelection,
                 static_cast<int>(2700 + selected.size()),
                 KnownToPlayer(completed.owner));
      StartShuffle(ChanceScope::kGreatLibrarySelection, selected,
                   completed.continuation, completed.continuation_terminal,
                   completed.owner);
      return;
    }
    case ChanceScope::kGreatLibrarySelection:
      place_private(2600);
      for (MaterialIndex material : completed.outcome) {
        AppendPrivateDiscovery(data_, completed.owner, material);
      }
      if (completed.outcome.empty() &&
          completed.continuation.kind ==
              NodeKind::kChooseProgressTokenFromBox) {
        ContinuePending(data_);
        return;
      }
      break;
    case ChanceScope::kEnkiBox: {
      const std::size_t count =
          std::min<std::size_t>(2, completed.outcome.size());
      const std::vector<MaterialIndex> selected =
          Prefix(completed.outcome, count);
      for (MaterialIndex material : completed.outcome) {
        const std::uint8_t known_to = data_.materials[material].known_to;
        data_.materials[material] = {Zone::kBox, 0, -1, known_to, 0};
      }
      PlaceOrder(data_, selected, Zone::kSelection,
                 static_cast<int>(2800 + selected.size()), kKnownToBoth,
                 static_cast<MaterialFlags>(MaterialFlag::kFaceUp));
      for (MaterialIndex material : selected) {
        AppendDiscovery(data_, completed.owner, material);
      }
      break;
    }
    case ChanceScope::kObscurantismSelection:
      place_private(2900);
      for (MaterialIndex material : completed.outcome) {
        AppendPrivateDiscovery(data_, completed.owner, material);
      }
      break;
    case ChanceScope::kEspionageSelection:
      place_private(3000);
      for (MaterialIndex material : completed.outcome) {
        AppendPrivateDiscovery(data_, completed.owner, material);
      }
      break;
    default:
      SpielFatalError("Invalid runtime chance scope");
  }
  data_.current = completed.continuation;
  data_.terminal = completed.continuation_terminal;
}

void DuelState::FinishSetupShuffle(const PendingShuffle& completed) {
  const NodeFrame continuation{NodeKind::kSelectWonder, 0};
  const TerminalResult terminal{TerminalReason::kNone, kInvalidPlayer};
  const auto next = [&](ChanceScope scope) {
    StartShuffle(scope, ExpectedSetupCandidates(data_, scope), continuation,
                 terminal, kInvalidPlayer);
  };
  switch (completed.scope) {
    case ChanceScope::kSetupWonderInitialPool:
      PlaceOrder(data_, completed.outcome, Zone::kDeck,
                 static_cast<int>(completed.outcome.size()));
      next(ChanceScope::kSetupWonderSelectedPool);
      return;
    case ChanceScope::kSetupWonderSelectedPool: {
      const auto first = Prefix(completed.outcome, 4);
      const auto second = Suffix(completed.outcome, 4);
      for (MaterialIndex wonder :
           EnabledMaterials(data_, MaterialKind::kWonder)) {
        data_.materials[wonder] = {Zone::kBox, 0, -1, kKnownToNone, 0};
      }
      PlaceOrder(data_, first, Zone::kDeck, 4);
      PlaceOrder(data_, second, Zone::kSelection, 8);
      next(ChanceScope::kSetupWonderRound1);
      return;
    }
    case ChanceScope::kSetupWonderRound1:
      PlaceOrder(data_, completed.outcome, Zone::kSelection, 4,
                 kKnownToBoth,
                 static_cast<MaterialFlags>(MaterialFlag::kFaceUp));
      next(ChanceScope::kSetupWonderRound2);
      return;
    case ChanceScope::kSetupWonderRound2:
      PlaceOrder(data_, completed.outcome, Zone::kSelection, 8);
      next(ChanceScope::kSetupSenatorDeck);
      return;
    case ChanceScope::kSetupSenatorDeck:
      if (data_.has_agora()) {
        PlaceOrder(data_, completed.outcome, Zone::kDeck, 13);
      }
      next(ChanceScope::kSetupAge1Base);
      return;
    case ChanceScope::kSetupAge1Base: {
      for (MaterialIndex material : Prefix(completed.outcome, 3)) {
        data_.materials[material] = {Zone::kBox, 0, -1, kKnownToNone, 0};
      }
      if (data_.has_agora()) {
        PlaceOrder(data_, Suffix(completed.outcome, 3), Zone::kDeck, 20);
      } else {
        PlaceDraft(data_, 1, Suffix(completed.outcome, 3));
      }
      next(ChanceScope::kSetupAge1Senators);
      return;
    }
    case ChanceScope::kSetupAge1Senators:
      if (data_.has_agora()) PlaceDraft(data_, 1, completed.outcome);
      next(ChanceScope::kSetupAge2Base);
      return;
    case ChanceScope::kSetupAge2Base: {
      for (MaterialIndex material : Prefix(completed.outcome, 3)) {
        data_.materials[material] = {Zone::kBox, 0, -1, kKnownToNone, 0};
      }
      if (data_.has_agora()) {
        PlaceOrder(data_, Suffix(completed.outcome, 3), Zone::kDeck, 20);
      } else {
        PlaceDraft(data_, 2, Suffix(completed.outcome, 3));
      }
      next(ChanceScope::kSetupAge2Senators);
      return;
    }
    case ChanceScope::kSetupAge2Senators:
      if (data_.has_agora()) PlaceDraft(data_, 2, completed.outcome);
      next(ChanceScope::kSetupAge3Base);
      return;
    case ChanceScope::kSetupAge3Base: {
      for (MaterialIndex material : Prefix(completed.outcome, 3)) {
        data_.materials[material] = {Zone::kBox, 0, -1, kKnownToNone, 0};
      }
      const auto remaining = Suffix(completed.outcome, 3);
      PlaceOrder(data_, remaining, Zone::kDeck, 17);
      next(ChanceScope::kSetupGrandTemples);
      return;
    }
    case ChanceScope::kSetupGrandTemples: {
      const auto selected = Prefix(completed.outcome, 3);
      for (MaterialIndex material : completed.outcome) {
        data_.materials[material] = {Zone::kBox, 0, -1, kKnownToNone, 0};
      }
      PlaceOrder(data_, selected, Zone::kDeck, 20);
      next(ChanceScope::kSetupAge3GrandTemples);
      return;
    }
    case ChanceScope::kSetupAge3GrandTemples: {
      if (data_.has_agora()) {
        PlaceOrder(data_, completed.outcome, Zone::kDeck, 20);
      } else {
        PlaceDraft(data_, 3, completed.outcome);
      }
      next(ChanceScope::kSetupAge3Senators);
      return;
    }
    case ChanceScope::kSetupAge3Senators:
      if (data_.has_agora()) PlaceDraft(data_, 3, completed.outcome);
      next(ChanceScope::kSetupProgressInitialPool);
      return;
    case ChanceScope::kSetupProgressInitialPool: {
      const auto selected = Prefix(completed.outcome, 5);
      for (MaterialIndex material : completed.outcome) {
        data_.materials[material] = {Zone::kBox, 0, -1, kKnownToNone, 0};
      }
      PlaceOrder(data_, selected, Zone::kDeck, 5);
      next(ChanceScope::kSetupProgressBoard);
      return;
    }
    case ChanceScope::kSetupProgressBoard:
      PlaceOrder(data_, completed.outcome, Zone::kBoard, 4, kKnownToBoth,
                 static_cast<MaterialFlags>(MaterialFlag::kFaceUp));
      next(ChanceScope::kSetupMythologyDeck1);
      return;
    case ChanceScope::kSetupMythologyDeck1:
    case ChanceScope::kSetupMythologyDeck2:
    case ChanceScope::kSetupMythologyDeck3:
    case ChanceScope::kSetupMythologyDeck4:
    case ChanceScope::kSetupMythologyDeck5: {
      const int type = static_cast<int>(completed.scope) -
                           static_cast<int>(ChanceScope::kSetupMythologyDeck1) +
                       1;
      if (data_.has_pantheon()) {
        PlaceOrder(data_, completed.outcome, Zone::kDeck, type * 10 + 3);
      }
      if (type < 5) {
        next(static_cast<ChanceScope>(
            static_cast<int>(ChanceScope::kSetupMythologyDeck1) + type));
      } else {
        if (data_.has_pantheon()) {
          const auto gate = ToMaterialIndex({MaterialKind::kDivinity, 16});
          SPIEL_CHECK_TRUE(gate.has_value());
          data_.materials[*gate] = {Zone::kDeck, 61, -1, kKnownToNone, 0};
        }
        next(ChanceScope::kSetupMythologyTokenInitialPool);
      }
      return;
    }
    case ChanceScope::kSetupMythologyTokenInitialPool: {
      if (data_.has_pantheon()) {
        const auto selected = Prefix(completed.outcome, 5);
        for (MaterialIndex material : completed.outcome) {
          data_.materials[material] = {Zone::kBox, 0, -1, kKnownToNone, 0};
        }
        PlaceOrder(data_, selected, Zone::kDeck, 5);
      }
      next(ChanceScope::kSetupMythologyTokenBoard);
      return;
    }
    case ChanceScope::kSetupMythologyTokenBoard: {
      if (data_.has_pantheon()) {
        constexpr std::array<int, 5> kAgoraPositions{{17, 14, 12, 6, 4}};
        constexpr std::array<int, 5> kBasePositions{{13, 11, 9, 4, 2}};
        const auto& positions =
            data_.has_agora() ? kAgoraPositions : kBasePositions;
        for (std::size_t index = 0; index < completed.outcome.size(); ++index) {
          data_.materials[completed.outcome[index]] = {
              Zone::kBoard, static_cast<std::int16_t>(positions[index]), -1,
              kKnownToBoth,
              static_cast<MaterialFlags>(MaterialFlag::kFaceUp)};
        }
      }
      next(ChanceScope::kSetupOfferingTokenBoard);
      return;
    }
    case ChanceScope::kSetupOfferingTokenBoard: {
      if (data_.has_pantheon()) {
        constexpr std::array<int, 3> kAgoraPositions{{12, 9, 7}};
        constexpr std::array<int, 3> kBasePositions{{10, 8, 6}};
        const auto& positions =
            data_.has_agora() ? kAgoraPositions : kBasePositions;
        for (std::size_t index = 0; index < completed.outcome.size(); ++index) {
          data_.materials[completed.outcome[index]] = {
              Zone::kBoard, static_cast<std::int16_t>(positions[index]), -1,
              kKnownToNone, 0};
        }
      }
      next(ChanceScope::kSetupDecreeInitialPool);
      return;
    }
    case ChanceScope::kSetupDecreeInitialPool: {
      if (data_.has_agora()) {
        const auto selected = Prefix(completed.outcome, 6);
        for (MaterialIndex material : completed.outcome) {
          data_.materials[material] = {Zone::kBox, 0, -1, kKnownToNone, 0};
        }
        PlaceOrder(data_, selected, Zone::kDeck, 6);
      }
      next(ChanceScope::kSetupDecreeBoard);
      return;
    }
    case ChanceScope::kSetupDecreeBoard: {
      if (data_.has_agora()) {
        constexpr std::array<int, 6> positions{{61, 51, 41, 31, 21, 11}};
        for (std::size_t index = 0; index < completed.outcome.size(); ++index) {
          const bool face_up = positions[index] == 11 ||
                               positions[index] == 31 ||
                               positions[index] == 51;
          data_.materials[completed.outcome[index]] = {
              Zone::kBoard, static_cast<std::int16_t>(positions[index]), -1,
              face_up ? kKnownToBoth : kKnownToNone,
              face_up ? static_cast<MaterialFlags>(MaterialFlag::kFaceUp)
                      : static_cast<MaterialFlags>(0)};
        }
      }
      next(ChanceScope::kSetupConspiracyDeck);
      return;
    }
    case ChanceScope::kSetupConspiracyDeck:
      if (data_.has_agora()) {
        PlaceOrder(data_, completed.outcome, Zone::kDeck, 16);
      }
      AppendInitialPublicDiscoveries(data_);
      if (data_.expansion_mask != kExpNone) {
        RevealOddRows(data_, 1);
      }
      data_.current = continuation;
      data_.terminal = terminal;
      return;
    default:
      SpielFatalError("Invalid setup chance scope");
  }
}

Player DuelState::CurrentPlayer() const {
  return IsTerminal() ? kTerminalPlayerId : data_.current.actor;
}

std::vector<Action> DuelState::LegalActions() const {
  if (legal_action_cache_valid_) return legal_actions_cache_;
  std::vector<Action> actions = ComputeLegalActions();
  legal_action_cache_.reset();
  for (Action action : actions) {
    SPIEL_CHECK_GE(action, 0);
    SPIEL_CHECK_LT(action, kNumDistinctActions);
    legal_action_cache_.set(action);
  }
  legal_actions_cache_ = actions;
  legal_action_cache_valid_ = true;
  return actions;
}

std::vector<Action> DuelState::ComputeLegalActions() const {
  if (data_.current.kind == NodeKind::kChance && data_.pending_shuffle) {
    std::vector<Action> actions(data_.pending_shuffle->remaining.size());
    for (std::size_t slot = 0; slot < actions.size(); ++slot) {
      actions[slot] = static_cast<Action>(slot);
    }
    return actions;
  }
  if (data_.current.kind == NodeKind::kChoosePaymentPlan) {
    std::vector<Action> actions;
    for (const rules::PaymentPlan& plan : PendingPaymentPlans(data_)) {
      SPIEL_CHECK_TRUE(plan.ignored_cost != generated::Resource::kCount);
      actions.push_back(PaymentAction(plan.ignored_cost));
    }
    std::sort(actions.begin(), actions.end());
    actions.erase(std::unique(actions.begin(), actions.end()), actions.end());
    return actions;
  }
  if (data_.current.kind == NodeKind::kSelectWonder) {
    std::vector<Action> actions;
    for (MaterialIndex material : Materials(MaterialKind::kWonder)) {
      const MaterialPlacement& placement = data_.materials[material];
      if (placement.zone == Zone::kSelection &&
          placement.known_to == kKnownToBoth) {
        actions.push_back(SelectWonderAction(material));
      }
    }
    std::sort(actions.begin(), actions.end());
    return actions;
  }
  if (data_.current.kind == NodeKind::kChooseProgressToken) {
    std::vector<Action> actions;
    for (std::int16_t id = 1;
         id <= static_cast<std::int16_t>(generated::kProgressTokens.size());
         ++id) {
      const MaterialPlacement& placement =
          data_.materials[Material(MaterialKind::kProgress, id)];
      if (placement.zone == Zone::kBoard &&
          placement.known_to == kKnownToBoth &&
          HasFlag(placement, MaterialFlag::kFaceUp)) {
        actions.push_back(EncodePlayerAction(
            generated::ActionKind::kChooseProgressToken, {id}));
      }
    }
    std::sort(actions.begin(), actions.end());
    return actions;
  }
  if (data_.current.kind == NodeKind::kChooseDiscardedBuilding) {
    std::vector<Action> actions;
    for (MaterialIndex material : DiscardedBuildingCandidates(data_)) {
      const auto ref = ToMaterialRef(material);
      SPIEL_CHECK_TRUE(ref.has_value());
      actions.push_back(EncodePlayerAction(
          generated::ActionKind::kChooseDiscardedBuilding, {ref->id}));
    }
    std::sort(actions.begin(), actions.end());
    return actions;
  }
  if (data_.current.kind == NodeKind::kChooseProgressTokenFromBox) {
    std::vector<Action> actions;
    const Player player = data_.current.actor;
    std::vector<MaterialIndex> candidates =
        EspionageSelectionCandidates(data_, player);
    if (candidates.empty()) {
      candidates = GreatLibrarySelectionCandidates(data_, player);
    }
    for (MaterialIndex material : candidates) {
      const auto ref = ToMaterialRef(material);
      SPIEL_CHECK_TRUE(ref.has_value());
      actions.push_back(EncodePlayerAction(
          generated::ActionKind::kChooseProgressTokenFromBox, {ref->id}));
    }
    std::sort(actions.begin(), actions.end());
    return actions;
  }
  if (data_.current.kind == NodeKind::kChooseAndPlaceDivinity) {
    std::vector<Action> actions;
    std::array<bool, 7> occupied{};
    for (MaterialIndex material : Materials(MaterialKind::kDivinity)) {
      const MaterialPlacement& placement = data_.materials[material];
      if (placement.zone == Zone::kPantheon && placement.position >= 1 &&
          placement.position <= 6) {
        occupied[placement.position] = true;
      }
    }
    for (MaterialIndex material :
         MythologySelectionCandidates(data_, data_.current.actor)) {
      const auto ref = ToMaterialRef(material);
      SPIEL_CHECK_TRUE(ref.has_value());
      for (int space = 1; space <= 6; ++space) {
        if (occupied[space]) continue;
        actions.push_back(EncodePlayerAction(
            generated::ActionKind::kChooseAndPlaceDivinity,
            {ref->id, static_cast<std::int16_t>(space)}));
      }
    }
    std::sort(actions.begin(), actions.end());
    return actions;
  }
  if (data_.current.kind == NodeKind::kChooseOpponentBuilding) {
    std::vector<Action> actions;
    for (MaterialIndex material : OpponentBuildingCandidates(
             data_, data_.current.actor,
             data_.pending_opponent_building_type)) {
      const auto ref = ToMaterialRef(material);
      SPIEL_CHECK_TRUE(ref.has_value());
      actions.push_back(EncodePlayerAction(
          generated::ActionKind::kChooseOpponentBuilding, {ref->id}));
    }
    std::sort(actions.begin(), actions.end());
    return actions;
  }
  if (data_.current.kind == NodeKind::kChooseConspiracy) {
    std::vector<Action> actions;
    for (MaterialIndex material :
         CuriaSelectionCandidates(data_, data_.current.actor)) {
      const auto ref = ToMaterialRef(material);
      SPIEL_CHECK_TRUE(ref.has_value());
      actions.push_back(EncodePlayerAction(
          generated::ActionKind::kChooseConspiracy, {ref->id}));
    }
    std::sort(actions.begin(), actions.end());
    return actions;
  }
  if (data_.current.kind == NodeKind::kChooseConspireRemnantPosition) {
    return {EncodePlayerAction(
                generated::ActionKind::kChooseConspireRemnantPosition, {0}),
            EncodePlayerAction(
                generated::ActionKind::kChooseConspireRemnantPosition, {1})};
  }
  if (data_.current.kind == NodeKind::kTriggerPreparedConspiracy ||
      data_.current.kind == NodeKind::kTriggerUnpreparedConspiracy) {
    std::vector<Action> actions{EncodePlayerAction(
        generated::ActionKind::kSkipTriggerUnpreparedConspiracy, {})};
    const std::vector<MaterialIndex> candidates =
        data_.current.kind == NodeKind::kTriggerPreparedConspiracy
            ? PreparedConspiracyCandidates(data_, data_.current.actor)
            : UnpreparedConspiracyCandidates(data_, data_.current.actor);
    for (MaterialIndex material : candidates) {
      const auto ref = ToMaterialRef(material);
      SPIEL_CHECK_TRUE(ref.has_value());
      actions.push_back(EncodePlayerAction(
          generated::ActionKind::kTriggerConspiracy, {ref->id}));
    }
    std::sort(actions.begin(), actions.end());
    return actions;
  }
  if (data_.current.kind == NodeKind::kChooseConspiratorAction) {
    std::vector<Action> actions{EncodePlayerAction(
        generated::ActionKind::kChooseConspiratorPlaceInfluence, {})};
    if (!OrderedPlacements(data_, MaterialKind::kConspiracy,
                           Zone::kDeck)
             .empty()) {
      actions.push_back(
          EncodePlayerAction(generated::ActionKind::kConspire, {}));
    }
    std::sort(actions.begin(), actions.end());
    return actions;
  }
  if (data_.current.kind == NodeKind::kSenateActionsLeft ||
      data_.current.kind == NodeKind::kSenateActionsCenter ||
      data_.current.kind == NodeKind::kSenateActionsRight) {
    std::vector<Action> actions{EncodePlayerAction(
        generated::ActionKind::kSkipMoveInfluence, {})};
    const Player actor = data_.current.actor;
    if (data_.senate_reserve[actor] > 0) {
      int first = 1;
      if (data_.current.kind == NodeKind::kSenateActionsCenter) first = 3;
      if (data_.current.kind == NodeKind::kSenateActionsRight) first = 5;
      for (int chamber = first; chamber <= first + 1; ++chamber) {
        actions.push_back(EncodePlayerAction(
            generated::ActionKind::kPlaceInfluence,
            {static_cast<std::int16_t>(chamber)}));
      }
    }
    for (int source = 1; source <= 6; ++source) {
      if (data_.senate_influence[actor][source - 1] == 0) continue;
      for (int destination : {source - 1, source + 1}) {
        if (destination < 1 || destination > 6) continue;
        actions.push_back(EncodePlayerAction(
            generated::ActionKind::kMoveInfluence,
            {static_cast<std::int16_t>(source),
             static_cast<std::int16_t>(destination)}));
      }
    }
    std::sort(actions.begin(), actions.end());
    return actions;
  }
  if (data_.current.kind == NodeKind::kPlaceInfluence ||
      data_.current.kind == NodeKind::kPlaceInfluenceForced) {
    std::vector<Action> actions;
    if (data_.current.kind == NodeKind::kPlaceInfluence) {
      actions.push_back(EncodePlayerAction(
          generated::ActionKind::kSkipMoveInfluence, {}));
    }
    if (data_.senate_reserve[data_.current.actor] > 0) {
      for (int chamber = 1; chamber <= 6; ++chamber) {
        actions.push_back(EncodePlayerAction(
            generated::ActionKind::kPlaceInfluence,
            {static_cast<std::int16_t>(chamber)}));
      }
    }
    std::sort(actions.begin(), actions.end());
    return actions;
  }
  if (data_.current.kind == NodeKind::kRemoveInfluence) {
    std::vector<Action> actions;
    const Player opponent = 1 - data_.current.actor;
    for (int chamber = 1; chamber <= 6; ++chamber) {
      if (data_.senate_influence[opponent][chamber - 1] == 0) continue;
      actions.push_back(EncodePlayerAction(
          generated::ActionKind::kRemoveInfluence,
          {static_cast<std::int16_t>(chamber)}));
    }
    return actions;
  }
  if (data_.current.kind == NodeKind::kMoveInfluence) {
    std::vector<Action> actions{EncodePlayerAction(
        generated::ActionKind::kSkipMoveInfluence, {})};
    const Player actor = data_.current.actor;
    for (int source = 1; source <= 6; ++source) {
      if (data_.senate_influence[actor][source - 1] == 0) continue;
      for (int destination : {source - 1, source + 1}) {
        if (destination < 1 || destination > 6) continue;
        actions.push_back(EncodePlayerAction(
            generated::ActionKind::kMoveInfluence,
            {static_cast<std::int16_t>(source),
             static_cast<std::int16_t>(destination)}));
      }
    }
    std::sort(actions.begin(), actions.end());
    return actions;
  }
  if (data_.current.kind == NodeKind::kLockProgressToken) {
    std::vector<Action> actions;
    for (MaterialIndex material :
         LockProgressCandidates(data_, data_.current.actor)) {
      const auto ref = ToMaterialRef(material);
      SPIEL_CHECK_TRUE(ref.has_value());
      actions.push_back(EncodePlayerAction(
          generated::ActionKind::kLockProgressToken, {ref->id}));
    }
    std::sort(actions.begin(), actions.end());
    return actions;
  }
  if (data_.current.kind == NodeKind::kConstructLastRowBuilding) {
    std::vector<Action> actions;
    for (MaterialIndex material : LastRowBuildingCandidates(data_)) {
      const auto ref = ToMaterialRef(material);
      SPIEL_CHECK_TRUE(ref.has_value());
      actions.push_back(EncodePlayerAction(
          generated::ActionKind::kConstructBuilding, {ref->id}));
    }
    std::sort(actions.begin(), actions.end());
    return actions;
  }
  if (data_.current.kind == NodeKind::kConstructBuildingFromBox) {
    std::vector<Action> actions;
    for (MaterialIndex material :
         TreasonBuildingCandidates(data_, data_.current.actor)) {
      const auto ref = ToMaterialRef(material);
      SPIEL_CHECK_TRUE(ref.has_value());
      actions.push_back(EncodePlayerAction(
          generated::ActionKind::kConstructBuildingFromBox, {ref->id}));
    }
    std::sort(actions.begin(), actions.end());
    return actions;
  }
  if (data_.current.kind == NodeKind::kDiscardAvailableCardRequired ||
      data_.current.kind == NodeKind::kDiscardAvailableCardOptional) {
    std::vector<Action> actions;
    if (data_.current.kind == NodeKind::kDiscardAvailableCardOptional) {
      actions.push_back(EncodePlayerAction(
          generated::ActionKind::kSkipDiscardAvailableCard, {}));
    }
    for (MaterialIndex material : ConspiracyDiscardCandidates(data_)) {
      const auto ref = ToMaterialRef(material);
      SPIEL_CHECK_TRUE(ref.has_value());
      actions.push_back(EncodePlayerAction(
          generated::ActionKind::kDiscardAvailableCard, {ref->id}));
    }
    std::sort(actions.begin(), actions.end());
    return actions;
  }
  if (data_.current.kind == NodeKind::kMoveDecree) {
    std::vector<Action> actions;
    for (const auto& [source, destination] : DecreeMoveCandidates(data_)) {
      actions.push_back(EncodePlayerAction(
          generated::ActionKind::kMoveDecree, {source, destination}));
    }
    std::sort(actions.begin(), actions.end());
    return actions;
  }
  if (data_.current.kind == NodeKind::kChooseDivinityDeck) {
    std::vector<Action> actions;
    for (int type = 1; type <= 5; ++type) {
      if (!DivinityDeckCandidates(data_, type).empty()) {
        actions.push_back(EncodePlayerAction(
            generated::ActionKind::kChooseDivinityDeck,
            {static_cast<std::int16_t>(type)}));
      }
    }
    return actions;
  }
  if (data_.current.kind == NodeKind::kChooseDivinityFromDeck) {
    std::vector<Action> actions;
    const std::vector<MaterialIndex> candidates =
        DivineTheaterCandidates(data_);
    for (MaterialIndex selected : candidates) {
      const auto selected_ref = ToMaterialRef(selected);
      SPIEL_CHECK_TRUE(selected_ref.has_value());
      if (candidates.size() < 3) {
        actions.push_back(EncodePlayerAction(
            generated::ActionKind::kChooseDivinityFromDeck,
            {selected_ref->id}));
        continue;
      }
      for (MaterialIndex top : candidates) {
        if (top == selected) continue;
        const auto top_ref = ToMaterialRef(top);
        SPIEL_CHECK_TRUE(top_ref.has_value());
        actions.push_back(EncodePlayerAction(
            generated::ActionKind::kChooseDivinityFromDeck,
            {selected_ref->id, top_ref->id}));
      }
    }
    std::sort(actions.begin(), actions.end());
    return actions;
  }
  if (data_.current.kind == NodeKind::kChooseEnkiProgressToken) {
    std::vector<Action> actions;
    for (MaterialIndex material : EnkiRewardCandidates(data_)) {
      const auto ref = ToMaterialRef(material);
      SPIEL_CHECK_TRUE(ref.has_value());
      actions.push_back(EncodePlayerAction(
          generated::ActionKind::kChooseEnkiProgressToken, {ref->id}));
    }
    std::sort(actions.begin(), actions.end());
    return actions;
  }
  if (data_.current.kind == NodeKind::kPlaceSnakeToken) {
    std::vector<Action> actions;
    for (MaterialIndex material :
         NisabaBuildingCandidates(data_, data_.current.actor)) {
      const auto ref = ToMaterialRef(material);
      SPIEL_CHECK_TRUE(ref.has_value());
      actions.push_back(EncodePlayerAction(
          generated::ActionKind::kPlaceSnakeToken, {ref->id}));
    }
    std::sort(actions.begin(), actions.end());
    return actions;
  }
  if (data_.current.kind == NodeKind::kTakeBuilding) {
    std::vector<Action> actions;
    for (MaterialIndex material :
         BaalBuildingCandidates(data_, data_.current.actor)) {
      const auto ref = ToMaterialRef(material);
      SPIEL_CHECK_TRUE(ref.has_value());
      actions.push_back(EncodePlayerAction(generated::ActionKind::kTakeBuilding,
                                           {ref->id}));
    }
    return actions;
  }
  if (data_.current.kind == NodeKind::kSwapBuilding) {
    std::vector<Action> actions;
    for (const auto& [opponent, owned] :
         SwapBuildingCandidates(data_, data_.current.actor)) {
      const auto opponent_ref = ToMaterialRef(opponent);
      const auto owned_ref = ToMaterialRef(owned);
      SPIEL_CHECK_TRUE(opponent_ref.has_value());
      SPIEL_CHECK_TRUE(owned_ref.has_value());
      actions.push_back(EncodePlayerAction(
          generated::ActionKind::kSwapBuilding,
          {opponent_ref->id, owned_ref->id}));
    }
    std::sort(actions.begin(), actions.end());
    return actions;
  }
  if (data_.current.kind == NodeKind::kDestroyConstructedWonder) {
    std::vector<Action> actions;
    for (MaterialIndex material : OpponentConstructedWonderCandidates(
             data_, data_.current.actor)) {
      const auto ref = ToMaterialRef(material);
      SPIEL_CHECK_TRUE(ref.has_value());
      actions.push_back(EncodePlayerAction(
          generated::ActionKind::kDestroyConstructedWonder, {ref->id}));
    }
    std::sort(actions.begin(), actions.end());
    return actions;
  }
  if (data_.current.kind == NodeKind::kDiscardAgeCard) {
    std::vector<Action> actions;
    for (const auto& [slot, material] : ZeusDraftCandidates(data_)) {
      static_cast<void>(material);
      actions.push_back(EncodePlayerAction(
          generated::ActionKind::kDiscardAgeCard,
          {static_cast<std::int16_t>(slot)}));
    }
    return actions;
  }
  if (data_.current.kind == NodeKind::kDeconstructWonder) {
    std::vector<Action> actions;
    for (MaterialIndex material : ConstructedWonderCandidates(data_)) {
      const auto ref = ToMaterialRef(material);
      SPIEL_CHECK_TRUE(ref.has_value());
      actions.push_back(EncodePlayerAction(
          generated::ActionKind::kDeconstructWonder, {ref->id}));
    }
    std::sort(actions.begin(), actions.end());
    return actions;
  }
  if (data_.current.kind ==
      NodeKind::kConstructWonderWithDiscardedBuilding) {
    std::vector<Action> actions;
    for (MaterialIndex building : DiscardedBuildingCandidates(data_)) {
      const auto building_ref = ToMaterialRef(building);
      SPIEL_CHECK_TRUE(building_ref.has_value());
      for (MaterialIndex wonder : UnconstructedWonderCandidates(
               data_, data_.current.actor)) {
        const auto wonder_ref = ToMaterialRef(wonder);
        SPIEL_CHECK_TRUE(wonder_ref.has_value());
        actions.push_back(EncodePlayerAction(
            generated::ActionKind::kConstructWonder,
            {building_ref->id, wonder_ref->id}));
      }
    }
    std::sort(actions.begin(), actions.end());
    return actions;
  }
  if (data_.current.kind == NodeKind::kTakeUnconstructedWonder) {
    std::vector<Action> actions;
    for (MaterialIndex material : UnconstructedWonderCandidates(
             data_, 1 - data_.current.actor)) {
      const auto ref = ToMaterialRef(material);
      SPIEL_CHECK_TRUE(ref.has_value());
      actions.push_back(EncodePlayerAction(
          generated::ActionKind::kTakeUnconstructedWonder, {ref->id}));
    }
    std::sort(actions.begin(), actions.end());
    return actions;
  }
  if (data_.current.kind == NodeKind::kPlaceMinervaToken) {
    std::vector<Action> actions;
    for (std::int16_t position = -9; position <= 9; ++position) {
      if (position == data_.tracks.conflict_position) continue;
      actions.push_back(EncodePlayerAction(
          generated::ActionKind::kPlaceMinervaToken, {position}));
    }
    return actions;
  }
  if (data_.current.kind == NodeKind::kDiscardMilitaryToken ||
      data_.current.kind == NodeKind::kApplyMilitaryToken) {
    std::vector<Action> actions;
    const generated::ActionKind kind =
        data_.current.kind == NodeKind::kDiscardMilitaryToken
            ? generated::ActionKind::kDiscardMilitaryToken
            : generated::ActionKind::kApplyMilitaryToken;
    for (std::int16_t token : AvailableMilitaryTokens(data_)) {
      actions.push_back(EncodePlayerAction(kind, {token}));
    }
    return actions;
  }
  if (data_.current.kind == NodeKind::kChooseDivinityFromTopCards) {
    std::vector<Action> actions;
    for (MaterialIndex material : GateCandidates(data_)) {
      const auto ref = ToMaterialRef(material);
      SPIEL_CHECK_TRUE(ref.has_value());
      actions.push_back(EncodePlayerAction(
          generated::ActionKind::kChooseDivinityFromTopCards, {ref->id}));
    }
    return actions;
  }
  if (data_.current.kind == NodeKind::kSelectStartPlayer) {
    return {EncodePlayerAction(generated::ActionKind::kSelectStartPlayer, {0}),
            EncodePlayerAction(generated::ActionKind::kSelectStartPlayer,
                               {1})};
  }
  if (data_.current.kind == NodeKind::kPlayerTurn) {
    std::vector<Action> actions;
    const Player player = data_.current.actor;
    if (data_.may_trigger_prepared_conspiracy) {
      for (MaterialIndex material :
           PreparedConspiracyCandidates(data_, player)) {
        const auto ref = ToMaterialRef(material);
        SPIEL_CHECK_TRUE(ref.has_value());
        actions.push_back(EncodePlayerAction(
            generated::ActionKind::kTriggerConspiracy, {ref->id}));
      }
    }
    if (data_.tracks.age >= 2) {
      std::vector<std::int16_t> owned_offerings;
      for (std::int16_t id = 1;
           id <= static_cast<std::int16_t>(generated::kOfferingTokens.size());
           ++id) {
        const MaterialIndex offering = Material(MaterialKind::kOffering, id);
        const MaterialPlacement& placement = data_.materials[offering];
        if (placement.zone == Zone::kPlayerArea && placement.owner == player) {
          owned_offerings.push_back(id);
        }
      }
      for (std::int16_t id = 1;
           id <= static_cast<std::int16_t>(generated::kDivinities.size());
           ++id) {
        const MaterialIndex divinity = Material(MaterialKind::kDivinity, id);
        const MaterialPlacement& placement = data_.materials[divinity];
        if (placement.zone != Zone::kPantheon ||
            placement.known_to != kKnownToBoth ||
            !HasFlag(placement, MaterialFlag::kFaceUp)) {
          continue;
        }
        const std::size_t subset_count =
            std::size_t{1} << owned_offerings.size();
        for (std::size_t mask = 0; mask < subset_count; ++mask) {
          generated::CanonicalAction canonical{
              generated::ActionKind::kActivateDivinity,
              {{id, generated::kUnusedArgument, generated::kUnusedArgument,
                generated::kUnusedArgument}},
              1};
          std::vector<MaterialIndex> offerings;
          for (std::size_t index = 0; index < owned_offerings.size(); ++index) {
            if ((mask & (std::size_t{1} << index)) == 0) continue;
            canonical.arguments[canonical.argument_count++] =
                owned_offerings[index];
            offerings.push_back(Material(MaterialKind::kOffering,
                                         owned_offerings[index]));
          }
          if (rules::PantheonActivationCost(data_, player, divinity,
                                            offerings) >
              SpendableCoins(data_, player)) {
            continue;
          }
          const auto action = generated::EncodeAction(canonical);
          SPIEL_CHECK_TRUE(action.has_value());
          actions.push_back(*action);
        }
      }
    }
    const int built_wonders = rules::BuiltWonderCount(data_);
    const std::vector<MaterialIndex> conspiracies =
        UnpreparedConspiracyCandidates(data_, player);
    for (MaterialIndex material :
         rules::AvailableDraftBuildings(data_, data_.tracks.age)) {
      const MaterialPlacement& placement = data_.materials[material];
      if (placement.known_to != kKnownToBoth ||
          !HasFlag(placement, MaterialFlag::kFaceUp)) {
        continue;
      }
      const auto ref = ToMaterialRef(material);
      SPIEL_CHECK_TRUE(ref.has_value());
      SPIEL_CHECK_TRUE(ref->kind == MaterialKind::kBuilding);
      actions.push_back(EncodePlayerAction(
          generated::ActionKind::kDiscardBuilding, {ref->id}));
      for (MaterialIndex conspiracy : conspiracies) {
        const auto conspiracy_ref = ToMaterialRef(conspiracy);
        SPIEL_CHECK_TRUE(conspiracy_ref.has_value());
        actions.push_back(EncodePlayerAction(
            generated::ActionKind::kPrepareConspiracy,
            {ref->id, conspiracy_ref->id}));
      }
      const rules::PaymentPlan building_payment =
          rules::MinimumPayment(data_, player, material);
      if (SpendableCoins(data_, player) >= building_payment.coin_cost) {
        actions.push_back(EncodePlayerAction(
            generated::ActionKind::kConstructBuilding, {ref->id}));
      }
      if (built_wonders >= 7) continue;
      for (std::int16_t wonder_id = 1;
           wonder_id <=
           static_cast<std::int16_t>(generated::kWonders.size());
           ++wonder_id) {
        const MaterialIndex wonder =
            Material(MaterialKind::kWonder, wonder_id);
        const MaterialPlacement& wonder_placement = data_.materials[wonder];
        if (wonder_placement.zone != Zone::kPlayerArea ||
            wonder_placement.owner != player ||
            HasFlag(wonder_placement, MaterialFlag::kConstructed)) {
          continue;
        }
        const rules::PaymentPlan wonder_payment =
            rules::MinimumPayment(data_, player, wonder);
        if (SpendableCoins(data_, player) >= wonder_payment.coin_cost) {
          actions.push_back(EncodePlayerAction(
              generated::ActionKind::kConstructWonder,
              {ref->id, wonder_id}));
        }
      }
    }
    std::sort(actions.begin(), actions.end());
    actions.erase(std::unique(actions.begin(), actions.end()), actions.end());
    return actions;
  }
  return {};
}

ActionsAndProbs DuelState::ChanceOutcomes() const {
  if (data_.current.kind != NodeKind::kChance ||
      !data_.pending_shuffle) {
    return {};
  }
  const std::size_t count = data_.pending_shuffle->remaining.size();
  const double probability = 1.0 / static_cast<double>(count);
  ActionsAndProbs outcomes;
  outcomes.reserve(count);
  for (std::size_t slot = 0; slot < count; ++slot) {
    outcomes.push_back({static_cast<Action>(slot), probability});
  }
  return outcomes;
}

std::string DuelState::ActionToString(Player player, Action action) const {
  if (player == kChancePlayerId) {
    const auto descriptor = CurrentChanceDescriptor();
    if (!descriptor || action < 0 ||
        action >= descriptor->sorted_material_ids.size()) {
      SpielFatalError("Unknown 7 Wonders Duel chance action");
    }
    return "chance:" +
           std::to_string(static_cast<std::size_t>(descriptor->scope)) + ":" +
           std::to_string(descriptor->invocation_index) + ":" +
           std::to_string(descriptor->sorted_material_ids[action]);
  }
  CheckPlayer(player);
  if (const std::optional<generated::Resource> resource =
          DecodePaymentAction(action)) {
    return "choose_payment_symbol(" +
           std::string(PaymentResourceName(*resource)) + ")";
  }
  const std::string_view text = generated::ActionToString(action);
  if (text.empty()) SpielFatalError("Unknown 7 Wonders Duel action");
  return std::string(text);
}

std::string DuelState::ToString() const { return CanonicalInformationStateString(data_, 0); }

bool DuelState::IsTerminal() const {
  return data_.current.kind == NodeKind::kTerminal;
}

std::vector<double> DuelState::Returns() const {
  if (!IsTerminal() || data_.terminal.winner == kInvalidPlayer) return {0, 0};
  return data_.terminal.winner == 0 ? std::vector<double>{1, -1}
                                    : std::vector<double>{-1, 1};
}

std::unique_ptr<State> DuelState::Clone() const {
  return std::make_unique<DuelState>(*this);
}

std::optional<ChanceDescriptor> DuelState::CurrentChanceDescriptor() const {
  if (!data_.pending_shuffle) return std::nullopt;
  return ChanceDescriptor{data_.pending_shuffle->scope,
                          data_.pending_shuffle->invocation_index,
                          data_.pending_shuffle->remaining};
}

std::vector<ChanceInvocation> DuelState::ChanceInvocationsSince(
    std::size_t cursor) const {
  SPIEL_CHECK_TRUE(chance_ledger_enabled_);
  SPIEL_CHECK_LE(cursor, chance_ledger_.size());
  return {chance_ledger_.begin() + cursor, chance_ledger_.end()};
}

std::uint32_t DuelState::InvocationCount(ChanceScope scope) const {
  SPIEL_CHECK_TRUE(ValidScope(scope));
  return data_.chance_invocation_counters[static_cast<std::size_t>(scope)];
}

bool DuelState::ChanceLedgerEnabled() const {
  return chance_ledger_enabled_;
}

std::unique_ptr<DuelState> DuelState::ReplayChanceTape(
    const std::vector<ChanceTapeEntry>& tape) const {
  auto replay = std::make_unique<DuelState>(*this);
  for (const ChanceTapeEntry& entry : tape) {
    if (entry.initial_candidates.size() <= 1) {
      SPIEL_CHECK_EQ(entry.outcome, entry.initial_candidates);
      SPIEL_CHECK_GT(replay->InvocationCount(entry.scope),
                     entry.invocation_index);
      continue;
    }
    SPIEL_CHECK_TRUE(replay->data_.pending_shuffle.has_value());
    const PendingShuffle& pending = *replay->data_.pending_shuffle;
    SPIEL_CHECK_TRUE(entry.scope == pending.scope);
    SPIEL_CHECK_EQ(entry.invocation_index, pending.invocation_index);
    SPIEL_CHECK_EQ(entry.initial_candidates, pending.initial_candidates);
    CheckUniqueMaterials(entry.outcome);
    std::vector<MaterialIndex> sorted_outcome = entry.outcome;
    std::sort(sorted_outcome.begin(), sorted_outcome.end());
    SPIEL_CHECK_EQ(sorted_outcome, pending.initial_candidates);
    for (std::size_t index = 0; index + 1 < entry.outcome.size(); ++index) {
      const auto descriptor = replay->CurrentChanceDescriptor();
      SPIEL_CHECK_TRUE(descriptor.has_value());
      const auto material = std::find(descriptor->sorted_material_ids.begin(),
                                      descriptor->sorted_material_ids.end(),
                                      entry.outcome[index]);
      SPIEL_CHECK_TRUE(material != descriptor->sorted_material_ids.end());
      replay->ApplyAction(
          static_cast<Action>(material - descriptor->sorted_material_ids.begin()));
    }
  }
  SPIEL_CHECK_TRUE(!replay->data_.pending_shuffle.has_value());
  return replay;
}

void DuelState::DoApplyAction(Action action) {
  const bool had_cached_legal_actions = legal_action_cache_valid_;
  const bool cached_action_is_legal =
      action >= 0 && action < kNumDistinctActions &&
      legal_action_cache_.test(action);
  InvalidateLegalActions();
  if (data_.current.kind == NodeKind::kChance) {
    SPIEL_CHECK_TRUE(data_.pending_shuffle.has_value());
    SPIEL_CHECK_GE(action, 0);
    SPIEL_CHECK_LT(static_cast<std::size_t>(action),
                   data_.pending_shuffle->remaining.size());
    const ChanceScope scope = data_.pending_shuffle->scope;
    if (scope == ChanceScope::kGreatLibraryBox ||
        scope == ChanceScope::kGreatLibrarySelection ||
        scope == ChanceScope::kEnkiBox ||
        scope == ChanceScope::kObscurantismSelection ||
        scope == ChanceScope::kEspionageSelection) {
      DuelState staged(*this);
      PendingShuffle pending = std::move(*staged.data_.pending_shuffle);
      staged.data_.pending_shuffle.reset();
      pending.outcome.push_back(pending.remaining[action]);
      pending.remaining.erase(pending.remaining.begin() + action);
      if (pending.remaining.size() == 1) {
        pending.outcome.push_back(pending.remaining.front());
        pending.remaining.clear();
        staged.FinishShuffle(std::move(pending));
      } else {
        staged.data_.pending_shuffle = std::move(pending);
        staged.data_.current = {NodeKind::kChance, kChancePlayerId};
      }
      ValidateTransitionData(staged.data_);
      data_ = std::move(staged.data_);
      chance_ledger_ = std::move(staged.chance_ledger_);
      return;
    }
    PendingShuffle pending = std::move(*data_.pending_shuffle);
    data_.pending_shuffle.reset();
    pending.outcome.push_back(pending.remaining[action]);
    pending.remaining.erase(pending.remaining.begin() + action);
    if (pending.remaining.size() == 1) {
      pending.outcome.push_back(pending.remaining.front());
      pending.remaining.clear();
      FinishShuffle(std::move(pending));
    } else {
      data_.pending_shuffle = std::move(pending);
      data_.current = {NodeKind::kChance, kChancePlayerId};
    }
    return;
  }
  if (had_cached_legal_actions) {
    SPIEL_CHECK_TRUE(cached_action_is_legal);
  } else {
    const std::vector<Action> legal = ComputeLegalActions();
    SPIEL_CHECK_TRUE(std::binary_search(legal.begin(), legal.end(), action));
  }
  if (data_.current.kind == NodeKind::kChoosePaymentPlan) {
    const std::optional<generated::Resource> ignored_cost =
        DecodePaymentAction(action);
    SPIEL_CHECK_TRUE(ignored_cost.has_value());
    DuelStateData next = data_;
    ApplyPaymentChoice(next, action, *ignored_cost);
    ValidateTransitionData(next);
    data_ = std::move(next);
    return;
  }
  const generated::CanonicalAction* canonical =
      generated::DecodeAction(action);
  SPIEL_CHECK_TRUE(canonical != nullptr);
  DuelStateData next = data_;
  std::optional<ChanceScope> runtime_shuffle;
  switch (next.current.kind) {
    case NodeKind::kSelectWonder:
      ApplyWonderSelection(next, action, *canonical);
      break;
    case NodeKind::kChooseProgressToken:
      ApplyProgressChoice(next, action, *canonical);
      break;
    case NodeKind::kChooseDiscardedBuilding:
      ApplyDiscardedBuildingChoice(next, action, *canonical);
      break;
    case NodeKind::kChooseProgressTokenFromBox:
      ApplyProgressFromBoxChoice(next, action, *canonical);
      break;
    case NodeKind::kChooseAndPlaceDivinity:
      ApplyMythologyDivinityChoice(next, action, *canonical);
      break;
    case NodeKind::kChooseOpponentBuilding:
      ApplyOpponentBuildingChoice(next, action, *canonical);
      break;
    case NodeKind::kChooseConspiracy:
      ApplyCuriaChoice(next, action, *canonical);
      break;
    case NodeKind::kChooseConspireRemnantPosition:
      ApplyCuriaRemnantPosition(next, action, *canonical);
      break;
    case NodeKind::kTriggerPreparedConspiracy:
    case NodeKind::kTriggerUnpreparedConspiracy:
      ApplyConspiracyTriggerChoice(next, action, *canonical,
                                   &runtime_shuffle);
      break;
    case NodeKind::kChooseConspiratorAction:
      ApplyConspiratorAction(next, action, *canonical);
      break;
    case NodeKind::kSenateActionsLeft:
    case NodeKind::kSenateActionsCenter:
    case NodeKind::kSenateActionsRight:
      ApplySenateAction(next, action, *canonical);
      break;
    case NodeKind::kPlaceInfluence:
    case NodeKind::kPlaceInfluenceForced:
      ApplyPlaceInfluence(next, action, *canonical);
      break;
    case NodeKind::kMoveInfluence:
      ApplyMoveInfluence(next, action, *canonical);
      break;
    case NodeKind::kRemoveInfluence:
      ApplyRemoveInfluence(next, action, *canonical);
      break;
    case NodeKind::kMoveDecree:
      ApplyMoveDecree(next, action, *canonical);
      break;
    case NodeKind::kLockProgressToken:
      ApplyLockProgressChoice(next, action, *canonical);
      break;
    case NodeKind::kConstructLastRowBuilding:
      ApplyLastRowBuildingChoice(next, action, *canonical);
      break;
    case NodeKind::kConstructBuildingFromBox:
      ApplyBoxBuildingChoice(next, action, *canonical);
      break;
    case NodeKind::kDiscardAvailableCardRequired:
    case NodeKind::kDiscardAvailableCardOptional:
      ApplyConspiracyDiscardChoice(next, action, *canonical);
      break;
    case NodeKind::kChooseDivinityDeck:
      if (ApplyDivinityDeckChoice(next, action, *canonical)) {
        runtime_shuffle = ChanceScope::kEnkiBox;
      }
      break;
    case NodeKind::kChooseDivinityFromDeck:
      ApplyDivinityFromDeckChoice(next, action, *canonical, &runtime_shuffle);
      break;
    case NodeKind::kChooseEnkiProgressToken:
      ApplyEnkiProgressChoice(next, action, *canonical);
      break;
    case NodeKind::kPlaceSnakeToken:
      ApplySnakeTokenChoice(next, action, *canonical);
      break;
    case NodeKind::kTakeBuilding:
      ApplyTakeBuildingChoice(next, action, *canonical);
      break;
    case NodeKind::kSwapBuilding:
      ApplySwapBuildingChoice(next, action, *canonical);
      break;
    case NodeKind::kDestroyConstructedWonder:
      ApplyDestroyConstructedWonderChoice(next, action, *canonical);
      break;
    case NodeKind::kDiscardAgeCard:
      ApplyDiscardAgeCardChoice(next, action, *canonical);
      break;
    case NodeKind::kDeconstructWonder:
      ApplyDeconstructWonderChoice(next, action, *canonical);
      break;
    case NodeKind::kConstructWonderWithDiscardedBuilding:
      ApplyConstructWonderWithDiscardedBuildingChoice(
          next, action, *canonical, &runtime_shuffle);
      break;
    case NodeKind::kTakeUnconstructedWonder:
      ApplyTakeUnconstructedWonderChoice(next, action, *canonical);
      break;
    case NodeKind::kPlaceMinervaToken:
      ApplyPlaceMinervaTokenChoice(next, action, *canonical);
      break;
    case NodeKind::kDiscardMilitaryToken:
      ApplyDiscardMilitaryTokenChoice(next, action, *canonical);
      break;
    case NodeKind::kApplyMilitaryToken:
      ApplyMilitaryTokenChoice(next, action, *canonical);
      break;
    case NodeKind::kChooseDivinityFromTopCards:
      ApplyDivinityFromTopCardsChoice(next, action, *canonical,
                                      &runtime_shuffle);
      break;
    case NodeKind::kSelectStartPlayer:
      ApplyStartPlayerChoice(next, action, *canonical);
      break;
    case NodeKind::kPlayerTurn:
      if (canonical->kind == generated::ActionKind::kTriggerConspiracy) {
        SPIEL_CHECK_TRUE(next.may_trigger_prepared_conspiracy);
        next.may_trigger_prepared_conspiracy = false;
        next.pending.push_back({NodeKind::kPlayerTurn, next.current.actor});
        ApplyConspiracyTriggerChoice(next, action, *canonical,
                                     &runtime_shuffle);
      } else {
        next.may_trigger_prepared_conspiracy = false;
        ApplyMainAction(next, action, *canonical, &runtime_shuffle);
      }
      break;
    default:
      SpielFatalError("Invalid 7 Wonders Duel player node");
  }
  const MaterialIndex enki = Material(MaterialKind::kDivinity, 1);
  const MaterialPlacement& old_enki = data_.materials[enki];
  const MaterialPlacement& new_enki = next.materials[enki];
  const bool enki_became_public =
      (old_enki.known_to != kKnownToBoth ||
       !HasFlag(old_enki, MaterialFlag::kFaceUp)) &&
      new_enki.known_to == kKnownToBoth &&
      HasFlag(new_enki, MaterialFlag::kFaceUp);
  if (enki_became_public) {
    SPIEL_CHECK_TRUE(!runtime_shuffle.has_value() ||
                     *runtime_shuffle == ChanceScope::kEnkiBox);
    runtime_shuffle = ChanceScope::kEnkiBox;
  }
  if (runtime_shuffle) {
    SPIEL_CHECK_TRUE(*runtime_shuffle == ChanceScope::kGreatLibraryBox ||
                     *runtime_shuffle == ChanceScope::kEnkiBox ||
                     *runtime_shuffle ==
                         ChanceScope::kObscurantismSelection ||
                     *runtime_shuffle == ChanceScope::kEspionageSelection);
    if (*runtime_shuffle == ChanceScope::kGreatLibraryBox) {
      SPIEL_CHECK_TRUE(next.pending_turn.has_value());
    }
    DuelState staged(*this);
    staged.data_ = std::move(next);
    const Player owner = staged.data_.pending_turn.has_value()
                             ? staged.data_.pending_turn->actor
                             : data_.current.actor;
    CheckPlayer(owner);
    const NodeFrame continuation = staged.data_.current;
    const TerminalResult continuation_terminal = staged.data_.terminal;
    staged.StartShuffle(*runtime_shuffle,
                        ProgressBoxCandidates(staged.data_), continuation,
                        continuation_terminal, owner);
    ValidateTransitionData(staged.data_);
    data_ = std::move(staged.data_);
    chance_ledger_ = std::move(staged.chance_ledger_);
    return;
  }
  ValidateTransitionData(next);
  data_ = std::move(next);
}

void DuelState::InvalidateLegalActions() {
  legal_action_cache_valid_ = false;
  knowledge_hash_cache_valid_.reset();
}


}
