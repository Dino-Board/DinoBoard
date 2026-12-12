#ifndef SEVEN_WONDERS_DUEL_CPP_GENERATED_MATERIAL_DATA_H_
#define SEVEN_WONDERS_DUEL_CPP_GENERATED_MATERIAL_DATA_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>

namespace board_ai::sevenwondersduel::core::generated {

enum class Resource : std::uint8_t {
  kCoin,
  kClay,
  kWood,
  kStone,
  kGlass,
  kPapyrus,
  kCount,
};

enum class BuildingType : std::uint8_t {
  kNone,
  kBrown,
  kGrey,
  kBlue,
  kGreen,
  kYellow,
  kRed,
  kPurple,
  kSenator,
};

enum class BuildingSubtype : std::uint8_t { kNone, kPolitician, kConspirator };

struct ResourceAmounts {
  std::array<std::int16_t, static_cast<std::size_t>(Resource::kCount)> values;
  constexpr std::int16_t operator[](Resource resource) const {
    return values[static_cast<std::size_t>(resource)];
  }
};

struct ItemData {
  std::int16_t id;
  ResourceAmounts cost;
  std::uint16_t resource_choice_mask;
  std::int16_t military;
  std::int16_t victory_points;
  std::int16_t coins;
  std::int16_t scientific_symbol;
};

struct WonderData {
  ItemData item;
  bool extra_turn;
  std::int16_t opponent_coin_loss;
  BuildingType discard_opponent_building;
  bool progress_token_from_box;
};

struct BuildingData {
  ItemData item;
  std::int16_t age;
  BuildingType type;
  BuildingSubtype subtype;
  ResourceAmounts resources;
  ResourceAmounts fixed_price_resources;
  std::int16_t linked_building;
  BuildingType coins_per_building_type;
  std::int16_t coins_per_building_amount;
  std::int16_t coins_per_wonder;
  bool guild_reward_wonders;
  bool guild_reward_coin_triplets;
  std::uint16_t guild_reward_building_types_mask;
  std::int16_t senate_section;
};

struct DivinityData { ItemData item; std::int16_t type; };
struct MythologyTokenData { ItemData item; std::int16_t type; };
struct OfferingTokenData { ItemData item; std::int16_t discount; };
struct InputFileHash { std::string_view path; std::string_view sha256; };

inline constexpr std::size_t kMaterialKindCount = 8;
inline constexpr std::size_t kMaterialCount = 183;
inline constexpr std::array<std::size_t, kMaterialKindCount> kMaterialCategoryCounts{{
    16, 91, 15, 16, 16, 16, 10, 3
}};
inline constexpr std::string_view kMaterialSha256 = "dd15a1e9076ee6dac3e33b43138774c3d7d8117fa551ce3be8a7f1fe61496a1d";
inline constexpr std::string_view kMaterialInputSha256 = "59eb02ee549720cde8c68157b353df8b234fa03b7859b7e664dcafbe64537833";
inline constexpr std::string_view kWonderContractSha256 = "ad0ef371db4bbcee70a366bca22f68a767c439ffa9835ecbd8f5ef1d8bb08a52";
inline constexpr std::array<std::string_view, kMaterialKindCount> kMaterialCategorySha256{{
    "1802eef8041bf42a9c01ce1fde78c116e31ff67b4034c84d91ed2186fb441ca5", "5ceb5364fa0ab5e6bfa4213c9011d2a080432b86807a88094138239fde0d376e", "9d36554577a1508078548ea8ba006fc5d5ff57f3417611e11fed427a0ea5fc57", "19126f2601afad6b595ddea8b8d047e5fff92908315d18873881b5886c39f0fb", "6a8d4bc10f0b79f19850521d4217840d322e2c2a57930a6aa1bafe2da5500043", "cd3382da54dded09b896ebb9f827b90749534288273cb194bd1ac5f6ce2f2c14", "b619acac69c581509be1fa4554ef8265d387408a3938f2df45fdf9a78fe0f215", "a07f297e0704e31e22ffd711c4a8790f91815318196495ebb3d015d39211379f"
}};

extern const std::array<WonderData, 16> kWonders;
extern const std::array<BuildingData, 91> kBuildings;
extern const std::array<ItemData, 15> kProgressTokens;
extern const std::array<DivinityData, 16> kDivinities;
extern const std::array<ItemData, 16> kConspiracies;
extern const std::array<ItemData, 16> kDecrees;
extern const std::array<MythologyTokenData, 10> kMythologyTokens;
extern const std::array<OfferingTokenData, 3> kOfferingTokens;
extern const std::array<InputFileHash, 20> kMaterialInputFiles;

}

#endif
