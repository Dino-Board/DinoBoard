#include "swd_core_heuristic.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

#include "swd_core_rules.h"

namespace board_ai::sevenwondersduel::core {
namespace {

double ClampUnit(double value) {
  return std::clamp(value, -1.0, 1.0);
}

bool HasFlag(const MaterialPlacement& placement, MaterialFlag flag) {
  return (placement.flags & static_cast<MaterialFlags>(flag)) != 0;
}

bool OwnedBy(const DuelStateData& data, MaterialIndex material,
             Player player) {
  const MaterialPlacement& placement = data.materials[material];
  return placement.zone == Zone::kPlayerArea &&
         placement.owner == player;
}

bool ConstructedBy(const DuelStateData& data, MaterialIndex material,
                   Player player) {
  return OwnedBy(data, material, player) &&
         HasFlag(data.materials[material], MaterialFlag::kConstructed);
}

MaterialIndex Material(MaterialKind kind, std::int16_t id) {
  const std::optional<MaterialIndex> material =
      ToMaterialIndex({kind, id});
  if (!material) {
    throw std::runtime_error("duel heuristic material is invalid");
  }
  return *material;
}

[[maybe_unused]] int CountOwned(const DuelStateData& data, MaterialKind kind,
                                Player player) {
  int count = 0;
  const std::size_t category = static_cast<std::size_t>(kind);
  const std::size_t begin = kMaterialOffsets[category];
  const std::size_t end =
      begin + generated::kMaterialCategoryCounts[category];
  for (std::size_t material = begin; material < end; ++material) {
    if (OwnedBy(data, material, player)) ++count;
  }
  return count;
}

int CountControlledChambers(const DuelStateData& data, Player player) {
  int count = 0;
  for (std::size_t chamber = 0; chamber < 6; ++chamber) {
    if (data.senate_influence[player][chamber] >
        data.senate_influence[1 - player][chamber]) {
      ++count;
    }
  }
  return count;
}

int CountControlledDecrees(const DuelStateData& data, Player player) {
  int count = 0;
  for (std::int16_t id = 1; id <= 16; ++id) {
    if (rules::ControlsDecree(data, player, id)) ++count;
  }
  return count;
}

bool IsUnconstructedWonder(const DuelStateData& data, std::int16_t id,
                           Player player) {
  const MaterialPlacement& placement =
      data.materials[Material(MaterialKind::kWonder, id)];
  return placement.zone == Zone::kPlayerArea &&
         placement.owner == player &&
         !HasFlag(placement, MaterialFlag::kConstructed);
}

int TotalConstructedWonders(const DuelStateData& data) {
  int count = 0;
  for (std::int16_t id = 1; id <= 16; ++id) {
    const MaterialPlacement& placement =
        data.materials[Material(MaterialKind::kWonder, id)];
    if (placement.zone == Zone::kPlayerArea &&
        HasFlag(placement, MaterialFlag::kConstructed)) {
      ++count;
    }
  }
  return count;
}

bool DecreeInPlay(const DuelStateData& data, std::int16_t id) {
  return data.materials[Material(MaterialKind::kDecree, id)].zone ==
         Zone::kBoard;
}

// Future payoff horizon for permanent resource production, trade discounts, and chains.
double AgeEconScale(int age) {
  if (age <= 1) return 1.00;
  if (age == 2) return 0.68;
  return 0.22;
}

// Diminishing-returns scarcity value of having `count` units of resource r (0..2 brown, 3..4 grey).
double ResourceScarcityValue(int count, bool is_grey) {
  if (count <= 0) return 0.0;
  if (is_grey) {
    if (count == 1) return 8.2;
    if (count == 2) return 12.4;
    return 12.4 + 1.2 * (count - 2);
  }
  if (count == 1) return 6.5;
  if (count == 2) return 10.5;
  if (count == 3) return 12.3;
  return 12.3 + 0.7 * (count - 3);
}

struct PaymentOutlook {
  std::vector<rules::PaymentPlan> plans;
  double average = 0;
  double avg_shortage = 0;
};

PaymentOutlook BuildPaymentOutlook(
    const DuelStateData& data, Player player,
    const std::vector<MaterialIndex>& available) {
  PaymentOutlook result;
  result.plans.reserve(available.size());
  double total = 0;
  double shortage = 0;
  const int coins = data.players[player].coins;
  for (MaterialIndex material : available) {
    rules::PaymentPlan plan =
        rules::MinimumPayment(data, player, material);
    total += plan.coin_cost;
    if (plan.coin_cost > coins) {
      shortage += static_cast<double>(plan.coin_cost - coins);
    }
    result.plans.push_back(std::move(plan));
  }
  if (!available.empty()) {
    result.average = total / available.size();
    result.avg_shortage = shortage / available.size();
  }
  return result;
}

int ChoiceResourceCount(std::uint16_t mask) {
  int count = 0;
  for (std::size_t resource =
           static_cast<std::size_t>(generated::Resource::kClay);
       resource <
       static_cast<std::size_t>(generated::Resource::kCount);
       ++resource) {
    if ((mask & (1U << resource)) != 0) ++count;
  }
  return count;
}

double EconomyStrength(
    const DuelStateData& data, Player player,
    const PaymentOutlook& payments) {
  const int opp_player = 1 - player;
  const int age = data.tracks.age;
  const double econ_scale = AgeEconScale(age);
  const double wonder_res_scale = std::max(econ_scale, 0.55);
  const std::array<int, 5> own = rules::ProducedResources(data, player);
  const std::array<int, 5> opp = rules::ProducedResources(data, opp_player);

  std::array<int, 5> fixed_price;
  fixed_price.fill(100);
  int choice_brown = 0;
  int choice_grey = 0;
  int yellow_count = 0;
  int active_chain_links = 0;

  for (std::int16_t id = 1;
       id <= static_cast<std::int16_t>(generated::kBuildings.size());
       ++id) {
    const generated::BuildingData& building = generated::kBuildings[id - 1];
    if (!ConstructedBy(data, Material(MaterialKind::kBuilding, id), player)) {
      continue;
    }
    if (building.type == generated::BuildingType::kYellow) {
      ++yellow_count;
    }
    for (std::size_t r = 0; r < 5; ++r) {
      const int fp = building.fixed_price_resources.values[r + 1];
      if (fp > 0) fixed_price[r] = std::min(fixed_price[r], fp);
    }
    const std::uint16_t mask = building.item.resource_choice_mask;
    if ((mask & 0b001110U) != 0) ++choice_brown;
    if ((mask & 0b110000U) != 0) ++choice_grey;

    if (age < 3) {
      for (const generated::BuildingData& target : generated::kBuildings) {
        if (target.linked_building == id && target.age > age) {
          const MaterialPlacement& tp =
              data.materials[Material(MaterialKind::kBuilding, target.item.id)];
          if (tp.zone != Zone::kDiscard && tp.zone != Zone::kPlayerArea &&
              tp.zone != Zone::kExcluded) {
            ++active_chain_links;
          }
        }
      }
    }
  }

  std::array<int, 5> wonder_need{};
  const bool wonders_still_buildable = TotalConstructedWonders(data) < 7;
  for (std::int16_t id = 1;
       id <= static_cast<std::int16_t>(generated::kWonders.size());
       ++id) {
    const MaterialIndex mat = Material(MaterialKind::kWonder, id);
    const MaterialPlacement& pl = data.materials[mat];
    if (pl.owner != player || pl.zone != Zone::kPlayerArea) continue;
    const generated::WonderData& wonder = generated::kWonders[id - 1];
    if (HasFlag(pl, MaterialFlag::kConstructed)) {
      const std::uint16_t mask = wonder.item.resource_choice_mask;
      if ((mask & 0b001110U) != 0) ++choice_brown;
      if ((mask & 0b110000U) != 0) ++choice_grey;
    } else if (wonders_still_buildable) {
      for (std::size_t r = 0; r < 5; ++r) {
        wonder_need[r] += wonder.item.cost.values[r + 1];
      }
    }
  }

  double value = 0.0;

  // 1. Scarcity-weighted resource production + trade-defense + monopoly tax + wonder synergy.
  for (std::size_t r = 0; r < 5; ++r) {
    const bool is_grey = (r >= 3);
    const int p = own[r];
    const int o = opp[r];
    if (p > 0) {
      double rval = ResourceScarcityValue(p, is_grey);
      // Saving against opponent's trade-tax when we don't have fixed price 1.
      if (o > 0 && fixed_price[r] > 1) {
        rval += 1.15 * o + (p >= 2 ? 0.50 * o : 0.0);
      }
      // Monopoly pressure: taxing opponent +1 coin per unit when they have 0.
      if (o == 0) {
        rval += std::min(p, 2) * (is_grey ? 1.60 : 1.05);
      }
      value += econ_scale * rval;
      if (wonder_need[r] > 0) {
        value += wonder_res_scale * 1.10 * std::min(p, wonder_need[r]) *
                 (is_grey ? 1.35 : 1.0);
      }
    }
    // Fixed-price trade reserves (Stone/Clay/Wood Reserve, Customs House).
    if (fixed_price[r] == 1) {
      double fp_val = 0.0;
      if (p == 0) {
        fp_val = (is_grey ? 5.6 : 4.2) + 1.25 * o;
      } else if (p == 1) {
        fp_val = (is_grey ? 2.2 : 2.3) + 0.60 * o;
      } else {
        fp_val = 0.8;
      }
      value += econ_scale * fp_val;
    }
  }

  // 2. Choice-resource wildcards (Caravansery, Forum, Great Lighthouse, Piraeus).
  const double choice_scale = std::max(econ_scale, 0.45);
  if (choice_brown > 0) {
    int missing_brown = (own[0] == 0 ? 1 : 0) + (own[1] == 0 ? 1 : 0) +
                        (own[2] == 0 ? 1 : 0);
    double first_val = 4.2 + 1.8 * missing_brown;
    value += choice_scale *
             (first_val + (choice_brown > 1 ? 0.65 * first_val * (choice_brown - 1) : 0.0));
  }
  if (choice_grey > 0) {
    int missing_grey = (own[3] == 0 ? 1 : 0) + (own[4] == 0 ? 1 : 0);
    double first_val = 5.0 + 2.4 * missing_grey;
    value += choice_scale *
             (first_val + (choice_grey > 1 ? 0.65 * first_val * (choice_grey - 1) : 0.0));
  }

  // 3. Future chain links & yellow card discard synergy.
  value += econ_scale * (0.85 * active_chain_links + 0.45 * yellow_count);

  // 4. Smooth concave coin liquidity + smooth payment outlook (NO cliff jumps).
  const int coins = std::max(0, data.players[player].coins);
  value += 1.05 * std::log1p(static_cast<double>(coins)) + 0.14 * coins;
  value -= 0.16 * payments.average + 0.22 * payments.avg_shortage;

  return value;
}

std::array<int, 8> ScientificSymbolCounts(
    const DuelStateData& data, Player player) {
  std::array<int, 8> counts{};
  for (std::int16_t id = 1;
       id <= static_cast<std::int16_t>(generated::kBuildings.size());
       ++id) {
    const generated::BuildingData& building =
        generated::kBuildings[id - 1];
    const MaterialPlacement& placement =
        data.materials[Material(MaterialKind::kBuilding, id)];
    const bool own_symbol =
        ConstructedBy(data, Material(MaterialKind::kBuilding, id),
                      player);
    const bool snake_symbol =
        OwnedBy(data, Material(MaterialKind::kDivinity, 3), player) &&
        placement.owner == 1 - player &&
        HasFlag(placement, MaterialFlag::kConstructed) &&
        HasFlag(placement, MaterialFlag::kSnakeMarked);
    if ((own_symbol || snake_symbol) &&
        building.item.scientific_symbol > 0) {
      ++counts[building.item.scientific_symbol];
    }
  }
  for (std::int16_t id = 1;
       id <=
       static_cast<std::int16_t>(generated::kProgressTokens.size());
       ++id) {
    const generated::ItemData& token =
        generated::kProgressTokens[id - 1];
    if (OwnedBy(data, Material(MaterialKind::kProgress, id), player) &&
        token.scientific_symbol > 0) {
      ++counts[token.scientific_symbol];
    }
  }
  for (std::int16_t id = 1;
       id <= static_cast<std::int16_t>(generated::kDivinities.size());
       ++id) {
    const generated::ItemData& divinity =
        generated::kDivinities[id - 1].item;
    if (OwnedBy(data, Material(MaterialKind::kDivinity, id), player) &&
        divinity.scientific_symbol > 0) {
      ++counts[divinity.scientific_symbol];
    }
  }
  return counts;
}

double ScienceStrength(const DuelStateData& data, Player player) {
  const std::array<int, 8> counts =
      ScientificSymbolCounts(data, player);
  int pairs = 0;
  for (int count : counts) pairs += count / 2;
  double progress_value = 0;
  for (std::int16_t id = 1;
       id <=
       static_cast<std::int16_t>(generated::kProgressTokens.size());
       ++id) {
    if (!OwnedBy(data, Material(MaterialKind::kProgress, id), player)) {
      continue;
    }
    progress_value +=
        1.8 + 0.25 * generated::kProgressTokens[id - 1].victory_points;
  }
  const int distinct = rules::DistinctScientificSymbols(data, player);
  return 4.2 * distinct + (distinct >= 4 ? 2.5 * (distinct - 3) : 0.0) +
         1.5 * pairs + progress_value;
}

double PoliticsStrength(const DuelStateData& data, Player player) {
  double value = 0;
  for (std::size_t chamber = 0; chamber < 6; ++chamber) {
    const int own = data.senate_influence[player][chamber];
    const int opponent =
        data.senate_influence[1 - player][chamber];
    if (own > opponent) value += 2.2;
    value += 0.25 * (own - opponent);
    if (own == opponent && own > 0) value += 0.20;
  }
  value +=
      1.3 * CountControlledDecrees(data, player) +
      0.08 * data.senate_reserve[player];
  return value;
}

int OfferingDiscount(const DuelStateData& data, Player player) {
  int discount = 0;
  for (std::int16_t id = 1;
       id <=
       static_cast<std::int16_t>(generated::kOfferingTokens.size());
       ++id) {
    if (OwnedBy(data, Material(MaterialKind::kOffering, id), player)) {
      discount += generated::kOfferingTokens[id - 1].discount;
    }
  }
  return discount;
}

double DivinityValue(const generated::DivinityData& divinity) {
  return 2.0 + 4.0 * divinity.item.military +
         1.5 * divinity.item.victory_points +
         0.3 * divinity.item.coins +
         (divinity.item.scientific_symbol > 0 ? 8.0 : 0.0);
}

int DivinityActivationCost(const DuelStateData& data, Player player,
                           std::int16_t id,
                           const MaterialPlacement& placement) {
  int printed_cost = placement.position + 2;
  if (data.tracks.game_start_player == player) {
    printed_cost = 9 - placement.position;
  }
  return rules::PantheonActivationCost(
      data, player, printed_cost, id == 16,
      OfferingDiscount(data, player));
}

double PantheonStrength(const DuelStateData& data, Player player) {
  double value = 0.8 * OfferingDiscount(data, player);
  const int coins = std::max(0, data.players[player].coins);
  double best1 = 0.0, best2 = 0.0;
  for (std::int16_t id = 1;
       id <= static_cast<std::int16_t>(generated::kDivinities.size());
       ++id) {
    const MaterialIndex material =
        Material(MaterialKind::kDivinity, id);
    const MaterialPlacement& placement = data.materials[material];
    const double divinity_value =
        DivinityValue(generated::kDivinities[id - 1]);
    if (OwnedBy(data, material, player)) {
      value += divinity_value;
      continue;
    }
    if (placement.zone != Zone::kPantheon ||
        !HasFlag(placement, MaterialFlag::kFaceUp)) {
      continue;
    }
    const int cost =
        DivinityActivationCost(data, player, id, placement);
    const int deficit = std::max(0, cost - coins);
    const double access = 1.0 / (1.0 + 0.45 * deficit);
    const double contrib = 0.14 * access * divinity_value;
    if (contrib > best1) {
      best2 = best1;
      best1 = contrib;
    } else if (contrib > best2) {
      best2 = contrib;
    }
  }
  value += best1 + best2;
  return value;
}

double ConspiracyValue(const DuelStateData& data, Player player) {
  double value = 0;
  for (std::int16_t id = 1; id <= 16; ++id) {
    const std::optional<MaterialIndex> material =
        ToMaterialIndex({MaterialKind::kConspiracy, id});
    if (!material) continue;
    const MaterialPlacement& placement = data.materials[*material];
    if (placement.owner != player) continue;
    if (HasFlag(placement, MaterialFlag::kTriggered)) continue;
    if (placement.zone == Zone::kPlayerArea) value += 1.5;
    if (placement.zone == Zone::kConspiracyFoundation) value += 2.5;
    if (HasFlag(placement, MaterialFlag::kPrepared)) value += 2.0;
  }
  return value;
}

double WonderPotential(const generated::WonderData& wonder) {
  double value = 1.5 * wonder.item.victory_points +
                 0.35 * wonder.item.coins +
                 3.8 * wonder.item.military +
                 0.40 * wonder.opponent_coin_loss +
                 (wonder.extra_turn ? 6.5 : 0.0) +
                 (wonder.item.resource_choice_mask != 0 ? 4.5 : 0.0);
  if (wonder.discard_opponent_building !=
      generated::BuildingType::kNone) {
    value += 3.5;
  }
  if (wonder.progress_token_from_box) value += 6.0;
  switch (wonder.item.id) {
    case 5:   // Mausoleum (free build from discard)
      value += 4.5;
      break;
    case 13:  // Sanctuary
      value += 3.5;
      break;
    case 14:  // Divine Theater
      value += 3.0;
      break;
    case 15:  // Curia Julia
      value += 3.0;
      break;
    case 16:  // Knossos
      value += 4.5;
      break;
    default:
      break;
  }
  return value;
}

int EstimatedWonderCost(const DuelStateData& data, Player player,
                        const generated::WonderData& wonder) {
  const std::array<int, 5> production =
      rules::ProducedResources(data, player);
  const std::array<int, 5> opponent_production =
      rules::ProducedResources(data, 1 - player);
  std::array<int, 5> fixed_prices;
  fixed_prices.fill(100);
  int choice_brown = 0;
  int choice_grey = 0;
  for (std::int16_t id = 1;
       id <= static_cast<std::int16_t>(generated::kBuildings.size());
       ++id) {
    if (!ConstructedBy(
            data, Material(MaterialKind::kBuilding, id), player)) {
      continue;
    }
    const generated::BuildingData& building =
        generated::kBuildings[id - 1];
    for (std::size_t resource = 0; resource < 5; ++resource) {
      const int fixed =
          building.fixed_price_resources.values[resource + 1];
      if (fixed > 0) {
        fixed_prices[resource] =
            std::min(fixed_prices[resource], fixed);
      }
    }
    const std::uint16_t mask = building.item.resource_choice_mask;
    if ((mask & 0b001110U) != 0) ++choice_brown;
    if ((mask & 0b110000U) != 0) ++choice_grey;
  }
  for (std::int16_t id = 1; id <= 16; ++id) {
    if (!ConstructedBy(data, Material(MaterialKind::kWonder, id), player)) {
      continue;
    }
    const std::uint16_t mask = generated::kWonders[id - 1].item.resource_choice_mask;
    if ((mask & 0b001110U) != 0) ++choice_brown;
    if ((mask & 0b110000U) != 0) ++choice_grey;
  }

  int cost = wonder.item.cost[generated::Resource::kCoin];
  std::array<int, 5> prices{};
  std::array<int, 5> shortages{};
  for (std::size_t r = 0; r < 5; ++r) {
    shortages[r] = std::max(
        0, static_cast<int>(wonder.item.cost.values[r + 1]) - production[r]);
    prices[r] = std::min(fixed_prices[r], 2 + opponent_production[r]);
  }
  // Greedily apply choice wildcards to the most expensive shortages.
  while (choice_brown > 0) {
    int best_r = -1;
    for (int r = 0; r < 3; ++r) {
      if (shortages[r] > 0 && (best_r < 0 || prices[r] > prices[best_r])) {
        best_r = r;
      }
    }
    if (best_r < 0) break;
    --shortages[best_r];
    --choice_brown;
  }
  while (choice_grey > 0) {
    int best_r = -1;
    for (int r = 3; r < 5; ++r) {
      if (shortages[r] > 0 && (best_r < 0 || prices[r] > prices[best_r])) {
        best_r = r;
      }
    }
    if (best_r < 0) break;
    --shortages[best_r];
    --choice_grey;
  }
  for (std::size_t r = 0; r < 5; ++r) {
    cost += shortages[r] * prices[r];
  }
  return cost;
}

double WonderValue(const DuelStateData& data, Player player) {
  double value = 0;
  const int coins = std::max(0, data.players[player].coins);
  const bool can_build_more = TotalConstructedWonders(data) < 7;
  for (std::int16_t id = 1; id <= 16; ++id) {
    const MaterialIndex material = Material(MaterialKind::kWonder, id);
    const MaterialPlacement& placement = data.materials[material];
    if (placement.owner != player ||
        placement.zone != Zone::kPlayerArea) {
      continue;
    }
    const generated::WonderData& wonder =
        generated::kWonders[id - 1];
    if (HasFlag(placement, MaterialFlag::kConstructed)) {
      value += 3.5 + 1.5 * wonder.item.victory_points +
               1.2 * ChoiceResourceCount(
                         wonder.item.resource_choice_mask);
      if (id == 15) value += 2.5;
    } else if (can_build_more) {
      const int cost = EstimatedWonderCost(data, player, wonder);
      // Smoothly reward low resource-cost (synergy with owning brown/grey!)
      // and avoid discontinuous coin-threshold cliffs.
      const double cost_factor = 1.0 / (1.0 + 0.14 * cost);
      const int deficit = std::max(0, cost - coins);
      const double cash_factor = 1.0 / (1.0 + 0.12 * deficit);
      value += (0.55 * cost_factor + 0.06 * cash_factor) *
               WonderPotential(wonder);
    }
  }
  return value;
}

double BuildingCardValue(const DuelStateData& data, Player player,
                         MaterialIndex material,
                         const rules::PaymentPlan& payment) {
  const std::optional<MaterialRef> ref = ToMaterialRef(material);
  if (!ref || ref->kind != MaterialKind::kBuilding) return 0;
  const generated::BuildingData& building =
      generated::kBuildings[ref->id - 1];
  const int age = data.tracks.age;
  const double econ_scale = AgeEconScale(age);
  const double vp_mult = (age >= 3) ? 2.4 : (age == 2 ? 1.5 : 1.0);
  const std::array<int, 5> own = rules::ProducedResources(data, player);

  double value = vp_mult * building.item.victory_points +
                 3.5 * building.item.military +
                 0.35 * building.item.coins +
                 (building.item.scientific_symbol > 0 ? 5.5 : 0.0);
  for (std::size_t r = 0; r < 5; ++r) {
    const int add = building.resources.values[r + 1];
    if (add > 0) {
      const bool is_grey = (r >= 3);
      const double gain = ResourceScarcityValue(own[r] + add, is_grey) -
                          ResourceScarcityValue(own[r], is_grey);
      value += econ_scale * gain;
    }
    if (building.fixed_price_resources.values[r + 1] > 0) {
      value += econ_scale * (own[r] == 0 ? 4.0 : 1.8);
    }
  }
  if (building.item.resource_choice_mask != 0) {
    value += econ_scale * 5.0;
  }
  if (building.coins_per_building_type != generated::BuildingType::kNone) {
    value += 0.35 * building.coins_per_building_amount *
             rules::BuiltBuildingCount(data, player,
                                       building.coins_per_building_type);
  }
  if (building.coins_per_wonder > 0) {
    int own_wonders = 0;
    for (std::int16_t wid = 1; wid <= 16; ++wid) {
      if (ConstructedBy(data, Material(MaterialKind::kWonder, wid), player)) {
        ++own_wonders;
      }
    }
    value += 0.35 * building.coins_per_wonder * own_wonders;
  }
  if (!data.has_pantheon() && building.age == 4) {
    if (building.guild_reward_wonders) {
      std::array<int, 2> wcounts{};
      for (std::int16_t wid = 1; wid <= 16; ++wid) {
        for (Player c = 0; c < 2; ++c) {
          if (ConstructedBy(data, Material(MaterialKind::kWonder, wid), c)) {
            ++wcounts[c];
          }
        }
      }
      value += vp_mult * (2 * std::max(wcounts[0], wcounts[1])) + 1.5;
    }
    if (building.guild_reward_coin_triplets) {
      const int c0 = std::max(0, data.players[0].coins) / 3;
      const int c1 = std::max(0, data.players[1].coins) / 3;
      value += vp_mult * std::max(c0, c1) + 1.5;
    }
    if (building.guild_reward_building_types_mask != 0) {
      std::array<int, 2> mcounts{};
      for (int t = static_cast<int>(generated::BuildingType::kBrown);
           t <= static_cast<int>(generated::BuildingType::kSenator); ++t) {
        if ((building.guild_reward_building_types_mask & (1U << t)) == 0) {
          continue;
        }
        const auto btype = static_cast<generated::BuildingType>(t);
        mcounts[0] += rules::BuiltBuildingCount(data, 0, btype);
        mcounts[1] += rules::BuiltBuildingCount(data, 1, btype);
      }
      const int best_match = std::max(mcounts[0], mcounts[1]);
      value += (0.35 + vp_mult) * best_match + 1.5;
    }
  } else if (data.has_pantheon() && building.age == 6) {
    int own_temples = 0;
    for (std::int16_t bid = 87; bid <= 91; ++bid) {
      if (ConstructedBy(data, Material(MaterialKind::kBuilding, bid), player)) {
        ++own_temples;
      }
    }
    const int marginal_vp =
        own_temples == 0 ? 5 : (own_temples == 1 ? 7 : (own_temples == 2 ? 9 : 0));
    value += vp_mult * marginal_vp;
  }
  if (data.has_agora()) {
    if (building.subtype == generated::BuildingSubtype::kPolitician) {
      value += 3.2;
    }
    if (building.subtype == generated::BuildingSubtype::kConspirator) {
      value += 2.5;
    }
  }
  if (payment.chain_free) value += 2.0;
  const int coins = std::max(0, data.players[player].coins);
  const int deficit = std::max(0, payment.coin_cost - coins);
  value -= 0.25 * payment.coin_cost + 0.35 * deficit;
  return value;
}

double CardAccessStrength(
    const DuelStateData& data, Player player,
    const std::vector<MaterialIndex>& available,
    const PaymentOutlook& payments) {
  if (available.empty()) return 0;
  double best = 0;
  double total = 0;
  for (std::size_t index = 0; index < available.size(); ++index) {
    const double value =
        BuildingCardValue(data, player, available[index],
                          payments.plans[index]);
    best = std::max(best, value);
    total += value;
  }
  return best + 0.20 * total / available.size() +
         0.30 * std::min<std::size_t>(available.size(), 5);
}

double ThreatProgress(int progress, int victory) {
  if (progress >= victory) return 1.25;
  if (progress == victory - 1) return 1;
  if (progress == victory - 2) return 0.4;
  return 0.08 * static_cast<double>(progress) / victory;
}

int OrientedConflict(const DuelStateData& data) {
  if (data.tracks.game_start_player == 0) {
    return data.tracks.conflict_position;
  }
  if (data.tracks.game_start_player == 1) {
    return -data.tracks.conflict_position;
  }
  return 0;
}

double MinervaValueForPlayerZero(const DuelStateData& data) {
  if (!data.has_pantheon() || !data.tracks.minerva_position ||
      (data.tracks.game_start_player != 0 &&
       data.tracks.game_start_player != 1)) {
    return 0;
  }
  const int token = *data.tracks.minerva_position;
  const int conflict = data.tracks.conflict_position;
  if (token == conflict) return 0;
  const bool protects_player_zero =
      data.tracks.game_start_player == 0 ? token < conflict
                                         : token > conflict;
  const double proximity =
      1.0 / std::max(1, std::abs(token - conflict));
  return (protects_player_zero ? 1.0 : -1.0) *
         (4.0 + 4.0 * proximity);
}

double NonAgoraMilitaryTokenPressureForPlayerZero(const DuelStateData& data) {
  if (data.has_agora() ||
      (data.tracks.game_start_player != 0 &&
       data.tracks.game_start_player != 1)) {
    return 0.0;
  }
  const int c = OrientedConflict(data);
  const std::size_t p0_t2 = data.tracks.game_start_player == 0 ? 2 : 1;
  const std::size_t p0_t5 = data.tracks.game_start_player == 0 ? 3 : 0;
  const std::size_t p1_t2 = data.tracks.game_start_player == 0 ? 1 : 2;
  const std::size_t p1_t5 = data.tracks.game_start_player == 0 ? 0 : 3;
  const int c0 = std::max(0, data.players[0].coins);
  const int c1 = std::max(0, data.players[1].coins);
  double bonus = 0.0;
  if (data.tracks.military_tokens[p0_t2] == MilitaryTokenState::kAvailable && c < 3) {
    bonus += 0.65 * std::min(2, c1) / static_cast<double>(3 - c);
  }
  if (data.tracks.military_tokens[p0_t5] == MilitaryTokenState::kAvailable && c < 6) {
    bonus += 0.65 * std::min(5, c1) / static_cast<double>(6 - c);
  }
  if (data.tracks.military_tokens[p1_t2] == MilitaryTokenState::kAvailable && c > -3) {
    bonus -= 0.65 * std::min(2, c0) / static_cast<double>(c + 3);
  }
  if (data.tracks.military_tokens[p1_t5] == MilitaryTokenState::kAvailable && c > -6) {
    bonus -= 0.65 * std::min(5, c0) / static_cast<double>(c + 6);
  }
  return bonus;
}

EvaluationBreakdown PlayerZeroValue(const DuelStateData& data) {
  EvaluationBreakdown value;
  if (data.terminal.reason != TerminalReason::kNone &&
      data.terminal.reason != TerminalReason::kDraw) {
    value.terminal = data.terminal.winner == 0 ? 100000 : -100000;
  }

  const int conflict = OrientedConflict(data);
  const int science0 = rules::DistinctScientificSymbols(data, 0);
  const int science1 = rules::DistinctScientificSymbols(data, 1);
  double political_threat = 0.0;
  if (data.has_agora()) {
    const int chambers0 = CountControlledChambers(data, 0);
    const int chambers1 = CountControlledChambers(data, 1);
    political_threat =
        ThreatProgress(chambers0, 6) - ThreatProgress(chambers1, 6);
  }
  value.immediate_threat =
      8000 *
      ClampUnit(
          ThreatProgress(std::max(0, conflict), 9) -
          ThreatProgress(std::max(0, -conflict), 9) +
          ThreatProgress(science0, 6) -
          ThreatProgress(science1, 6) +
          political_threat);

  const std::vector<MaterialIndex> available =
      rules::AvailableDraftBuildings(data, data.tracks.age);
  const PaymentOutlook payments0 =
      BuildPaymentOutlook(data, 0, available);
  const PaymentOutlook payments1 =
      BuildPaymentOutlook(data, 1, available);
  // Smooth tanh economy curve (~3.0 points per raw econ unit near 0, no premature clipping).
  value.economy =
      95.0 * std::tanh(
                 (EconomyStrength(data, 0, payments0) -
                  EconomyStrength(data, 1, payments1)) /
                 32.0);

  const double military_position =
      static_cast<double>(conflict) / 9.0;
  value.military =
      75 * std::copysign(
               std::pow(std::abs(military_position), 1.7),
               military_position) +
      MinervaValueForPlayerZero(data) +
      NonAgoraMilitaryTokenPressureForPlayerZero(data);
  value.science =
      90.0 * std::tanh(
                 (ScienceStrength(data, 0) -
                  ScienceStrength(data, 1)) /
                 28.0);
  value.politics =
      data.has_agora()
          ? 70.0 * std::tanh(
                       (PoliticsStrength(data, 0) -
                        PoliticsStrength(data, 1)) /
                       24.0)
          : 0.0;

  value.pantheon =
      data.has_pantheon()
          ? 45.0 * std::tanh(
                       (PantheonStrength(data, 0) -
                        PantheonStrength(data, 1)) /
                       20.0)
          : 0.0;
  value.conspiracy =
      data.has_agora()
          ? 40.0 * std::tanh(
                       (ConspiracyValue(data, 0) -
                        ConspiracyValue(data, 1)) /
                       10.0)
          : 0.0;
  value.wonders =
      65.0 * std::tanh(
                 (WonderValue(data, 0) -
                  WonderValue(data, 1)) /
                 22.0);

  // Determine who ACTUALLY owns the next pyramid turn (do NOT mistake a mid-turn
  // follow-up sub-node like kChooseConspiratorAction / kPlaceInfluence for an extra turn!).
  Player next_turn_player = data.current.actor;
  if (data.current.kind != NodeKind::kPlayerTurn && data.pending_turn.has_value()) {
    next_turn_player = data.pending_turn->extra_turn
                           ? data.pending_turn->actor
                           : (1 - data.pending_turn->actor);
  }
  if (next_turn_player == 0) {
    value.tempo = 12;
    value.card_access =
        1.1 * CardAccessStrength(
                  data, 0, available, payments0);
  } else if (next_turn_player == 1) {
    value.tempo = -12;
    value.card_access =
        -1.1 * CardAccessStrength(
                   data, 1, available, payments1);
  }
  value.victory_points =
      30.0 * std::tanh(
                 static_cast<double>(rules::CivilianScore(data, 0) -
                                     rules::CivilianScore(data, 1)) /
                 50.0);
  return value;
}

EvaluationBreakdown Negate(EvaluationBreakdown value) {
  value.terminal = -value.terminal;
  value.immediate_threat = -value.immediate_threat;
  value.economy = -value.economy;
  value.military = -value.military;
  value.science = -value.science;
  value.politics = -value.politics;
  value.pantheon = -value.pantheon;
  value.conspiracy = -value.conspiracy;
  value.wonders = -value.wonders;
  value.tempo = -value.tempo;
  value.card_access = -value.card_access;
  value.victory_points = -value.victory_points;
  return value;
}

}

double EvaluationBreakdown::Total() const {
  const std::array<double, 12> values{{
      terminal, immediate_threat, economy, military, science, politics,
      pantheon, conspiracy, wonders, tempo, card_access, victory_points,
  }};
  double total = 0;
  for (double value : values) {
    if (!std::isfinite(value)) {
      throw std::runtime_error("duel heuristic produced a non-finite value");
    }
    total += value;
  }
  return total;
}

EvaluationBreakdown DuelHeuristic::EvaluateState(
    const DuelState& state, Player player) const {
  if (player != 0 && player != 1) {
    throw std::invalid_argument("duel heuristic player must be zero or one");
  }
  EvaluationBreakdown value = PlayerZeroValue(state.data_);
  return player == 0 ? value : Negate(value);
}

bool DuelHeuristic::HasImmediateWinPotential(
    const DuelState& state, Player player) const {
  if (player != 0 && player != 1) {
    throw std::invalid_argument("duel heuristic player must be zero or one");
  }
  const DuelStateData& data = state.data_;
  if (data.tracks.age == 0) return false;
  if (data.tracks.age == 3 ||
      data.current.kind != NodeKind::kPlayerTurn ||
      data.current.actor != player ||
      data.tracks.game_start_player == kInvalidPlayer) {
    return true;
  }
  if (OwnedBy(data, Material(MaterialKind::kProgress, 9), player) ||
      (data.has_agora() &&
       (rules::ControlsDecree(data, player, 16) ||
        IsUnconstructedWonder(data, 13, player))) ||
      (data.has_pantheon() && IsUnconstructedWonder(data, 16, player))) {
    return true;
  }

  const int conflict =
      player == data.tracks.game_start_player
          ? data.tracks.conflict_position
          : -data.tracks.conflict_position;
  const int military_gain =
      (data.has_agora() && DecreeInPlay(data, 9)) ? 8 : 4;
  const bool military = conflict + military_gain >= 9;
  const bool science =
      rules::DistinctScientificSymbols(data, player) + 3 >= 6;
  const bool politics =
      data.has_agora() &&
      (CountControlledChambers(data, player) + 3 >= 6);
  return military || science || politics;
}

}
