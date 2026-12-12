#ifndef SEVEN_WONDERS_DUEL_CPP_GAME_DUEL_RULES_H_
#define SEVEN_WONDERS_DUEL_CPP_GAME_DUEL_RULES_H_

#include <array>
#include <optional>
#include <tuple>
#include <vector>

#include "swd_core.h"

namespace board_ai::sevenwondersduel::core::rules {

struct PaymentPlan {
  int coin_cost = 0;
  int trade_cost = 0;
  bool chain_free = false;
  std::vector<generated::Resource> choice_resources;
  generated::Resource ignored_cost = generated::Resource::kCount;
  friend bool operator==(const PaymentPlan& a, const PaymentPlan& b) {
    return std::tie(a.coin_cost, a.trade_cost, a.chain_free, a.choice_resources, a.ignored_cost) == std::tie(b.coin_cost, b.trade_cost, b.chain_free, b.choice_resources, b.ignored_cost);
  }
  friend bool operator!=(const PaymentPlan& a, const PaymentPlan& b) { return !(a == b); }
};

std::vector<PaymentPlan> MinimumPaymentPlans(const DuelStateData& data,
                                             Player player,
                                             MaterialIndex target);
PaymentPlan MinimumPayment(const DuelStateData& data, Player player,
                           MaterialIndex target);
std::optional<Player> DecreeController(const DuelStateData& data,
                                       std::int16_t id);
bool ControlsDecree(const DuelStateData& data, Player player,
                    std::int16_t id);
int PantheonActivationCost(const DuelStateData& data, Player player,
                           int printed_cost, bool gate, int offering_discount);
int PantheonActivationCost(const DuelStateData& data, Player player,
                           MaterialIndex divinity,
                           Span<const MaterialIndex> offerings);
std::vector<MaterialIndex> AvailableDraftBuildings(const DuelStateData& data,
                                                   int age);
bool HasDraftBuildings(const DuelStateData& data, int age);
int BuiltBuildingCount(const DuelStateData& data, Player player,
                       generated::BuildingType type);
int BuiltWonderCount(const DuelStateData& data);
int DistinctScientificSymbols(const DuelStateData& data, Player player);
std::array<int, 5> ProducedResources(const DuelStateData& data,
                                     Player player);
std::array<int, 10> ScoreCategories(const DuelStateData& data,
                                    Player player);
bool ControlsAllSenateChambers(const DuelStateData& data, Player player);
int CivilianScore(const DuelStateData& data, Player player);
int BlueVictoryPoints(const DuelStateData& data, Player player);

} // namespace board_ai::sevenwondersduel::core::rules

#endif
