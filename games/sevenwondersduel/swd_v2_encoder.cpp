#include "swd_v2_encoder.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <sstream>

#include "core/swd_core_rules.h"
#include "swd_belief.h"
#include "swd_v2_belief.h"

namespace board_ai::sevenwondersduel {

namespace {

using namespace core;
using namespace core::generated;

constexpr int kF = SevenWondersDuelV2TokenEncoder::kHeaderDim;  // 7

inline float clamp01(float v) { return std::max(0.0f, std::min(1.0f, v)); }

inline float* push_token(std::vector<float>& out, int entity_id, int anchor_idx,
                         int token_type, bool has_pos = false, int px = 0, int py = 0) {
  const std::size_t off = out.size();
  out.resize(off + SevenWondersDuelV2TokenEncoder::kTokenDim, 0.0f);
  float* t = out.data() + off;
  t[0] = 1.0f;
  t[1] = static_cast<float>(entity_id);
  t[2] = (anchor_idx >= 0) ? static_cast<float>(anchor_idx + 1) : 0.0f;
  t[3] = static_cast<float>(token_type);
  t[4] = has_pos ? 1.0f : 0.0f;
  t[5] = static_cast<float>(px);
  t[6] = static_cast<float>(py);
  return t;
}

inline void set_rel(float* t, int key, int l0 = 0, int l1 = 0, int l2 = 0, int l3 = 0) {
  t[SevenWondersDuelV2TokenEncoder::kRelKeyCol] = static_cast<float>(key);
  t[SevenWondersDuelV2TokenEncoder::kRelLinkCol + 0] = static_cast<float>(l0);
  t[SevenWondersDuelV2TokenEncoder::kRelLinkCol + 1] = static_cast<float>(l1);
  t[SevenWondersDuelV2TokenEncoder::kRelLinkCol + 2] = static_cast<float>(l2);
  t[SevenWondersDuelV2TokenEncoder::kRelLinkCol + 3] = static_cast<float>(l3);
}

inline int spendable_coins(const DuelStateData& d, int p) {
  return d.players[p].coins + d.players[p].astarte_coins;
}

inline int pantheon_base_cost(const DuelStateData& d, int space, int player) {
  return (player == d.tracks.game_start_player) ? (9 - space) : (space + 2);
}

inline MaterialIndex mat_idx(MaterialKind kind, std::int16_t id) {
  return static_cast<MaterialIndex>(kMaterialOffsets[static_cast<std::size_t>(kind)] + (id - 1));
}
inline bool is_owned_by(const DuelStateData& d, MaterialIndex m, Player p) {
  return d.materials[m].zone == Zone::kPlayerArea && d.materials[m].owner == p;
}
inline bool is_constructed_wonder(const DuelStateData& d, MaterialIndex m, Player p) {
  return is_owned_by(d, m, p) &&
         (d.materials[m].flags & static_cast<MaterialFlags>(MaterialFlag::kConstructed)) != 0;
}
inline int military_vp(const DuelStateData& d, Player p) {
  const int c = d.tracks.conflict_position;
  if (c == 0) return 0;
  const Player ben = c > 0 ? d.tracks.game_start_player : 1 - d.tracks.game_start_player;
  if (p != ben) return 0;
  const int dist = std::abs(c);
  return dist >= 6 ? 10 : dist >= 3 ? 5 : 2;
}

// Live 10-category unrealized score breakdown across all 4 expansion modes.
std::array<int, 10> compute_live_score_categories(const DuelStateData& data, Player player) {
  std::array<int, 10> scores{};
  constexpr std::size_t kBTCount = static_cast<std::size_t>(BuildingType::kSenator) + 1;
  std::array<int, 2> wonder_counts{};
  std::array<std::array<int, kBTCount>, 2> building_counts{};
  int grand_temple_count = 0;

  for (std::int16_t id = 1; id <= static_cast<std::int16_t>(kWonders.size()); ++id) {
    const MaterialIndex m = mat_idx(MaterialKind::kWonder, id);
    for (Player city = 0; city < 2; ++city) {
      if (is_constructed_wonder(data, m, city)) {
        ++wonder_counts[static_cast<std::size_t>(city)];
        if (city == player) scores[5] += kWonders[static_cast<std::size_t>(id - 1)].item.victory_points;
      }
    }
  }
  for (std::int16_t id = 1; id <= static_cast<std::int16_t>(kBuildings.size()); ++id) {
    const BuildingData& b = kBuildings[static_cast<std::size_t>(id - 1)];
    const MaterialIndex m = mat_idx(MaterialKind::kBuilding, id);
    for (Player city = 0; city < 2; ++city) {
      if (is_owned_by(data, m, city)) {
        ++building_counts[static_cast<std::size_t>(city)][static_cast<std::size_t>(b.type)];
        if (city == player) {
          if (b.age == 6) ++grand_temple_count;
          switch (b.type) {
            case BuildingType::kBlue: scores[0] += b.item.victory_points; break;
            case BuildingType::kGreen: scores[1] += b.item.victory_points; break;
            case BuildingType::kYellow: scores[2] += b.item.victory_points; break;
            case BuildingType::kPurple: scores[3] += b.item.victory_points; break;
            default: break;
          }
        }
      }
    }
  }
  for (std::int16_t id = 1; id <= static_cast<std::int16_t>(kBuildings.size()); ++id) {
    const MaterialIndex m = mat_idx(MaterialKind::kBuilding, id);
    if (!is_owned_by(data, m, player)) continue;
    const BuildingData& b = kBuildings[static_cast<std::size_t>(id - 1)];
    if (b.guild_reward_wonders) {
      scores[3] += 2 * std::max(wonder_counts[0], wonder_counts[1]);
    }
    if (b.guild_reward_coin_triplets) {
      scores[3] += std::max(data.players[0].coins / 3, data.players[1].coins / 3);
    }
    if (b.guild_reward_building_types_mask != 0) {
      int c0 = 0, c1 = 0;
      for (std::size_t t = 0; t < kBTCount; ++t) {
        if ((b.guild_reward_building_types_mask & (1U << t)) != 0) {
          c0 += building_counts[0][t];
          c1 += building_counts[1][t];
        }
      }
      scores[3] += std::max(c0, c1);
    }
  }
  scores[3] += grand_temple_count >= 3 ? 21 : grand_temple_count == 2 ? 12 : grand_temple_count == 1 ? 5 : 0;

  if (data.has_pantheon()) {
    for (std::int16_t id = 1; id <= static_cast<std::int16_t>(kDivinities.size()); ++id) {
      if (is_owned_by(data, mat_idx(MaterialKind::kDivinity, id), player)) {
        scores[4] += kDivinities[static_cast<std::size_t>(id - 1)].item.victory_points;
      }
    }
    scores[4] += data.players[static_cast<std::size_t>(player)].astarte_coins;
  }

  int progress_count = 0;
  for (std::int16_t id = 1; id <= static_cast<std::int16_t>(kProgressTokens.size()); ++id) {
    if (is_owned_by(data, mat_idx(MaterialKind::kProgress, id), player)) {
      ++progress_count;
      scores[6] += kProgressTokens[static_cast<std::size_t>(id - 1)].victory_points;
    }
  }
  if (is_owned_by(data, mat_idx(MaterialKind::kProgress, 6), player)) {
    scores[6] += 3 * progress_count;
  }
  if (data.has_pantheon() && is_owned_by(data, mat_idx(MaterialKind::kProgress, 13), player)) {
    int tok = 0;
    for (std::int16_t id = 1; id <= static_cast<std::int16_t>(kMythologyTokens.size()); ++id) {
      if (is_owned_by(data, mat_idx(MaterialKind::kMythology, id), player)) ++tok;
    }
    for (std::int16_t id = 1; id <= static_cast<std::int16_t>(kOfferingTokens.size()); ++id) {
      if (is_owned_by(data, mat_idx(MaterialKind::kOffering, id), player)) ++tok;
    }
    scores[6] += 2 * tok;
  }
  scores[7] = data.players[static_cast<std::size_t>(player)].coins / 3;
  scores[8] = military_vp(data, player);
  if (data.has_agora()) {
    constexpr std::array<int, 6> chamber_points{{1, 2, 3, 3, 2, 1}};
    for (std::size_t c = 0; c < 6; ++c) {
      if (data.senate_influence[static_cast<std::size_t>(player)][c] >
          data.senate_influence[static_cast<std::size_t>(1 - player)][c]) {
        scores[9] += chamber_points[c];
      }
    }
  }
  return scores;
}

struct GuildEval {
  int imm_coins = 0;
  int live_vp = 0;
  int my_units = 0;
  int opp_units = 0;
  int rel_id = 0;
};

// Exact Base Guild (67..73) immediate coin gain, live VP, per-city target counts, and RelationBias id.
inline GuildEval evaluate_base_guild(const DuelStateData& d, std::int16_t bid, int me,
                                     const std::array<int, 2>& built_wonders) {
  GuildEval g{};
  if (bid < 67 || bid > 73) return g;
  const int opp = 1 - me;
  const BuildingData& bd = kBuildings[static_cast<std::size_t>(bid - 1)];
  g.rel_id = SevenWondersDuelV2TokenEncoder::kRelGuildTargetBase + (bid - 67);
  if (bd.guild_reward_wonders) {
    g.my_units = built_wonders[static_cast<std::size_t>(me)];
    g.opp_units = built_wonders[static_cast<std::size_t>(opp)];
    g.live_vp = 2 * std::max(g.my_units, g.opp_units);
  } else if (bd.guild_reward_coin_triplets) {
    g.my_units = std::max(0, static_cast<int>(d.players[me].coins)) / 3;
    g.opp_units = std::max(0, static_cast<int>(d.players[opp].coins)) / 3;
    g.live_vp = std::max(g.my_units, g.opp_units);
  } else if (bd.guild_reward_building_types_mask != 0) {
    constexpr std::size_t kBTCount = static_cast<std::size_t>(BuildingType::kSenator) + 1;
    for (std::size_t t = 1; t < kBTCount; ++t) {
      if ((bd.guild_reward_building_types_mask & (1U << t)) != 0) {
        g.my_units += rules::BuiltBuildingCount(d, me, static_cast<BuildingType>(t));
        g.opp_units += rules::BuiltBuildingCount(d, opp, static_cast<BuildingType>(t));
      }
    }
    g.imm_coins = std::max(g.my_units, g.opp_units);
    g.live_vp = g.imm_coins;
  }
  return g;
}

inline int guild_target_rel_for_building_type(BuildingType bt) {
  constexpr int kBase = SevenWondersDuelV2TokenEncoder::kRelGuildTargetBase;
  switch (bt) {
    case BuildingType::kYellow: return kBase + 0;  // 108 (#67 Merchants)
    case BuildingType::kBrown:
    case BuildingType::kGrey: return kBase + 1;    // 109 (#68 Shipowners)
    case BuildingType::kBlue: return kBase + 3;    // 111 (#70 Magistrates)
    case BuildingType::kGreen: return kBase + 4;   // 112 (#71 Scientists)
    case BuildingType::kRed: return kBase + 6;     // 114 (#73 Tacticians)
    default: return 0;
  }
}

inline void top_two_cost_resource_rels(const ResourceAmounts& cost, int& r0, int& r1) {
  r0 = 0;
  r1 = 0;
  int best0 = 0, best1 = 0;
  for (int r = 1; r <= 5; ++r) {
    int c = cost.values[static_cast<std::size_t>(r)];
    if (c > best0) {
      best1 = best0;
      r1 = r0;
      best0 = c;
      r0 = SevenWondersDuelV2TokenEncoder::kRelResourceBase + (r - 1);
    } else if (c > best1) {
      best1 = c;
      r1 = SevenWondersDuelV2TokenEncoder::kRelResourceBase + (r - 1);
    }
  }
}

inline int primary_produced_resource_rel(const BuildingData& bd) {
  for (int r = 1; r <= 5; ++r) {
    if (bd.resources.values[static_cast<std::size_t>(r)] > 0) {
      return SevenWondersDuelV2TokenEncoder::kRelResourceBase + (r - 1);
    }
  }
  return 0;
}

inline int building_rel_key(const DuelStateData& d, std::int16_t bid) {
  const BuildingData& bd = kBuildings[static_cast<std::size_t>(bid - 1)];
  if (bd.age == 4 && bid >= 67 && bid <= 73) {
    return SevenWondersDuelV2TokenEncoder::kRelGuildTargetBase + (bid - 67);
  }
  if (bd.age == 6) {
    return SevenWondersDuelV2TokenEncoder::kRelGuildTargetBase + 7;  // 115: GrandTemple
  }
  if (bd.type == BuildingType::kSenator && bd.senate_section >= 1 && bd.senate_section <= 3) {
    return SevenWondersDuelV2TokenEncoder::kRelBuildingBase + (bid - 1);
  }
  if (bd.type == BuildingType::kBrown || bd.type == BuildingType::kGrey) {
    const int pr = primary_produced_resource_rel(bd);
    if (pr > 0) return pr;
  } else if (bd.type == BuildingType::kYellow) {
    const MaterialIndex b_off =
        static_cast<MaterialIndex>(kMaterialOffsets[static_cast<std::size_t>(MaterialKind::kBuilding)]);
    bool has_any_downstream_chain = false;
    for (int bi = 0; bi < 91; ++bi) {
      if (kBuildings[bi].linked_building == bid &&
          d.materials[b_off + static_cast<MaterialIndex>(bi)].zone != Zone::kExcluded) {
        has_any_downstream_chain = true;
        break;
      }
    }
    if (!has_any_downstream_chain) {
      for (int r = 1; r <= 5; ++r) {
        if (bd.fixed_price_resources.values[static_cast<std::size_t>(r)] > 0) {
          return SevenWondersDuelV2TokenEncoder::kRelResourceBase + (r - 1);
        }
      }
    }
  }
  return SevenWondersDuelV2TokenEncoder::kRelBuildingBase + (bid - 1);
}

inline bool is_visible_to(const MaterialPlacement& pl, int perspective) {
  return (pl.known_to & KnownToPlayer(perspective)) != 0;
}

inline int relative_owner(int owner, int perspective) {
  if (owner == perspective) return 1;
  if (owner == 1 - perspective) return -1;
  return 0;
}

// Agora 25/25/23 pyramid slot coordinates (matches BGA Draftpool::$agoraAges).
constexpr int kAge1AgoraSlots[25] = {1105, 1107, 1109, 1204, 1206, 1208, 1210, 1303, 1305,
                                     1307, 1309, 1311, 1402, 1404, 1406, 1408, 1410, 1412,
                                     1501, 1503, 1505, 1507, 1509, 1511, 1513};
constexpr int kAge2AgoraSlots[25] = {2101, 2103, 2105, 2107, 2109, 2111, 2113, 2202, 2204,
                                     2206, 2208, 2210, 2212, 2303, 2305, 2307, 2309, 2311,
                                     2404, 2406, 2408, 2410, 2505, 2507, 2509};
constexpr int kAge3AgoraSlots[23] = {3106, 3108, 3205, 3207, 3209, 3304, 3306, 3308, 3310,
                                     3403, 3405, 3407, 3409, 3411, 3504, 3506, 3508, 3510,
                                     3605, 3607, 3609, 3706, 3708};

// Non-Agora 20/20/20 pyramid slot coordinates (matches BGA Draftpool::$ages, incl. Age 3 waist 3404, 3408).
constexpr int kAge1BaseSlots[20] = {1105, 1107, 1204, 1206, 1208, 1303, 1305, 1307, 1309, 1402,
                                    1404, 1406, 1408, 1410, 1501, 1503, 1505, 1507, 1509, 1511};
constexpr int kAge2BaseSlots[20] = {2101, 2103, 2105, 2107, 2109, 2111, 2202, 2204, 2206, 2208,
                                    2210, 2303, 2305, 2307, 2309, 2404, 2406, 2408, 2505, 2507};
constexpr int kAge3BaseSlots[20] = {3105, 3107, 3204, 3206, 3208, 3303, 3305, 3307, 3309, 3404,
                                    3408, 3503, 3505, 3507, 3509, 3604, 3606, 3608, 3705, 3707};

inline int draft_pos_for_slot(int age, int slot, bool has_agora) {
  if (has_agora) {
    if (age == 1 && slot >= 0 && slot < 25) return kAge1AgoraSlots[slot];
    if (age == 2 && slot >= 0 && slot < 25) return kAge2AgoraSlots[slot];
    if (age == 3 && slot >= 0 && slot < 23) return kAge3AgoraSlots[slot];
  } else {
    if (age == 1 && slot >= 0 && slot < 20) return kAge1BaseSlots[slot];
    if (age == 2 && slot >= 0 && slot < 20) return kAge2BaseSlots[slot];
    if (age == 3 && slot >= 0 && slot < 20) return kAge3BaseSlots[slot];
  }
  return -1;
}

inline int slot_for_draft_pos(int age, int pos, bool has_agora) {
  const int* arr = nullptr;
  int n = 0;
  if (has_agora) {
    arr = (age == 1) ? kAge1AgoraSlots : ((age == 2) ? kAge2AgoraSlots : ((age == 3) ? kAge3AgoraSlots : nullptr));
    n = (age == 3) ? 23 : 25;
  } else {
    arr = (age == 1) ? kAge1BaseSlots : ((age == 2) ? kAge2BaseSlots : ((age == 3) ? kAge3BaseSlots : nullptr));
    n = 20;
  }
  if (!arr) return -1;
  for (int i = 0; i < n; ++i) {
    if (arr[i] == pos) return i;
  }
  return -1;
}

}  // namespace

SevenWondersDuelV2TokenEncoder::SevenWondersDuelV2TokenEncoder() {
  layout_.variable_tokens = true;
  layout_.token_positions = true;
  layout_.token_dim = kTokenDim;
  layout_.num_token_types = kNumTokenTypes;
  layout_.num_entity_ids = kNumEntityIds;
  layout_.num_pointer_heads = kNumPointerHeads;
  layout_.num_anchor_ids = kNumAnchors;
  layout_.relation_key_column = kRelKeyCol;
  layout_.relation_link_column = kRelLinkCol;
  layout_.relation_link_count = kRelLinkCount;
  layout_.relation_max_id = kRelMaxId;
  layout_.graph_sparse_mask = false;
  layout_.global_token_types = 3;  // kTokGlobal, kTokDecision, kTokPlayer

  layout_.action_token.assign(static_cast<std::size_t>(kActionSpace), -1);
  layout_.action_head.assign(static_cast<std::size_t>(kActionSpace), -1);
  layout_.anchor_action.assign(static_cast<std::size_t>(kNumAnchors * kNumPointerHeads), -1);

  auto bind = [&](int anchor_idx, int head, ActionId a) {
    layout_.anchor_action[static_cast<std::size_t>(anchor_idx * kNumPointerHeads + head)] = a;
  };

  bind(kAnchorGlobal, 0, atom::kConfirm);
  bind(kAnchorGlobal, 1, atom::kConspiratorPlace);
  bind(kAnchorGlobal, 2, atom::kConspire);

  for (int m = 0; m < sevenwondersduel::kMaterialCount; ++m) {
    bind(kAnchorMaterialBase + m, 0, atom::kEntityBase + m);
  }
  const int b_offset = static_cast<int>(kMaterialOffsets[static_cast<std::size_t>(MaterialKind::kBuilding)]);
  for (int b = 0; b < atom::kBuildingCount; ++b) {
    bind(kAnchorMaterialBase + b_offset + b, 1, atom::kDiscardBase + b);
    bind(kAnchorMaterialBase + b_offset + b, 2, atom::kWonderMatBase + b);
    bind(kAnchorMaterialBase + b_offset + b, 3, atom::kConspMatBase + b);
  }
  for (int c = 0; c < 6; ++c) {
    bind(kAnchorChamberBase + c, 0, atom::kChamberBase + c);
    bind(kAnchorChamberBase + c, 1, atom::kChamberAltBase + c);
  }
  for (int s = 0; s < 6; ++s) {
    bind(kAnchorPantheonBase + s, 0, atom::kPantheonSlotBase + s);
  }
  bind(kAnchorPlayerBase + 0, 0, atom::kStartPlayerBase + 0);
  bind(kAnchorPlayerBase + 1, 0, atom::kStartPlayerBase + 1);
}

void SevenWondersDuelV2TokenEncoder::encode_features(
    const IGameState& masked_state, int perspective_player,
    const IBeliefTracker* tracker, std::vector<float>* out) const {
  out->clear();
  out->reserve(120 * kTokenDim);

  const auto& st = checked_cast<SevenWondersDuelState>(masked_state);
  const DuelStateData& d = st.synced_core().Data();
  const int me = perspective_player;
  const int opp = 1 - me;
  const bool has_pantheon = d.has_pantheon();
  const bool has_agora = d.has_agora();

  const int cur_age = d.tracks.age;
  const int display_age = (cur_age == 0) ? 1 : cur_age;
  std::vector<MaterialIndex> board_cards;
  board_cards.reserve(25);
  std::array<std::pair<int, int>, sevenwondersduel::kMaterialCount> card_rc{};
  int discarded_buildings_cnt = 0;
  for (MaterialIndex m = 0; m < sevenwondersduel::kMaterialCount; ++m) {
    const auto& pl = d.materials[m];
    if (pl.zone == Zone::kExcluded) continue;
    const auto ref = ToMaterialRef(m);
    if (!ref || ref->kind != MaterialKind::kBuilding) continue;
    if (pl.zone == Zone::kDraftPool) {
      if (auto dp = DecodeDraftPosition(pl.position, has_agora)) {
        if (dp->age == display_age) {
          board_cards.push_back(m);
          card_rc[m] = {dp->row, dp->column};
        }
      }
    } else if (pl.zone == Zone::kDiscard) {
      ++discarded_buildings_cnt;
    }
  }

  std::array<int, 4000> pos_myth_type{};
  std::array<bool, 4000> pos_has_offering{};
  std::array<int, 4000> pos_offering_disc{};
  std::array<std::array<bool, 6>, 2> player_has_myth{};
  std::array<int, 2> player_myth_count{};
  std::array<int, 2> player_offering_discount{};
  int board_myth_or_off_left = 0;
  if (has_pantheon) {
    for (MaterialIndex m = 0; m < sevenwondersduel::kMaterialCount; ++m) {
      const auto& pl = d.materials[m];
      if (pl.zone == Zone::kExcluded) continue;
      const auto ref = ToMaterialRef(m);
      if (!ref) continue;
      if (pl.zone == Zone::kBoard) {
        if (ref->kind == MaterialKind::kMythology) {
          ++board_myth_or_off_left;
          const int dp = draft_pos_for_slot(1, pl.position, has_agora);
          if (dp >= 0 && dp < 4000) {
            pos_myth_type[static_cast<std::size_t>(dp)] = kMythologyTokens[ref->id - 1].type;
          }
        } else if (ref->kind == MaterialKind::kOffering) {
          ++board_myth_or_off_left;
          const int dp = draft_pos_for_slot(2, pl.position, has_agora);
          if (dp >= 0 && dp < 4000) {
            pos_has_offering[static_cast<std::size_t>(dp)] = true;
            pos_offering_disc[static_cast<std::size_t>(dp)] =
                is_visible_to(pl, me) ? kOfferingTokens[ref->id - 1].discount : 0;
          }
        }
      } else if (pl.zone == Zone::kPlayerArea && (pl.owner == 0 || pl.owner == 1)) {
        if (ref->kind == MaterialKind::kMythology) {
          const int mt = kMythologyTokens[ref->id - 1].type;
          if (mt >= 1 && mt <= 5) {
            player_has_myth[static_cast<std::size_t>(pl.owner)][static_cast<std::size_t>(mt)] = true;
          }
          ++player_myth_count[static_cast<std::size_t>(pl.owner)];
        } else if (ref->kind == MaterialKind::kOffering) {
          player_offering_discount[static_cast<std::size_t>(pl.owner)] +=
              kOfferingTokens[ref->id - 1].discount;
        }
      }
    }
  }

  std::array<int, 6> div_deck_counts{};
  std::array<int, 15> unseen_div_pool{};
  std::array<int, 6> unseen_div_by_type{};
  const MaterialIndex div_off =
      static_cast<MaterialIndex>(kMaterialOffsets[static_cast<std::size_t>(MaterialKind::kDivinity)]);
  if (has_pantheon) {
    for (int di = 0; di < 15; ++di) {
      const auto& pl = d.materials[div_off + di];
      if (pl.zone == Zone::kExcluded) continue;
      const int dt = kDivinities[static_cast<std::size_t>(di)].type;
      if (pl.zone == Zone::kDeck && dt >= 1 && dt <= 5) {
        ++div_deck_counts[static_cast<std::size_t>(dt)];
      }
      if (!is_visible_to(pl, me) && dt >= 1 && dt <= 5) {
        unseen_div_pool[static_cast<std::size_t>(di)] = 1;
        ++unseen_div_by_type[static_cast<std::size_t>(dt)];
      }
    }
  }

  const MaterialIndex co_off =
      static_cast<MaterialIndex>(kMaterialOffsets[static_cast<std::size_t>(MaterialKind::kConspiracy)]);
  int consp_deck_size = 0;
  int max_consp_deck_pos = 1;
  std::array<int, 16> unseen_consp_pool{};
  int unseen_consp_pool_sz = 0;
  if (has_agora) {
    for (int c = 0; c < 16; ++c) {
      const auto& pl = d.materials[co_off + c];
      if (pl.zone == Zone::kExcluded) continue;
      if (pl.zone == Zone::kDeck) {
        ++consp_deck_size;
        if (pl.position > max_consp_deck_pos) max_consp_deck_pos = pl.position;
      }
      if (!is_visible_to(pl, me)) {
        unseen_consp_pool[static_cast<std::size_t>(c)] = 1;
        ++unseen_consp_pool_sz;
      }
    }
  }

  const auto avail_vec = (cur_age >= 1 && cur_age <= 3) ? rules::AvailableDraftBuildings(d, cur_age)
                                                        : std::vector<MaterialIndex>{};
  std::array<bool, sevenwondersduel::kMaterialCount> is_exposed{};
  for (MaterialIndex m : avail_vec) is_exposed[m] = true;

  std::array<int, sevenwondersduel::kMaterialCount> covered_by_cnt{};
  std::array<int, sevenwondersduel::kMaterialCount> covers_cnt{};
  for (MaterialIndex a : board_cards) {
    auto [ra, ca] = card_rc[a];
    for (MaterialIndex b : board_cards) {
      if (a == b) continue;
      auto [rb, cb] = card_rc[b];
      if (rb == ra + 1 && std::abs(cb - ca) == 1) {
        ++covered_by_cnt[a];
        ++covers_cnt[b];
      }
    }
  }

  std::array<int, sevenwondersduel::kMaterialCount> sole_unlocks_cnt{};
  std::array<int, sevenwondersduel::kMaterialCount> sole_unlocks_facedown{};
  std::array<bool, sevenwondersduel::kMaterialCount> sole_unlocks_token{};
  for (MaterialIndex a : board_cards) {
    if (covered_by_cnt[a] != 1) continue;
    auto [ra, ca] = card_rc[a];
    const int pa = d.materials[a].position;
    const bool a_has_tok =
        (pa >= 0 && pa < 4000) &&
        (pos_myth_type[static_cast<std::size_t>(pa)] != 0 || pos_has_offering[static_cast<std::size_t>(pa)]);
    for (MaterialIndex b : board_cards) {
      if (a == b) continue;
      auto [rb, cb] = card_rc[b];
      if (rb == ra + 1 && std::abs(cb - ca) == 1) {
        ++sole_unlocks_cnt[b];
        if (!is_visible_to(d.materials[a], me)) ++sole_unlocks_facedown[b];
        if (a_has_tok) sole_unlocks_token[b] = true;
      }
    }
  }

  int unseen_age_shields = 0;
  std::array<int, 8> unseen_age_sci{};
  std::array<int, 5> unseen_res{};
  int unseen_yellow = 0;
  int unseen_pol = 0;
  int unseen_consp_bldg = 0;
  int unseen_endgame_cards = 0;
  int facedown_base_on_board = 0;
  int facedown_senators_on_board = 0;
  const MaterialIndex b_off =
      static_cast<MaterialIndex>(kMaterialOffsets[static_cast<std::size_t>(MaterialKind::kBuilding)]);
  for (int i = 0; i < atom::kBuildingCount; ++i) {
    const auto& pl = d.materials[b_off + i];
    if (pl.zone == Zone::kExcluded) continue;
    const auto& bd = kBuildings[static_cast<std::size_t>(i)];
    if (!is_visible_to(pl, me) &&
        (bd.age == display_age || (display_age == 3 && (bd.age == 4 || bd.age == 6)))) {
      unseen_age_shields += bd.item.military;
      const int sym = bd.item.scientific_symbol;
      if (sym >= 1 && sym <= 7) ++unseen_age_sci[static_cast<std::size_t>(sym)];
      for (int r = 1; r <= 5; ++r) {
        if (bd.resources.values[static_cast<std::size_t>(r)] > 0) ++unseen_res[static_cast<std::size_t>(r - 1)];
      }
      if (bd.type == BuildingType::kYellow) ++unseen_yellow;
      if (bd.subtype == BuildingSubtype::kPolitician) ++unseen_pol;
      if (bd.subtype == BuildingSubtype::kConspirator) ++unseen_consp_bldg;
    }
    if (!is_visible_to(pl, me) && (!has_pantheon ? bd.age == 4 : bd.age == 6)) {
      ++unseen_endgame_cards;
    }
  }
  for (MaterialIndex m : board_cards) {
    if (!is_visible_to(d.materials[m], me)) {
      const auto& bd = kBuildings[static_cast<std::size_t>(m - b_off)];
      if (bd.age <= 4 || bd.age == 6) ++facedown_base_on_board;
      else if (bd.age == 5) ++facedown_senators_on_board;
    }
  }

  // Belief marginals (V2 unified tracker, V1 fallback, or exact uniform prior for zero Phase 1->2 OOD)
  const auto* bt_v2 = dynamic_cast<const SevenWondersDuelV2BeliefTracker*>(tracker);
  const auto* bt_v1 = bt_v2 ? nullptr : dynamic_cast<const SevenWondersDuelBeliefTracker*>(tracker);
  std::array<float, 16> belief_consp_marginals{};
  std::array<std::array<float, kSwdV2DivinityClasses>, 6> belief_pantheon_marginals{};
  bool has_learned_consp = false;
  bool has_learned_pantheon = false;
  if (bt_v2) {
    if (has_agora) has_learned_consp = bt_v2->get_conspiracy_marginals(me, &belief_consp_marginals);
    if (has_pantheon) has_learned_pantheon = bt_v2->get_pantheon_slot_marginals(me, &belief_pantheon_marginals);
  } else if (bt_v1 && has_agora) {
    has_learned_consp = bt_v1->get_marginals(me, &belief_consp_marginals);
  }

  int opp_hidden_consp_cnt = 0;
  if (has_agora) {
    for (int c = 0; c < 16; ++c) {
      const auto& pl = d.materials[co_off + c];
      if (pl.zone == Zone::kExcluded) continue;
      if (!is_visible_to(pl, me) && pl.zone == Zone::kPlayerArea && pl.owner == opp &&
          (pl.flags & static_cast<MaterialFlags>(MaterialFlag::kTriggered)) == 0) {
        ++opp_hidden_consp_cnt;
      }
    }
    if (!has_learned_consp && opp_hidden_consp_cnt > 0 && unseen_consp_pool_sz > 0) {
      const float p_unif = clamp01(static_cast<float>(opp_hidden_consp_cnt) /
                                   static_cast<float>(unseen_consp_pool_sz));
      for (int c = 0; c < 16; ++c) {
        belief_consp_marginals[static_cast<std::size_t>(c)] =
            unseen_consp_pool[static_cast<std::size_t>(c)] ? p_unif : 0.0f;
      }
    }
  }

  int hidden_pantheon_slots = 0;
  if (has_pantheon) {
    for (int s = 0; s < 6; ++s) {
      const int space = s + 1;
      for (int di = 0; di < 15; ++di) {
        const auto& pl = d.materials[div_off + di];
        if (pl.zone == Zone::kPantheon && pl.position == space) {
          if (!is_visible_to(pl, me)) {
            ++hidden_pantheon_slots;
            const int dt = kDivinities[static_cast<std::size_t>(di)].type;
            if (!has_learned_pantheon && dt >= 1 && dt <= 5 && unseen_div_by_type[static_cast<std::size_t>(dt)] > 0) {
              const float p_u = 1.0f / static_cast<float>(unseen_div_by_type[static_cast<std::size_t>(dt)]);
              for (int cand = 0; cand < 15; ++cand) {
                if (kDivinities[static_cast<std::size_t>(cand)].type == dt && unseen_div_pool[static_cast<std::size_t>(cand)]) {
                  belief_pantheon_marginals[static_cast<std::size_t>(s)][static_cast<std::size_t>(cand)] = p_u;
                }
              }
            }
          }
          break;
        }
      }
    }
  }

  const auto me_res = rules::ProducedResources(d, me);
  const auto opp_res = rules::ProducedResources(d, opp);
  const int me_sci = rules::DistinctScientificSymbols(d, me);
  const int opp_sci = rules::DistinctScientificSymbols(d, opp);
  const int me_vp = rules::CivilianScore(d, me);
  const int opp_vp = rules::CivilianScore(d, opp);
  const int built_wonders_total = rules::BuiltWonderCount(d);
  const int rem_wonder_slots = std::max(0, 7 - built_wonders_total);

  std::array<int, 2> built_wonders_p{};
  std::array<int, 2> unbuilt_wonders_p{};
  std::array<int, 2> built_guilds_p{};
  std::array<int, 2> built_gt_p{};
  std::array<int, 2> unrealized_wonder_vp{};
  std::array<int, 2> unrealized_grand_temple_vp{};
  std::array<int, 2> unrealized_guild_vp{};
  std::array<int, 2> unrealized_aux_vp{};
  const MaterialIndex w_off =
      static_cast<MaterialIndex>(kMaterialOffsets[static_cast<std::size_t>(MaterialKind::kWonder)]);
  std::array<bool, 2> has_theology_p{
      is_owned_by(d, mat_idx(MaterialKind::kProgress, 9), 0),
      is_owned_by(d, mat_idx(MaterialKind::kProgress, 9), 1)};
  std::array<bool, 2> p_unbuilt_wonder{};
  std::array<bool, 2> p_built_wonder{};
  for (int p = 0; p < 2; ++p) {
    for (MaterialIndex m = w_off; m < w_off + 16; ++m) {
      const auto& pl = d.materials[m];
      if (pl.zone != Zone::kPlayerArea || pl.owner != p) continue;
      if ((pl.flags & static_cast<MaterialFlags>(MaterialFlag::kConstructed)) != 0) {
        ++built_wonders_p[static_cast<std::size_t>(p)];
        p_built_wonder[static_cast<std::size_t>(p)] = true;
      } else {
        ++unbuilt_wonders_p[static_cast<std::size_t>(p)];
        p_unbuilt_wonder[static_cast<std::size_t>(p)] = true;
      }
    }
    for (int gid = 67; gid <= 73; ++gid) {
      if (is_owned_by(d, b_off + (gid - 1), p)) ++built_guilds_p[static_cast<std::size_t>(p)];
    }
    for (int gid = 87; gid <= 91; ++gid) {
      if (is_owned_by(d, b_off + (gid - 1), p)) ++built_gt_p[static_cast<std::size_t>(p)];
    }
  }

  std::array<bool, 2> p_has_blue{};
  std::array<bool, 2> p_has_yellow{};
  std::array<bool, 2> p_has_green{};
  std::array<bool, 2> p_has_brown_grey{};
  bool has_row1_non_senator = false;
  if (has_agora) {
    for (int bi = 0; bi < 91; ++bi) {
      const auto& bpl = d.materials[b_off + static_cast<MaterialIndex>(bi)];
      if (bpl.zone == Zone::kPlayerArea && (bpl.owner == 0 || bpl.owner == 1) &&
          ((bpl.flags & static_cast<MaterialFlags>(MaterialFlag::kConstructed)) != 0)) {
        const BuildingType bt = kBuildings[bi].type;
        if (bt == BuildingType::kBlue) p_has_blue[bpl.owner] = true;
        else if (bt == BuildingType::kYellow) p_has_yellow[bpl.owner] = true;
        else if (bt == BuildingType::kGreen) p_has_green[bpl.owner] = true;
        else if (bt == BuildingType::kBrown || bt == BuildingType::kGrey) p_has_brown_grey[bpl.owner] = true;
      }
    }
    for (MaterialIndex bm : board_cards) {
      const auto [r, c] = card_rc[bm];
      if (r == 1 && is_visible_to(d.materials[bm], me) && kBuildings[bm - b_off].type != BuildingType::kSenator) {
        has_row1_non_senator = true;
        break;
      }
    }
  }

  auto consp_has_valid_target = [&](int cid, int act_p) -> bool {
    const int tgt_p = 1 - act_p;
    if (cid == 1) return (built_wonders_total < 7) && p_unbuilt_wonder[tgt_p];
    if (cid == 2) return d.players[tgt_p].coins > 0;
    if (cid == 3) return p_has_blue[tgt_p];
    if (cid == 4) return p_has_yellow[tgt_p];
    if (cid == 7) return has_row1_non_senator;
    if (cid == 11) return !avail_vec.empty();
    if (cid == 13) return p_has_brown_grey[tgt_p];
    if (cid == 14) return (p_has_blue[0] && p_has_blue[1]) || (p_has_green[0] && p_has_green[1]);
    if (cid == 16) return p_built_wonder[tgt_p];
    return true;
  };

  // =========================================================================
  // 0. Unified Order-Independent Shared Budget Planner (Layer 2 & Layer 3)
  // =========================================================================
  enum class CandKind : int {
    kWonder = 0,
    kDraftCard = 1,
    kPantheonSlot = 2,
    kConspiracy = 3,
  };
  struct CandItem {
    int player = 0;
    CandKind kind = CandKind::kWonder;
    int mat_or_slot_id = 0;
    int coin_cost = 0;
    bool uses_offering = false;
    int needs_picks = 0;
    int needs_stall_turn = 0;
    bool requires_extra_future_turn = false;
    bool gives_extra_turn = false;
    bool is_prepared = false;
    float raw_score = 0.0f;
    float vp_equiv = 0.0f;
  };

  std::array<int, 2> rem_coins{spendable_coins(d, 0), spendable_coins(d, 1)};
  std::array<int, 2> rem_off_disc = player_offering_discount;
  int rem_global_wonders = rem_wonder_slots;
  const int cur_age_num = display_age;
  std::array<int, 2> rem_picks{};
  std::array<bool, 2> can_act{};
  std::array<int, 2> rem_stall_turns{};
  for (int p = 0; p < 2; ++p) {
    int cur_age_picks = 0;
    if (!board_cards.empty()) {
      const int n_cards = static_cast<int>(board_cards.size());
      cur_age_picks = (d.current.actor == p) ? ((n_cards + 1) / 2) : (n_cards / 2);
    }
    if (cur_age_num == 1) rem_picks[static_cast<std::size_t>(p)] = cur_age_picks + 20;
    else if (cur_age_num == 2) rem_picks[static_cast<std::size_t>(p)] = cur_age_picks + 10;
    else rem_picks[static_cast<std::size_t>(p)] = cur_age_picks;

    can_act[static_cast<std::size_t>(p)] =
        (rem_picks[static_cast<std::size_t>(p)] > 0) || (!board_cards.empty() && d.current.actor == p);
    rem_stall_turns[static_cast<std::size_t>(p)] = !can_act[static_cast<std::size_t>(p)]
        ? 0
        : (cur_age_num >= 3 ? rem_picks[static_cast<std::size_t>(p)] : 6);
  }

  std::array<bool, sevenwondersduel::kMaterialCount> wonder_in_plan{};
  std::array<float, sevenwondersduel::kMaterialCount> wonder_vp_equiv{};
  std::array<std::array<bool, sevenwondersduel::kMaterialCount>, 2> draft_in_plan{};
  std::array<std::array<float, sevenwondersduel::kMaterialCount>, 2> draft_est_vp{};
  std::array<std::array<bool, 6>, 2> slot_in_plan{};
  std::array<std::array<float, 6>, 2> div_vp_equiv{};
  std::array<bool, 16> consp_in_plan{};
  std::array<float, 16> consp_vp_equiv{};
  std::array<int, 2> planned_god_stalls{};
  std::array<int, 2> planned_prepared_consp_stalls{};
  std::array<int, 2> planned_wonders_p{};
  std::array<int, 2> planned_gt_p{};
  std::array<int, 2> planned_guild_vp_p{};
  std::array<int, 2> planned_consp_vp_p{};
  std::array<int, 2> planned_wonder_vp_p{};

  std::vector<CandItem> cands;
  cands.reserve(64);

  // 1) Unbuilt Wonders (visible to me)
  if (rem_global_wonders > 0) {
    for (MaterialIndex m = w_off; m < w_off + 16; ++m) {
      const auto& pl = d.materials[m];
      if (pl.zone != Zone::kPlayerArea || (pl.owner != 0 && pl.owner != 1)) continue;
      if ((pl.flags & static_cast<MaterialFlags>(MaterialFlag::kConstructed)) != 0) continue;
      if (!is_visible_to(pl, me)) continue;
      const int p = pl.owner;
      const auto& wd = kWonders[m - w_off];
      const int wo_cost = rules::MinimumPayment(d, p, m).coin_cost;
      const float vp_eq = static_cast<float>(wd.item.victory_points) +
                          static_cast<float>(wd.item.military) * 1.5f +
                          static_cast<float>(wd.item.coins) / 3.0f +
                          static_cast<float>(wd.opponent_coin_loss) / 3.0f +
                          (wd.discard_opponent_building != BuildingType::kNone ? 2.5f : 0.0f) +
                          (wd.progress_token_from_box ? 3.5f : 0.0f) +
                          ((wd.extra_turn || has_theology_p[static_cast<std::size_t>(p)]) ? 3.0f : 0.0f);
      wonder_vp_equiv[m] = vp_eq;
      CandItem ci{};
      ci.player = p;
      ci.kind = CandKind::kWonder;
      ci.mat_or_slot_id = static_cast<int>(m);
      ci.coin_cost = wo_cost;
      ci.needs_picks = 1;
      ci.gives_extra_turn = (wd.extra_turn || has_theology_p[static_cast<std::size_t>(p)]);
      ci.vp_equiv = vp_eq;
      ci.raw_score = vp_eq - 0.35f * static_cast<float>(wo_cost);
      cands.push_back(ci);
    }
  }

  // 2) Exposed visible pyramid cards
  for (MaterialIndex m : board_cards) {
    if (!is_exposed[m]) continue;
    const auto& pl = d.materials[m];
    if (!is_visible_to(pl, me)) continue;
    const auto ref = ToMaterialRef(m);
    if (!ref || ref->kind != MaterialKind::kBuilding) continue;
    const auto& bd = kBuildings[ref->id - 1];
    int res_units = 0;
    for (int r = 1; r <= 5; ++r) res_units += bd.resources.values[static_cast<std::size_t>(r)];
    if (bd.item.resource_choice_mask != 0) ++res_units;

    for (int p = 0; p < 2; ++p) {
      const int coin_cost = rules::MinimumPayment(d, p, m).coin_cost;
      const GuildEval ge_p = (bd.age == 4) ? evaluate_base_guild(d, ref->id, p, built_wonders_p) : GuildEval{};
      const int dyn_c =
          bd.item.coins + bd.coins_per_wonder * built_wonders_p[static_cast<std::size_t>(p)] +
          (bd.coins_per_building_type != BuildingType::kNone
               ? bd.coins_per_building_amount * rules::BuiltBuildingCount(d, p, bd.coins_per_building_type)
               : 0) +
          ge_p.imm_coins;
      int live_bonus = 0;
      if (bd.age == 4) {
        live_bonus = ge_p.live_vp;
      } else if (bd.age == 6) {
        const int pgt = built_gt_p[static_cast<std::size_t>(p)];
        live_bonus = (pgt >= 2) ? 9 : ((pgt == 1) ? 7 : 5);
      }
      const float est_p = static_cast<float>(bd.item.victory_points) +
                          static_cast<float>(bd.item.military) * 1.5f +
                          static_cast<float>(dyn_c) / 3.0f +
                          static_cast<float>(res_units) * 2.0f +
                          static_cast<float>(live_bonus);
      draft_est_vp[static_cast<std::size_t>(p)][m] = est_p;

      CandItem ci{};
      ci.player = p;
      ci.kind = CandKind::kDraftCard;
      ci.mat_or_slot_id = static_cast<int>(m);
      ci.coin_cost = coin_cost;
      ci.needs_picks = 1;
      ci.vp_equiv = est_p;
      ci.raw_score = est_p - 0.35f * static_cast<float>(coin_cost);
      cands.push_back(ci);
    }
  }

  // 3) Occupied Pantheon slots
  if (has_pantheon) {
    for (int s = 0; s < 6; ++s) {
      const int space = s + 1;
      for (MaterialIndex m = div_off; m < div_off + 16; ++m) {
        const auto& pl = d.materials[m];
        if (pl.zone == Zone::kPantheon && pl.position == space) {
          const bool known_to_me = is_visible_to(pl, me);
          const auto& dd = kDivinities[m - div_off];
          const int mult = (known_to_me && dd.type == 6) ? 2 : 1;
          const float vp_eq = known_to_me
              ? (static_cast<float>(dd.item.victory_points) +
                 static_cast<float>(dd.item.military) * 1.5f +
                 static_cast<float>(dd.item.coins) / 3.0f +
                 (dd.item.scientific_symbol == 2 ? 3.5f : 0.0f) +
                 (dd.type == 6 ? 4.0f : 1.0f))
              : 5.0f;
          for (int p = 0; p < 2; ++p) {
            div_vp_equiv[static_cast<std::size_t>(p)][static_cast<std::size_t>(s)] = vp_eq;
            const int pre_off = std::max(
                0, pantheon_base_cost(d, space, p) * mult -
                       (is_constructed_wonder(d, mat_idx(MaterialKind::kWonder, 15), p) ? 2 : 0));
            const int est_net = std::max(0, pre_off - player_offering_discount[static_cast<std::size_t>(p)]);
            CandItem ci{};
            ci.player = p;
            ci.kind = CandKind::kPantheonSlot;
            ci.mat_or_slot_id = s;
            ci.coin_cost = pre_off;
            ci.uses_offering = true;
            ci.needs_stall_turn = 1;
            ci.vp_equiv = vp_eq;
            ci.raw_score = vp_eq - 0.35f * static_cast<float>(est_net);
            cands.push_back(ci);
          }
          break;
        }
      }
    }
  }

  // 4) Visible untriggered Conspiracies in Zone::kPlayerArea
  if (has_agora) {
    for (MaterialIndex m = co_off; m < co_off + 16; ++m) {
      const auto& pl = d.materials[m];
      if (pl.zone != Zone::kPlayerArea || (pl.owner != 0 && pl.owner != 1)) continue;
      if ((pl.flags & static_cast<MaterialFlags>(MaterialFlag::kTriggered)) != 0) continue;
      if (!is_visible_to(pl, me)) continue;
      const int p = pl.owner;
      const int tgt_p = 1 - p;
      const int cid = static_cast<int>(m - co_off) + 1;
      if (!consp_has_valid_target(cid, p)) continue;

      float vp_eq = 4.0f;
      if (cid == 1) vp_eq = 5.0f;
      else if (cid == 2) vp_eq = static_cast<float>((static_cast<int>(d.players[tgt_p].coins) + 1) / 2) / 3.0f;
      else if (cid == 6) vp_eq = 3.0f;
      else if (cid == 12) {
        const int gain = 12 - static_cast<int>(d.senate_reserve[p]);
        const int loss = std::min<int>(d.players[tgt_p].coins, 12 - static_cast<int>(d.senate_reserve[tgt_p]));
        vp_eq = static_cast<float>(gain + loss) / 3.0f;
      } else if (cid == 16) vp_eq = 6.0f;
      else if (cid == 3 || cid == 4 || cid == 10 || cid == 11) vp_eq = 3.5f;

      if (vp_eq <= 0.0f) continue;
      consp_vp_equiv[static_cast<std::size_t>(cid - 1)] = vp_eq;
      const bool prepared = (pl.flags & static_cast<MaterialFlags>(MaterialFlag::kPrepared)) != 0;
      CandItem ci{};
      ci.player = p;
      ci.kind = CandKind::kConspiracy;
      ci.mat_or_slot_id = static_cast<int>(m);
      ci.coin_cost = 0;
      ci.needs_picks = prepared ? 0 : 1;
      ci.needs_stall_turn = 1;
      ci.requires_extra_future_turn = !prepared;
      ci.is_prepared = prepared;
      ci.vp_equiv = vp_eq;
      ci.raw_score = vp_eq;
      cands.push_back(ci);
    }
  }

  std::sort(cands.begin(), cands.end(), [&](const CandItem& a, const CandItem& b) {
    if (std::abs(a.raw_score - b.raw_score) > 1e-6f) return a.raw_score > b.raw_score;
    if (a.coin_cost != b.coin_cost) return a.coin_cost < b.coin_cost;
    if (static_cast<int>(a.kind) != static_cast<int>(b.kind)) {
      return static_cast<int>(a.kind) < static_cast<int>(b.kind);
    }
    if (a.mat_or_slot_id != b.mat_or_slot_id) return a.mat_or_slot_id < b.mat_or_slot_id;
    const int ta = (a.player == d.current.actor) ? 0 : 1;
    const int tb = (b.player == d.current.actor) ? 0 : 1;
    return ta < tb;
  });

  std::array<bool, sevenwondersduel::kMaterialCount> card_taken{};
  std::array<bool, 6> slot_taken{};
  std::array<int, 2> planned_extra_turns{};
  for (const auto& c : cands) {
    const std::size_t pu = static_cast<std::size_t>(c.player);
    if (rem_picks[pu] < c.needs_picks) continue;
    if (rem_stall_turns[pu] < c.needs_stall_turn) continue;
    if (c.requires_extra_future_turn && cur_age_num >= 3) {
      if ((rem_picks[pu] - c.needs_picks) < 1 && planned_extra_turns[pu] <= 0) continue;
    }

    int cash_needed = c.coin_cost;
    int off_used = 0;
    if (c.uses_offering) {
      off_used = std::min(rem_off_disc[pu], c.coin_cost);
      cash_needed = c.coin_cost - off_used;
    }
    if (rem_coins[pu] < cash_needed) continue;

    if (c.kind == CandKind::kWonder) {
      if (rem_global_wonders < 1) continue;
      --rem_global_wonders;
      wonder_in_plan[static_cast<std::size_t>(c.mat_or_slot_id)] = true;
      ++planned_wonders_p[pu];
      planned_wonder_vp_p[pu] +=
          kWonders[static_cast<std::size_t>(c.mat_or_slot_id) - w_off].item.victory_points;
      if (c.gives_extra_turn) {
        ++planned_extra_turns[pu];
        if (static_cast<int>(board_cards.size()) >= 2 || cur_age_num < 3) {
          ++rem_stall_turns[pu];
        }
      }
    } else if (c.kind == CandKind::kDraftCard) {
      const MaterialIndex bm = static_cast<MaterialIndex>(c.mat_or_slot_id);
      if (card_taken[bm]) continue;
      card_taken[bm] = true;
      draft_in_plan[pu][bm] = true;
      const auto ref = ToMaterialRef(bm);
      if (ref && ref->kind == MaterialKind::kBuilding) {
        const auto& bd = kBuildings[ref->id - 1];
        if (bd.age == 6) ++planned_gt_p[pu];
        else if (bd.age == 4) {
          planned_guild_vp_p[pu] += evaluate_base_guild(d, ref->id, c.player, built_wonders_p).live_vp;
        }
      }
    } else if (c.kind == CandKind::kPantheonSlot) {
      if (slot_taken[static_cast<std::size_t>(c.mat_or_slot_id)]) continue;
      slot_taken[static_cast<std::size_t>(c.mat_or_slot_id)] = true;
      slot_in_plan[pu][static_cast<std::size_t>(c.mat_or_slot_id)] = true;
      ++planned_god_stalls[pu];
    } else if (c.kind == CandKind::kConspiracy) {
      const int cid_idx = c.mat_or_slot_id - static_cast<int>(co_off);
      if (consp_in_plan[static_cast<std::size_t>(cid_idx)]) continue;
      consp_in_plan[static_cast<std::size_t>(cid_idx)] = true;
      planned_consp_vp_p[pu] += static_cast<int>(std::lround(c.vp_equiv));
      if (c.is_prepared) ++planned_prepared_consp_stalls[pu];
    }

    rem_coins[pu] -= cash_needed;
    rem_off_disc[pu] -= off_used;
    rem_picks[pu] -= c.needs_picks;
    rem_stall_turns[pu] -= c.needs_stall_turn;
  }

  for (int p = 0; p < 2; ++p) {
    const std::size_t pu = static_cast<std::size_t>(p);
    unrealized_wonder_vp[pu] = planned_wonder_vp_p[pu];
    if (has_pantheon) {
      const int built_gt = built_gt_p[pu];
      const int cur_gt_vp = built_gt >= 3 ? 21 : built_gt == 2 ? 12 : built_gt == 1 ? 5 : 0;
      const int pot_gt = std::min(3, built_gt + planned_gt_p[pu]);
      const int pot_gt_vp = pot_gt >= 3 ? 21 : pot_gt == 2 ? 12 : pot_gt == 1 ? 5 : 0;
      unrealized_grand_temple_vp[pu] = std::max(0, pot_gt_vp - cur_gt_vp);
      if (is_owned_by(d, mat_idx(MaterialKind::kProgress, 13), p)) {
        unrealized_aux_vp[pu] += std::min(6, board_myth_or_off_left);
      }
    }
    unrealized_aux_vp[pu] += planned_consp_vp_p[pu];
  }

  // Base Guild (67..73) unrealized VP: future growth on owned Guilds + planned unowned Age III Guild live_vp!
  if (!has_pantheon) {
    const int proj_max_w = std::min(4, std::max(
        built_wonders_p[0] + planned_wonders_p[0],
        built_wonders_p[1] + planned_wonders_p[1]));
    const int rem_color_growth = (display_age < 3) ? (3 - display_age) : (static_cast<int>(board_cards.size()) / 8);
    for (int p = 0; p < 2; ++p) {
      int owned_growth = 0;
      for (std::int16_t gid = 67; gid <= 73; ++gid) {
        const MaterialIndex gm = b_off + (gid - 1);
        const auto& gpl = d.materials[gm];
        if (gpl.zone == Zone::kExcluded) continue;
        if (is_owned_by(d, gm, p)) {
          if (gid == 69) {
            owned_growth += 2 * std::max(0, proj_max_w - std::max(built_wonders_p[0], built_wonders_p[1]));
          } else if (gid != 72) {
            owned_growth += rem_color_growth;
          }
        }
      }
      unrealized_guild_vp[static_cast<std::size_t>(p)] =
          owned_growth + planned_guild_vp_p[static_cast<std::size_t>(p)];
    }
  }

  // Non-Agora military coin-loot unrealized pressure (-2 at +-3, -5 at +-6) + Mathematics (#6) progress potential
  int unapplied_mil_loot_me = 0, unapplied_mil_loot_opp = 0;
  if (!has_agora) {
    // Tokens 0,1 are towards P1 (-6,-3 => game_start_player loses 5,2); Tokens 2,3 towards P0 (+3,+6 => opp loses 2,5)
    constexpr std::array<int, 4> kTokLoot{{5, 2, 2, 5}};
    for (int ti = 0; ti < 4; ++ti) {
      if (d.tracks.military_tokens[static_cast<std::size_t>(ti)] != MilitaryTokenState::kAvailable) continue;
      const Player victim = (ti < 2) ? d.tracks.game_start_player : (1 - d.tracks.game_start_player);
      if (victim == opp) unapplied_mil_loot_me += kTokLoot[static_cast<std::size_t>(ti)];
      else unapplied_mil_loot_opp += kTokLoot[static_cast<std::size_t>(ti)];
    }
    unrealized_aux_vp[static_cast<std::size_t>(me)] += unapplied_mil_loot_me / 3;
    unrealized_aux_vp[static_cast<std::size_t>(opp)] += unapplied_mil_loot_opp / 3;
  }
  for (int p = 0; p < 2; ++p) {
    if (is_owned_by(d, mat_idx(MaterialKind::kProgress, 6), p) && display_age < 3) {
      unrealized_aux_vp[static_cast<std::size_t>(p)] += 3;
    }
  }

  std::array<int, 2> proj_vp{};
  for (int p = 0; p < 2; ++p) {
    const int base_v = (p == me) ? me_vp : opp_vp;
    proj_vp[static_cast<std::size_t>(p)] =
        base_v + unrealized_wonder_vp[static_cast<std::size_t>(p)] +
        unrealized_grand_temple_vp[static_cast<std::size_t>(p)] +
        unrealized_guild_vp[static_cast<std::size_t>(p)] +
        unrealized_aux_vp[static_cast<std::size_t>(p)];
  }
  const int me_proj_vp = proj_vp[static_cast<std::size_t>(me)];
  const int opp_proj_vp = proj_vp[static_cast<std::size_t>(opp)];

  int me_chambers = 0, opp_chambers = 0;
  if (has_agora) {
    for (int c = 0; c < 6; ++c) {
      if (d.senate_influence[me][c] > d.senate_influence[opp][c]) ++me_chambers;
      else if (d.senate_influence[opp][c] > d.senate_influence[me][c]) ++opp_chambers;
    }
  }

  const int conflict_sign = (me == d.tracks.game_start_player) ? 1 : -1;
  const int persp_conflict = conflict_sign * static_cast<int>(d.tracks.conflict_position);

  std::array<int, 2> stalls{
      planned_god_stalls[0] + planned_prepared_consp_stalls[0],
      planned_god_stalls[1] + planned_prepared_consp_stalls[1]};
  const int stalls_me = stalls[static_cast<std::size_t>(me)];
  const int stalls_opp = stalls[static_cast<std::size_t>(opp)];

  // =========================================================================
  // 1. kTokGlobal (1 token, anchor kAnchorGlobal)
  // =========================================================================
  {
    float* t = push_token(*out, 0, kAnchorGlobal, kTokGlobal);
    t[kF + 0] = static_cast<float>(d.tracks.age) / 3.0f;
    t[kF + 1] = (d.tracks.age == 0) ? 1.0f : 0.0f;
    t[kF + 2] = (d.tracks.age == 1) ? 1.0f : 0.0f;
    t[kF + 3] = (d.tracks.age == 2) ? 1.0f : 0.0f;
    t[kF + 4] = (d.tracks.age == 3) ? 1.0f : 0.0f;
    t[kF + 5] = (d.current.actor == me) ? 1.0f : 0.0f;
    t[kF + 6] = (me == 0) ? 1.0f : 0.0f;
    t[kF + 7] = (me == d.tracks.game_start_player) ? 1.0f : 0.0f;
    t[kF + 8] = (d.tracks.age_start_player == me) ? 1.0f : 0.0f;

    t[kF + 9] = static_cast<float>(persp_conflict) / 9.0f;
    t[kF + 10] = static_cast<float>(d.tracks.conflict_position) / 9.0f;
    t[kF + 11] = (persp_conflict >= 6) ? 1.0f : 0.0f;
    t[kF + 12] = (persp_conflict <= -6) ? 1.0f : 0.0f;
    t[kF + 13] = d.tracks.minerva_position.has_value() ? 1.0f : 0.0f;
    if (d.tracks.minerva_position.has_value()) {
      const int mp = conflict_sign * static_cast<int>(*d.tracks.minerva_position);
      t[kF + 14] = static_cast<float>(mp) / 9.0f;
      t[kF + 15] = static_cast<float>(*d.tracks.minerva_position) / 9.0f;
    }
    for (int i = 0; i < 4; ++i) {
      const auto ms = d.tracks.military_tokens[static_cast<std::size_t>(i)];
      t[kF + 16 + i] = (ms == MilitaryTokenState::kAvailable) ? 1.0f : 0.0f;
      t[kF + 20 + i] = (ms == MilitaryTokenState::kApplied) ? 1.0f : 0.0f;
    }

    const float max_board_cards = has_agora ? (display_age == 3 ? 23.0f : 25.0f) : 20.0f;
    t[kF + 24] = static_cast<float>(board_cards.size()) / max_board_cards;
    t[kF + 25] = static_cast<float>(avail_vec.size()) / 10.0f;
    t[kF + 26] = (board_cards.size() % 2 == 1) ? 1.0f : 0.0f;
    t[kF + 27] = static_cast<float>(built_wonders_total) / 7.0f;
    t[kF + 28] = (built_wonders_total >= 7) ? 1.0f : 0.0f;
    t[kF + 29] = (d.pending_turn && d.pending_turn->extra_turn && d.pending_turn->actor == me) ? 1.0f : 0.0f;
    t[kF + 30] = (d.pending_turn && d.pending_turn->extra_turn && d.pending_turn->actor == opp) ? 1.0f : 0.0f;
    t[kF + 31] = (has_agora && d.may_trigger_prepared_conspiracy) ? 1.0f : 0.0f;
    t[kF + 32] = static_cast<float>(d.pending.size()) / 8.0f;

    t[kF + 33] = static_cast<float>(me_sci) / 6.0f;
    t[kF + 34] = static_cast<float>(opp_sci) / 6.0f;
    t[kF + 35] = (me_sci >= 5) ? 1.0f : 0.0f;
    t[kF + 36] = (opp_sci >= 5) ? 1.0f : 0.0f;
    t[kF + 37] = static_cast<float>(me_chambers) / 6.0f;
    t[kF + 38] = static_cast<float>(opp_chambers) / 6.0f;
    t[kF + 39] = (has_agora && me_chambers >= 5) ? 1.0f : 0.0f;
    t[kF + 40] = (has_agora && opp_chambers >= 5) ? 1.0f : 0.0f;
    t[kF + 41] = clamp01((static_cast<float>(me_vp - opp_vp) + 40.0f) / 80.0f);
    t[kF + 42] = clamp01((static_cast<float>(me_proj_vp - opp_proj_vp) + 50.0f) / 100.0f);
    t[kF + 43] = static_cast<float>(facedown_base_on_board) / 15.0f;
    t[kF + 44] = static_cast<float>(facedown_senators_on_board) / 5.0f;
    t[kF + 45] = static_cast<float>(consp_deck_size) / 16.0f;
    t[kF + 46] = static_cast<float>(discarded_buildings_cnt) / 50.0f;

    t[kF + 47] = static_cast<float>(st.prefix.size()) / static_cast<float>(kMaxPrefix);
    if (!st.prefix.empty()) {
      const ActionId p0 = st.prefix[0];
      t[kF + 48] = (p0 >= atom::kWonderMatBase && p0 < atom::kWonderMatBase + atom::kBuildingCount) ? 1.0f : 0.0f;
      t[kF + 49] = (p0 >= atom::kConspMatBase && p0 < atom::kConspMatBase + atom::kBuildingCount) ? 1.0f : 0.0f;
      t[kF + 50] = (p0 >= atom::kPantheonSlotBase && p0 < atom::kPantheonSlotBase + 6) ? 1.0f : 0.0f;
      t[kF + 51] = (p0 >= atom::kChamberAltBase && p0 < atom::kChamberAltBase + 6) ? 1.0f : 0.0f;
      t[kF + 52] = (p0 >= atom::kEntityBase + 122 && p0 < atom::kEntityBase + 138) ? 1.0f : 0.0f;
    }

    for (int dt = 1; dt <= 5; ++dt) {
      t[kF + 53 + (dt - 1)] = static_cast<float>(div_deck_counts[static_cast<std::size_t>(dt)]) / 3.0f;
    }

    const auto opp_u = static_cast<std::size_t>(opp);
    if (bt_v2 && has_agora) {
      t[kF + 58] = static_cast<float>(bt_v2->conspire_counts()[opp_u]) / 5.0f;
      t[kF + 59] = static_cast<float>(bt_v2->prepare_counts()[opp_u]) / 5.0f;
      t[kF + 60] = clamp01(static_cast<float>(bt_v2->passed_trigger_turns()[opp_u]) / 12.0f);
    } else if (bt_v1 && has_agora) {
      t[kF + 58] = static_cast<float>(bt_v1->conspire_counts()[opp_u]) / 5.0f;
      t[kF + 59] = static_cast<float>(bt_v1->prepare_counts()[opp_u]) / 5.0f;
      t[kF + 60] = clamp01(static_cast<float>(bt_v1->passed_trigger_turns()[opp_u]) / 12.0f);
    }
    t[kF + 61] = (persp_conflict < 0) ? 1.0f : (persp_conflict > 0 ? -1.0f : 0.0f);
    t[kF + 62] = static_cast<float>(unseen_age_shields) / 12.0f;
    constexpr std::array<int, 6> kBldSciSyms{{1, 3, 4, 5, 6, 7}};
    for (int i = 0; i < 6; ++i) {
      t[kF + 63 + i] =
          static_cast<float>(unseen_age_sci[static_cast<std::size_t>(kBldSciSyms[static_cast<std::size_t>(i)])]) / 2.0f;
    }
    t[kF + 77] = static_cast<float>(unseen_age_sci[2]) / 2.0f;

    // V2 4-mode expansion indicators & mode-specific tactical threat summary [kF+69..kF+76]
    t[kF + 69] = has_pantheon ? 1.0f : 0.0f;
    t[kF + 70] = has_agora ? 1.0f : 0.0f;
    t[kF + 71] = (!has_pantheon && !has_agora) ? 1.0f : 0.0f;
    t[kF + 72] = (has_pantheon && !has_agora) ? 1.0f : 0.0f;
    t[kF + 73] = (!has_pantheon && has_agora) ? 1.0f : 0.0f;
    t[kF + 74] = (has_pantheon && has_agora) ? 1.0f : 0.0f;
    t[kF + 75] = static_cast<float>(unapplied_mil_loot_me - unapplied_mil_loot_opp) / 7.0f;
    t[kF + 76] = static_cast<float>(hidden_pantheon_slots) / 6.0f;
    for (int r = 0; r < 5; ++r) {
      t[kF + 78 + r] = clamp01(static_cast<float>(unseen_res[static_cast<std::size_t>(r)]) / 4.0f);
    }
    t[kF + 83] = clamp01(static_cast<float>(unseen_yellow) / 5.0f);
    t[kF + 84] = has_agora ? clamp01(static_cast<float>(unseen_pol) / 4.0f) : 0.0f;
    t[kF + 85] = has_agora ? clamp01(static_cast<float>(unseen_consp_bldg) / 4.0f) : 0.0f;
    t[kF + 86] = clamp01(static_cast<float>(unseen_endgame_cards) / 5.0f);
    t[kF + 87] = ((board_cards.size() + static_cast<std::size_t>(stalls_me + stalls_opp)) % 2 == 1) ? 1.0f : 0.0f;
    t[kF + 88] = clamp01((static_cast<float>(stalls_me - stalls_opp) + 4.0f) / 8.0f);
    t[kF + 89] = (board_cards.size() <= 4) ? 1.0f : 0.0f;
    t[kF + 90] = bt_v2 ? clamp01(static_cast<float>(bt_v2->obscurantism_lock_counts()[opp_u]) / 2.0f) : 0.0f;
    t[kF + 91] = bt_v2 ? clamp01(static_cast<float>(bt_v2->drew_opp_topdeck_counts()[opp_u]) / 3.0f) : 0.0f;
  }

  // =========================================================================
  // 2. kTokDecision (1 token: lossless 49-kind NodeKind + exact current.source)
  // =========================================================================
  {
    int src_entity_id = 0;
    int src_rel_link = 0;
    bool src_is_wonder = false;
    bool src_is_prog_myth = false;
    bool src_is_consp_dec = false;
    const auto src_mat = DecodeMaterialNodeSource(d.current.source);
    const auto src_mil = DecodeMilitaryTokenNodeSource(d.current.source);
    if (src_mat.has_value()) {
      const MaterialIndex sm = *src_mat;
      if (d.materials[sm].zone != Zone::kExcluded && is_visible_to(d.materials[sm], me)) {
        src_entity_id = static_cast<int>(sm) + 1;
        if (const auto sref = ToMaterialRef(sm)) {
          if (sref->kind == MaterialKind::kBuilding) {
            src_rel_link = building_rel_key(d, sref->id);
          } else if (sref->kind == MaterialKind::kWonder) {
            src_rel_link = kRelGuildTargetBase + 2;  // 110
            src_is_wonder = true;
          } else if (sref->kind == MaterialKind::kDivinity) {
            const int dt = kDivinities[static_cast<std::size_t>(sref->id - 1)].type;
            if (dt >= 1 && dt <= 5) src_rel_link = kRelDivTypeBase + (dt - 1);
          } else if (sref->kind == MaterialKind::kProgress || sref->kind == MaterialKind::kMythology) {
            src_is_prog_myth = true;
          } else if (sref->kind == MaterialKind::kConspiracy || sref->kind == MaterialKind::kDecree) {
            src_is_consp_dec = true;
          }
        }
      }
    }
    float* t = push_token(*out, src_entity_id, -1, kTokDecision);
    const int nk_idx = static_cast<int>(d.current.kind);
    if (nk_idx >= 0 && nk_idx < 49) t[kF + nk_idx] = 1.0f;
    t[kF + 49] = (d.current.source != kNoNodeSource) ? 1.0f : 0.0f;
    t[kF + 50] = (src_entity_id > 0) ? 1.0f : 0.0f;
    if (src_mil.has_value() && *src_mil < 4) t[kF + 51 + static_cast<int>(*src_mil)] = 1.0f;
    if (!d.pending.empty()) {
      t[kF + 55] = 1.0f;
      t[kF + 56] = static_cast<float>(static_cast<int>(d.pending.back().kind)) / static_cast<float>(NodeKind::kCount);
      t[kF + 57] = (d.pending.back().actor == me) ? 1.0f : 0.0f;
    }
    t[kF + 58] = st.prefix.empty() ? 0.0f : 1.0f;
    if (!st.prefix.empty()) {
      const int plen = std::min<int>(4, static_cast<int>(st.prefix.size()));
      t[kF + 59 + (plen - 1)] = 1.0f;
    }
    t[kF + 69] = has_pantheon ? 1.0f : 0.0f;
    t[kF + 70] = has_agora ? 1.0f : 0.0f;

    int senate_pending_cnt = 0;
    int discard_avail_pending_cnt = 0;
    bool has_pending_progress = false;
    bool has_pending_select_wonder = false;
    int mil_step_pending_cnt = 0;
    for (const auto& nf : d.pending) {
      switch (nf.kind) {
        case NodeKind::kSenateActionsLeft:
        case NodeKind::kSenateActionsCenter:
        case NodeKind::kSenateActionsRight:
        case NodeKind::kPlaceInfluence:
        case NodeKind::kPlaceInfluenceForced:
        case NodeKind::kMoveInfluence:
        case NodeKind::kRemoveInfluence:
          ++senate_pending_cnt;
          break;
        case NodeKind::kDiscardAvailableCardOptional:
        case NodeKind::kDiscardAvailableCardRequired:
          ++discard_avail_pending_cnt;
          break;
        case NodeKind::kChooseProgressToken:
          has_pending_progress = true;
          break;
        case NodeKind::kSelectWonder:
          has_pending_select_wonder = true;
          break;
        case NodeKind::kResolveMilitaryStep:
          ++mil_step_pending_cnt;
          break;
        default:
          break;
      }
    }
    t[kF + 77] = static_cast<float>(senate_pending_cnt) / 3.0f;
    t[kF + 78] = static_cast<float>(discard_avail_pending_cnt) / 2.0f;
    t[kF + 79] = has_pending_progress ? 1.0f : 0.0f;
    t[kF + 80] = has_pending_select_wonder ? 1.0f : 0.0f;
    t[kF + 81] = static_cast<float>(mil_step_pending_cnt) / 5.0f;
    t[kF + 82] = d.pending_turn.has_value() ? 1.0f : 0.0f;
    t[kF + 83] = (d.pending_turn.has_value() && d.pending_turn->actor == me) ? 1.0f : 0.0f;
    t[kF + 84] = (d.pending_turn.has_value() && d.pending_turn->extra_turn) ? 1.0f : 0.0f;
    t[kF + 85] = (d.pending_opponent_building_type == BuildingType::kBrown) ? 1.0f : 0.0f;
    t[kF + 86] = (d.pending_opponent_building_type == BuildingType::kGrey) ? 1.0f : 0.0f;
    t[kF + 87] = (d.pending_opponent_building_type == BuildingType::kBlue) ? 1.0f : 0.0f;
    t[kF + 88] = (d.pending_opponent_building_type == BuildingType::kYellow) ? 1.0f : 0.0f;
    t[kF + 89] = src_is_wonder ? 1.0f : 0.0f;
    t[kF + 90] = src_is_prog_myth ? 1.0f : 0.0f;
    t[kF + 91] = src_is_consp_dec ? 1.0f : 0.0f;

    if (src_rel_link > 0) set_rel(t, 0, src_rel_link);
  }

  // =========================================================================
  // 3. kTokPlayer (2 tokens: self, opponent — anchored for SelectStartPlayer)
  // =========================================================================
  int own_built_wonders_me = 0;
  std::array<std::array<int, 8>, 2> sci_sym_counts_p{};
  std::array<int, 2> spendable_p{spendable_coins(d, 0), spendable_coins(d, 1)};
  std::array<int, 2> discard_gain_p{
      2 + rules::BuiltBuildingCount(d, 0, BuildingType::kYellow) +
          ((has_agora && rules::ControlsDecree(d, 0, 13)) ? 2 : 0),
      2 + rules::BuiltBuildingCount(d, 1, BuildingType::kYellow) +
          ((has_agora && rules::ControlsDecree(d, 1, 13)) ? 2 : 0)};
  std::array<bool, 2> has_economy_p{
      is_owned_by(d, mat_idx(MaterialKind::kProgress, 3), 0),
      is_owned_by(d, mat_idx(MaterialKind::kProgress, 3), 1)};
  for (int rel_p = 0; rel_p < 2; ++rel_p) {
    const int p = (rel_p == 0) ? me : opp;
    const auto& res = (rel_p == 0) ? me_res : opp_res;
    float* t = push_token(*out, 0, kAnchorPlayerBase + p, kTokPlayer);
    t[kF + 0] = (rel_p == 0) ? 1.0f : 0.0f;
    t[kF + 2] = (p == d.tracks.game_start_player) ? 1.0f : 0.0f;
    t[kF + 3] = static_cast<float>(d.players[p].coins) / 50.0f;
    t[kF + 4] = has_pantheon ? (static_cast<float>(d.players[p].astarte_coins) / 7.0f) : 0.0f;
    t[kF + 5] = std::log1p(static_cast<float>(std::max(0, spendable_coins(d, p)))) / 4.0f;
    for (int r = 0; r < 5; ++r) {
      t[kF + 6 + r] = static_cast<float>(res[static_cast<std::size_t>(r)]) / 5.0f;
    }
    for (int bt_i = 1; bt_i <= 8; ++bt_i) {
      t[kF + 11 + (bt_i - 1)] =
          static_cast<float>(rules::BuiltBuildingCount(d, p, static_cast<BuildingType>(bt_i))) / 8.0f;
    }
    const bool has_theology = is_owned_by(d, mat_idx(MaterialKind::kProgress, 9), p);
    std::array<bool, 5> fixed_trade{};
    int brown_choice = 0, grey_choice = 0, own_wonders_built = 0, own_wonders_unbuilt = 0, ready_extra_wonders = 0;
    int own_unprep_consp = 0, own_prep_consp = 0, own_offerings = 0, own_progress = 0;
    int min_extra_shortfall = 999, min_wonder_shortfall = 999;
    const int p_spendable = spendable_coins(d, p);
    std::array<int, 8> sci_sym_counts{};

    for (MaterialIndex m = 0; m < sevenwondersduel::kMaterialCount; ++m) {
      const auto& pl = d.materials[m];
      if (pl.zone == Zone::kExcluded || pl.owner != p) continue;
      const auto ref = ToMaterialRef(m);
      if (!ref) continue;
      if (ref->kind == MaterialKind::kBuilding && pl.zone == Zone::kPlayerArea) {
        const auto& bd = kBuildings[ref->id - 1];
        for (int r = 1; r <= 5; ++r) {
          if (bd.fixed_price_resources.values[static_cast<std::size_t>(r)] > 0) {
            fixed_trade[static_cast<std::size_t>(r - 1)] = true;
          }
        }
        if (bd.item.scientific_symbol >= 1 && bd.item.scientific_symbol <= 7) {
          ++sci_sym_counts[static_cast<std::size_t>(bd.item.scientific_symbol)];
        }
        if (bd.item.resource_choice_mask != 0) {
          if (bd.item.resource_choice_mask & 0x0E) ++brown_choice;
          if (bd.item.resource_choice_mask & 0x30) ++grey_choice;
        }

      } else if (ref->kind == MaterialKind::kWonder && pl.zone == Zone::kPlayerArea) {
        const auto& wd = kWonders[ref->id - 1];
        if ((pl.flags & static_cast<MaterialFlags>(MaterialFlag::kConstructed)) != 0) {
          ++own_wonders_built;
          if (wd.item.resource_choice_mask & 0x0E) ++brown_choice;
          if (wd.item.resource_choice_mask & 0x30) ++grey_choice;
        } else {
          ++own_wonders_unbuilt;
          if (built_wonders_total < 7) {
            const int sf = std::max(0, rules::MinimumPayment(d, p, m).coin_cost - p_spendable);
            min_wonder_shortfall = std::min(min_wonder_shortfall, sf);
            if (wd.extra_turn || has_theology) {
              min_extra_shortfall = std::min(min_extra_shortfall, sf);
              if (sf == 0) ++ready_extra_wonders;
            }
          }
        }
      } else if (ref->kind == MaterialKind::kProgress && pl.zone == Zone::kPlayerArea) {
        ++own_progress;
        const int sym = kProgressTokens[ref->id - 1].scientific_symbol;
        if (sym >= 1 && sym <= 7) ++sci_sym_counts[static_cast<std::size_t>(sym)];
      } else if (has_agora && ref->kind == MaterialKind::kConspiracy && pl.zone == Zone::kPlayerArea) {
        if ((pl.flags & static_cast<MaterialFlags>(MaterialFlag::kTriggered)) == 0) {
          if ((pl.flags & static_cast<MaterialFlags>(MaterialFlag::kPrepared)) != 0) ++own_prep_consp;
          else ++own_unprep_consp;
        }
      } else if (has_pantheon && ref->kind == MaterialKind::kOffering && pl.zone == Zone::kPlayerArea) {
        ++own_offerings;
      }
    }
    if (has_pantheon && is_owned_by(d, mat_idx(MaterialKind::kDivinity, 2), p)) ++sci_sym_counts[2];
    if (has_pantheon && is_owned_by(d, mat_idx(MaterialKind::kDivinity, 3), p)) {
      for (int bi = 0; bi < atom::kBuildingCount; ++bi) {
        const auto& bpl = d.materials[b_off + static_cast<MaterialIndex>(bi)];
        if (bpl.zone == Zone::kPlayerArea && bpl.owner == (1 - p) &&
            (bpl.flags & static_cast<MaterialFlags>(MaterialFlag::kSnakeMarked)) != 0) {
          const int sym = kBuildings[static_cast<std::size_t>(bi)].item.scientific_symbol;
          if (sym >= 1 && sym <= 7) ++sci_sym_counts[static_cast<std::size_t>(sym)];
        }
      }
    }
    int sci_pairs = 0;
    for (int s = 1; s <= 7; ++s) {
      if (sci_sym_counts[static_cast<std::size_t>(s)] >= 2) ++sci_pairs;
    }

    if (p == me) own_built_wonders_me = own_wonders_built;
    sci_sym_counts_p[static_cast<std::size_t>(p)] = sci_sym_counts;
    t[kF + 1] = static_cast<float>(ready_extra_wonders) / 4.0f;
    for (int r = 0; r < 4; ++r) t[kF + 19 + r] = fixed_trade[static_cast<std::size_t>(r)] ? 1.0f : 0.0f;
    t[kF + 77] = fixed_trade[4] ? 1.0f : 0.0f;
    t[kF + 23] = static_cast<float>(player_myth_count[static_cast<std::size_t>(p)]) / 5.0f;
    t[kF + 24] = static_cast<float>(brown_choice) / 3.0f;
    t[kF + 25] = static_cast<float>(grey_choice) / 3.0f;
    t[kF + 26] = static_cast<float>(own_wonders_built) / 6.0f;
    t[kF + 27] = static_cast<float>(own_wonders_unbuilt) / 6.0f;
    t[kF + 28] = static_cast<float>(own_progress) / 6.0f;
    t[kF + 29] = static_cast<float>(own_unprep_consp) / 3.0f;
    t[kF + 30] = static_cast<float>(own_prep_consp) / 3.0f;
    t[kF + 31] = static_cast<float>(own_offerings) / 3.0f;
    t[kF + 32] = static_cast<float>(player_offering_discount[static_cast<std::size_t>(p)]) / 9.0f;
    t[kF + 33] = has_agora ? (static_cast<float>(d.senate_reserve[p]) / 12.0f) : 0.0f;
    t[kF + 34] = static_cast<float>(rel_p == 0 ? me_chambers : opp_chambers) / 6.0f;
    t[kF + 35] = static_cast<float>(rel_p == 0 ? me_sci : opp_sci) / 6.0f;
    for (int s = 1; s <= 7; ++s) {
      t[kF + 36 + (s - 1)] = std::min(1.0f, static_cast<float>(sci_sym_counts[static_cast<std::size_t>(s)]) / 2.0f);
    }
    for (int mt = 1; mt <= 5; ++mt) {
      t[kF + 43 + (mt - 1)] = player_has_myth[static_cast<std::size_t>(p)][static_cast<std::size_t>(mt)] ? 1.0f : 0.0f;
    }
    const auto live_cats = compute_live_score_categories(d, p);
    for (int k = 0; k < 10; ++k) {
      t[kF + 48 + k] = static_cast<float>(live_cats[static_cast<std::size_t>(k)]) / 30.0f;
    }
    t[kF + 58] = static_cast<float>(sci_pairs) / 3.0f;
    t[kF + 59] = static_cast<float>(2 + rules::BuiltBuildingCount(d, p, BuildingType::kYellow) +
                                    ((has_agora && rules::ControlsDecree(d, p, 13)) ? 2 : 0)) / 10.0f;
    t[kF + 60] = static_cast<float>(unrealized_wonder_vp[static_cast<std::size_t>(p)]) / 25.0f;
    t[kF + 61] = static_cast<float>(unrealized_grand_temple_vp[static_cast<std::size_t>(p)]) / 21.0f;
    const int eff_blue = rules::BuiltBuildingCount(d, p, BuildingType::kBlue) +
                         ((has_agora && rules::ControlsDecree(d, p, 12)) ? 2 : 0);
    t[kF + 62] = has_agora ? ((eff_blue >= 4 ? 3.0f : (eff_blue >= 2 ? 2.0f : 1.0f)) / 3.0f) : 0.0f;
    t[kF + 63] = (has_pantheon && is_constructed_wonder(d, mat_idx(MaterialKind::kWonder, 15), p)) ? 1.0f : 0.0f;
    const auto& opp_prod = (rel_p == 0) ? opp_res : me_res;
    const bool raw_disc = has_agora && rules::ControlsDecree(d, p, 10);
    const bool mfg_disc = has_agora && rules::ControlsDecree(d, p, 11);
    for (int r = 0; r < 5; ++r) {
      int up = fixed_trade[static_cast<std::size_t>(r)] ? 1 : (2 + opp_prod[static_cast<std::size_t>(r)]);
      if ((r < 3 && raw_disc) || (r >= 3 && mfg_disc)) up = std::max(1, up - 1);
      t[kF + 64 + r] = static_cast<float>(up) / 6.0f;
    }
    // V2 4-mode unrealized potential VP & Guild/Temple city summaries [kF+69..kF+76]
    t[kF + 69] = has_pantheon ? 1.0f : 0.0f;
    t[kF + 70] = has_agora ? 1.0f : 0.0f;
    t[kF + 71] = static_cast<float>(unrealized_guild_vp[static_cast<std::size_t>(p)]) / 20.0f;
    t[kF + 72] = static_cast<float>(unrealized_aux_vp[static_cast<std::size_t>(p)]) / 12.0f;
    t[kF + 73] = static_cast<float>(proj_vp[static_cast<std::size_t>(p)]) / 80.0f;
    const int bg_cnt = rules::BuiltBuildingCount(d, p, BuildingType::kBrown) +
                       rules::BuiltBuildingCount(d, p, BuildingType::kGrey);
    t[kF + 74] = static_cast<float>(bg_cnt) / 10.0f;
    t[kF + 75] = static_cast<float>(built_guilds_p[static_cast<std::size_t>(p)]) / 3.0f;
    t[kF + 76] = static_cast<float>(built_gt_p[static_cast<std::size_t>(p)]) / 3.0f;

    // P1-2: Player tempo, shortfall, science reach, military & senate distance [kF+78..kF+91]
    t[kF + 78] = clamp01(static_cast<float>(stalls[static_cast<std::size_t>(p)]) / 4.0f);
    t[kF + 79] = (min_extra_shortfall < 999) ? clamp01(static_cast<float>(min_extra_shortfall) / 12.0f) : 1.0f;
    t[kF + 80] = (min_wonder_shortfall < 999) ? clamp01(static_cast<float>(min_wonder_shortfall) / 12.0f) : 1.0f;
    if (has_pantheon) {
      int min_god_shortfall = 999;
      for (MaterialIndex m = div_off; m < div_off + 16; ++m) {
        const auto& pl = d.materials[m];
        if (pl.zone == Zone::kPantheon && pl.position >= 1 && pl.position <= 6) {
          const int dt = kDivinities[static_cast<std::size_t>(m - div_off)].type;
          const int mult = (is_visible_to(pl, me) && dt == 6) ? 2 : 1;
          const int eff = std::max(
              0, pantheon_base_cost(d, pl.position, p) * mult -
                     (is_constructed_wonder(d, mat_idx(MaterialKind::kWonder, 15), p) ? 2 : 0) -
                     player_offering_discount[static_cast<std::size_t>(p)]);
          min_god_shortfall = std::min(min_god_shortfall, std::max(0, eff - p_spendable));
        }
      }
      t[kF + 81] = (min_god_shortfall < 999) ? clamp01(static_cast<float>(min_god_shortfall) / 10.0f) : 1.0f;
    } else {
      t[kF + 81] = 0.0f;
    }
    const int p_sci = (rel_p == 0 ? me_sci : opp_sci);
    t[kF + 82] = clamp01(static_cast<float>(std::max(0, 6 - p_sci)) / 6.0f);
    std::array<bool, 8> sym_reach{};
    for (int s = 1; s <= 7; ++s) {
      if (sci_sym_counts[static_cast<std::size_t>(s)] > 0) sym_reach[static_cast<std::size_t>(s)] = true;
    }
    const auto& mausoleum = d.materials[mat_idx(MaterialKind::kWonder, 5)];
    const bool mausoleum_reach =
        mausoleum.zone != Zone::kExcluded && is_visible_to(mausoleum, me) &&
        built_wonders_total < 7 &&
        ((mausoleum.zone == Zone::kPlayerArea && mausoleum.owner == p &&
          (mausoleum.flags & static_cast<MaterialFlags>(MaterialFlag::kConstructed)) == 0) ||
         mausoleum.zone == Zone::kSelection);
    const auto& gate = d.materials[mat_idx(MaterialKind::kDivinity, 16)];
    const auto& div_theater = d.materials[mat_idx(MaterialKind::kWonder, 16)];
    const bool div_theater_reach =
        has_pantheon && div_theater.zone != Zone::kExcluded && is_visible_to(div_theater, me) &&
        built_wonders_total < 7 &&
        ((div_theater.zone == Zone::kPlayerArea && div_theater.owner == p &&
          (div_theater.flags & static_cast<MaterialFlags>(MaterialFlag::kConstructed)) == 0) ||
         div_theater.zone == Zone::kSelection);
    const bool div_deck_reach =
        has_pantheon &&
        (cur_age <= 1 || gate.zone == Zone::kPantheon || div_theater_reach ||
         (d.current.actor == p &&
          (d.current.kind == NodeKind::kChooseAndPlaceDivinity ||
           d.current.kind == NodeKind::kChooseDivinityDeck ||
           d.current.kind == NodeKind::kChooseDivinityFromDeck ||
           d.current.kind == NodeKind::kChooseDivinityFromTopCards)));
    const auto& hades = d.materials[mat_idx(MaterialKind::kDivinity, 8)];
    const bool hades_reach =
        has_pantheon && hades.zone != Zone::kExcluded && is_visible_to(hades, me) &&
        (hades.zone == Zone::kPantheon || hades.zone == Zone::kSelection ||
         (hades.zone == Zone::kDeck && div_deck_reach));
    const bool can_resurrect_discard =
        (d.current.kind == NodeKind::kChooseDiscardedBuilding && d.current.actor == p) ||
        mausoleum_reach || hades_reach;
    for (int bi = 0; bi < atom::kBuildingCount; ++bi) {
      const auto& bpl = d.materials[b_off + static_cast<MaterialIndex>(bi)];
      if (bpl.zone == Zone::kExcluded || !is_visible_to(bpl, me)) continue;
      const auto& bd = kBuildings[static_cast<std::size_t>(bi)];
      const int sym = bd.item.scientific_symbol;
      if (sym < 1 || sym > 7) continue;
      const bool draft_vis = (bpl.zone == Zone::kDraftPool);
      const bool treason_box_vis =
          (bpl.zone == Zone::kBox &&
           d.current.kind == NodeKind::kConstructBuildingFromBox &&
           d.current.actor == p);
      const bool discard_vis = (bpl.zone == Zone::kDiscard && can_resurrect_discard);
      if (draft_vis || treason_box_vis || discard_vis) {
        sym_reach[static_cast<std::size_t>(sym)] = true;
      }
    }
    for (std::int16_t pid = 1; pid <= static_cast<std::int16_t>(kProgressTokens.size()); ++pid) {
      const int sym = kProgressTokens[static_cast<std::size_t>(pid - 1)].scientific_symbol;
      if (sym < 1 || sym > 7) continue;
      const auto& ppl = d.materials[mat_idx(MaterialKind::kProgress, pid)];
      if (ppl.zone == Zone::kExcluded || !is_visible_to(ppl, me)) continue;
      const bool on_board = (ppl.zone == Zone::kBoard);
      const bool on_enki = (ppl.zone == Zone::kSelection && ppl.position > 2800 && ppl.position <= 2802);
      const bool box_choice =
          (ppl.zone == Zone::kSelection &&
           d.current.kind == NodeKind::kChooseProgressTokenFromBox &&
           d.current.actor == p);
      if (on_board || on_enki || box_choice) {
        sym_reach[static_cast<std::size_t>(sym)] = true;
      }
    }
    if (has_pantheon) {
      const auto& ishtar = d.materials[mat_idx(MaterialKind::kDivinity, 2)];
      if (ishtar.zone != Zone::kExcluded && is_visible_to(ishtar, me) &&
          (ishtar.zone == Zone::kPantheon || ishtar.zone == Zone::kSelection ||
           (ishtar.zone == Zone::kDeck && div_deck_reach))) {
        const int ishtar_sym = kDivinities[1].item.scientific_symbol;
        if (ishtar_sym >= 1 && ishtar_sym <= 7) {
          sym_reach[static_cast<std::size_t>(ishtar_sym)] = true;
        }
      }
      const auto& nisaba = d.materials[mat_idx(MaterialKind::kDivinity, 3)];
      const bool nisaba_reach =
          nisaba.zone != Zone::kExcluded && is_visible_to(nisaba, me) &&
          ((nisaba.zone == Zone::kPantheon || nisaba.zone == Zone::kSelection ||
            (nisaba.zone == Zone::kDeck && div_deck_reach)) ||
           (nisaba.zone == Zone::kPlayerArea && nisaba.owner == p &&
            d.current.kind == NodeKind::kPlaceSnakeToken && d.current.actor == p));
      if (nisaba_reach) {
        for (int bi = 0; bi < atom::kBuildingCount; ++bi) {
          const auto& bpl = d.materials[b_off + static_cast<MaterialIndex>(bi)];
          if (bpl.zone == Zone::kPlayerArea && bpl.owner == (1 - p) &&
              (bpl.flags & static_cast<MaterialFlags>(MaterialFlag::kConstructed)) != 0) {
            const int sym = kBuildings[static_cast<std::size_t>(bi)].item.scientific_symbol;
            if (sym >= 1 && sym <= 7) sym_reach[static_cast<std::size_t>(sym)] = true;
          }
        }
      }
    }
    int max_reach_sci = 0;
    for (int s = 1; s <= 7; ++s) {
      if (sym_reach[static_cast<std::size_t>(s)]) ++max_reach_sci;
    }
    t[kF + 83] = clamp01(static_cast<float>(max_reach_sci) / 6.0f);
    t[kF + 84] = (max_reach_sci >= 6) ? 1.0f : 0.0f;
    t[kF + 85] = (p_sci >= 5 && max_reach_sci >= 6) ? 1.0f : 0.0f;
    const int p_sign = (p == d.tracks.game_start_player) ? 1 : -1;
    const int p_conflict = p_sign * static_cast<int>(d.tracks.conflict_position);
    int shields_to_win = std::max(0, 9 - p_conflict);
    if (d.tracks.minerva_position.has_value()) {
      const int p_minerva = p_sign * static_cast<int>(*d.tracks.minerva_position);
      if (p_minerva > p_conflict && p_minerva <= 9) ++shields_to_win;
    }
    t[kF + 86] = clamp01(static_cast<float>(shields_to_win) / 18.0f);
    int shields_to_tok = 99;
    if (!has_agora) {
      const int t0 = (p == d.tracks.game_start_player) ? 2 : 1;
      const int t1 = (p == d.tracks.game_start_player) ? 3 : 0;
      if (d.tracks.military_tokens[static_cast<std::size_t>(t0)] == MilitaryTokenState::kAvailable) {
        shields_to_tok = std::min(shields_to_tok, std::max(0, 3 - p_conflict));
      }
      if (d.tracks.military_tokens[static_cast<std::size_t>(t1)] == MilitaryTokenState::kAvailable) {
        shields_to_tok = std::min(shields_to_tok, std::max(0, 6 - p_conflict));
      }
    }
    t[kF + 87] = (shields_to_tok < 99) ? clamp01(static_cast<float>(shields_to_tok) / 9.0f) : 1.0f;
    int cubes_needed_6 = 0;
    if (has_agora) {
      for (int c = 0; c < 6; ++c) {
        cubes_needed_6 += std::max(0, d.senate_influence[1 - p][c] - d.senate_influence[p][c] + 1);
      }
    }
    t[kF + 88] = has_agora ? clamp01(static_cast<float>(cubes_needed_6) / 12.0f) : 0.0f;
    const int eff_blue_tier = (eff_blue >= 4 ? 3 : (eff_blue >= 2 ? 2 : 1));
    t[kF + 89] = has_agora ? clamp01(static_cast<float>(std::min<int>(d.senate_reserve[p], eff_blue_tier)) / 4.0f) : 0.0f;
    const int discard_gain_p = 2 + rules::BuiltBuildingCount(d, p, BuildingType::kYellow) +
                               ((has_agora && rules::ControlsDecree(d, p, 13)) ? 2 : 0);
    t[kF + 90] = clamp01(static_cast<float>(p_spendable + discard_gain_p) / 50.0f);
    t[kF + 91] = clamp01(static_cast<float>(
        unrealized_wonder_vp[static_cast<std::size_t>(p)] +
        unrealized_grand_temple_vp[static_cast<std::size_t>(p)] +
        unrealized_guild_vp[static_cast<std::size_t>(p)] +
        unrealized_aux_vp[static_cast<std::size_t>(p)]) / 35.0f);
    set_rel(t, kRelGuildTargetBase + 5, kRelGuildTargetBase + 5);  // Coins (#72 Moneylenders Guild)
  }

  std::array<bool, sevenwondersduel::kMaterialCount> emitted{};

  // =========================================================================
  // 4. kTokChamber (6 tokens, ONLY when has_agora)
  // =========================================================================
  if (has_agora) {
    constexpr std::array<float, 6> kChamberVpNorm{{1.0f / 3.0f, 2.0f / 3.0f, 1.0f, 1.0f, 2.0f / 3.0f, 1.0f / 3.0f}};
    const MaterialIndex dec_off =
        static_cast<MaterialIndex>(kMaterialOffsets[static_cast<std::size_t>(MaterialKind::kDecree)]);
    for (int c = 0; c < 6; ++c) {
      int ent_id = 0, tot_dec = 0, faceup_dec = 0, facedown_dec = 0;
      std::uint32_t vis_fu_mask = 0;
      for (MaterialIndex m = dec_off; m < dec_off + 16; ++m) {
        const auto& pl = d.materials[m];
        if (pl.zone == Zone::kBoard && (pl.position / 10) == (c + 1)) {
          ++tot_dec;
          const bool fu = (pl.flags & static_cast<MaterialFlags>(MaterialFlag::kFaceUp)) != 0;
          if (fu) ++faceup_dec; else ++facedown_dec;
          if (is_visible_to(pl, me)) {
            if (ent_id == 0) ent_id = static_cast<int>(m) + 1;
            if (fu) vis_fu_mask |= (1u << static_cast<unsigned>(m - dec_off));
          }
        }
      }
      float* t = push_token(*out, ent_id, kAnchorChamberBase + c, kTokChamber);
      const int my_inf = d.senate_influence[me][c];
      const int op_inf = d.senate_influence[opp][c];
      t[kF + 0] = static_cast<float>(c) / 5.0f;
      t[kF + 1] = (c < 2) ? 1.0f : 0.0f;
      t[kF + 2] = (c >= 2 && c < 4) ? 1.0f : 0.0f;
      t[kF + 3] = (facedown_dec > 0) ? 1.0f : 0.0f;
      t[kF + 4] = static_cast<float>(my_inf) / 6.0f;
      t[kF + 5] = static_cast<float>(op_inf) / 6.0f;
      t[kF + 6] = (my_inf > op_inf) ? 0.0f : clamp01(static_cast<float>(op_inf - my_inf + 1) / 4.0f);
      t[kF + 7] = (my_inf > op_inf) ? 1.0f : 0.0f;
      t[kF + 8] = (op_inf > my_inf) ? 1.0f : 0.0f;
      t[kF + 9] = (my_inf > op_inf) ? clamp01(static_cast<float>(my_inf - op_inf) / 4.0f) : 0.0f;
      t[kF + 10] = static_cast<float>(tot_dec) / 2.0f;
      t[kF + 11] = static_cast<float>(faceup_dec) / 2.0f;
      for (int id = 1; id <= 16; ++id) {
        if ((vis_fu_mask & (1u << static_cast<unsigned>(id - 1))) != 0) t[kF + 12 + (id - 1)] = 1.0f;
      }
      const auto nk = d.current.kind;
      const bool section_active =
          (nk == NodeKind::kSenateActionsLeft && c < 2) ||
          (nk == NodeKind::kSenateActionsCenter && c >= 2 && c < 4) ||
          (nk == NodeKind::kSenateActionsRight && c >= 4) ||
          nk == NodeKind::kPlaceInfluence || nk == NodeKind::kPlaceInfluenceForced ||
          nk == NodeKind::kMoveInfluence || nk == NodeKind::kRemoveInfluence ||
          nk == NodeKind::kMoveDecree;
      t[kF + 28] = section_active ? 1.0f : 0.0f;
      if (!st.prefix.empty() && st.prefix[0] == atom::kChamberAltBase + c) t[kF + 29] = 1.0f;
      if (!st.prefix.empty() && st.prefix[0] == atom::kChamberBase + c) t[kF + 30] = 1.0f;
      t[kF + 31] = kChamberVpNorm[static_cast<std::size_t>(c)];
      t[kF + 32] = (!(my_inf > op_inf) && (op_inf - my_inf + 1) <= 2) ? 1.0f : 0.0f;
      t[kF + 33] = (!(op_inf > my_inf) && (my_inf - op_inf + 1) <= 2) ? 1.0f : 0.0f;
      t[kF + 34] = (me_chambers == 5 && !(my_inf > op_inf)) ? 1.0f : 0.0f;
      t[kF + 35] = (opp_chambers == 5 && !(op_inf > my_inf)) ? 1.0f : 0.0f;
      set_rel(t, kRelChamberBase + c);
    }
  }

  // =========================================================================
  // 5. kTokPantheonSlot (6 tokens, ONLY when has_pantheon)
  // =========================================================================
  if (has_pantheon) {
    const std::array<int, 6>* placer_arr =
        bt_v2 ? &bt_v2->pantheon_placer() : (bt_v1 ? &bt_v1->pantheon_placer() : nullptr);
    for (int s = 0; s < 6; ++s) {
      const int space = s + 1;
      int div_type = 0;
      bool occupied = false;
      bool faceup = false;
      bool known_to_me = false;
      for (MaterialIndex m = div_off; m < div_off + 16; ++m) {
        const auto& pl = d.materials[m];
        if (pl.zone == Zone::kPantheon && pl.position == space) {
          occupied = true;
          faceup = (pl.flags & static_cast<MaterialFlags>(MaterialFlag::kFaceUp)) != 0;
          known_to_me = is_visible_to(pl, me);
          div_type = kDivinities[m - div_off].type;
          break;
        }
      }
      float* t = push_token(*out, 0, kAnchorPantheonBase + s, kTokPantheonSlot);
      const int my_base = pantheon_base_cost(d, space, me);
      const int op_base = pantheon_base_cost(d, space, opp);
      const int mult = (occupied && known_to_me && div_type == 6) ? 2 : 1;
      const int my_eff = std::max(
          0, my_base * mult - (is_constructed_wonder(d, mat_idx(MaterialKind::kWonder, 15), me) ? 2 : 0) -
                 player_offering_discount[static_cast<std::size_t>(me)]);
      const int op_eff = std::max(
          0, op_base * mult - (is_constructed_wonder(d, mat_idx(MaterialKind::kWonder, 15), opp) ? 2 : 0) -
                 player_offering_discount[static_cast<std::size_t>(opp)]);
      t[kF + 0] = static_cast<float>(s) / 5.0f;
      t[kF + 1] = static_cast<float>(my_base) / 8.0f;
      t[kF + 2] = static_cast<float>(op_base) / 8.0f;
      t[kF + 3] = occupied ? 1.0f : 0.0f;
      t[kF + 4] = faceup ? 1.0f : 0.0f;
      t[kF + 5] = known_to_me ? 1.0f : 0.0f;
      if (div_type >= 1 && div_type <= 5) {
        t[kF + 6 + (div_type - 1)] = 1.0f;
      } else if (div_type == 6) {
        t[kF + 16] = 1.0f;
      }
      if (!st.prefix.empty() && st.prefix[0] == atom::kPantheonSlotBase + s) t[kF + 11] = 1.0f;
      t[kF + 12] = static_cast<float>(my_eff) / 8.0f;
      t[kF + 13] = static_cast<float>(op_eff) / 8.0f;
      if (placer_arr && occupied && !faceup) {
        const int plcr = (*placer_arr)[static_cast<std::size_t>(s)];
        t[kF + 14] = (plcr == me + 1) ? 1.0f : 0.0f;
        t[kF + 15] = (plcr == opp + 1) ? 1.0f : 0.0f;
      }
      if (occupied && !known_to_me) {
        for (int di = 0; di < kSwdV2DivinityClasses; ++di) {
          t[kF + 17 + di] = belief_pantheon_marginals[static_cast<std::size_t>(s)][static_cast<std::size_t>(di)];
        }
      }
      if (occupied) {
        const int me_slot_shortfall = std::max(0, my_eff - spendable_coins(d, me));
        const int opp_slot_shortfall = std::max(0, op_eff - spendable_coins(d, opp));
        t[kF + 32] = clamp01(static_cast<float>(me_slot_shortfall) / 10.0f);
        t[kF + 33] = clamp01(static_cast<float>(opp_slot_shortfall) / 10.0f);
        t[kF + 34] = (me_slot_shortfall == 0) ? 1.0f : 0.0f;
        t[kF + 35] = (opp_slot_shortfall == 0) ? 1.0f : 0.0f;
      }
      t[kF + 36] = slot_in_plan[static_cast<std::size_t>(me)][static_cast<std::size_t>(s)] ? 1.0f : 0.0f;
      t[kF + 37] = slot_in_plan[static_cast<std::size_t>(opp)][static_cast<std::size_t>(s)] ? 1.0f : 0.0f;
      set_rel(t, (div_type >= 1 && div_type <= 5) ? (kRelDivTypeBase + (div_type - 1)) : 0);
    }
  }

  auto fill_building_features = [&](float* t, MaterialIndex m, const MaterialPlacement& pl,
                                    bool visible, bool on_board) {
    const auto ref = ToMaterialRef(m);
    const auto& bd = kBuildings[ref->id - 1];
    t[kF + 0] = visible ? 1.0f : 0.0f;
    t[kF + 1] = on_board ? 1.0f : 0.0f;
    t[kF + 2] = (pl.zone == Zone::kPlayerArea) ? 1.0f : 0.0f;
    t[kF + 3] = (pl.zone == Zone::kDiscard) ? 1.0f : 0.0f;
    t[kF + 4] = (pl.zone == Zone::kSelection) ? 1.0f : 0.0f;
    t[kF + 5] = static_cast<float>(relative_owner(pl.owner, me));
    t[kF + 76] = has_agora ? 1.0f : 0.0f;

    if (on_board) {
      const auto [r_pos, c_pos] = card_rc[m];
      t[kF + 9] = (r_pos == 1) ? 1.0f : 0.0f;
      t[kF + 12] = is_exposed[m] ? 1.0f : 0.0f;
      t[kF + 13] = static_cast<float>(covered_by_cnt[m]) / 2.0f;
      t[kF + 14] = static_cast<float>(covers_cnt[m]) / 2.0f;
      if (has_pantheon && pl.position >= 0 && pl.position < 4000) {
        const std::size_t pos_u = static_cast<std::size_t>(pl.position);
        const int mt = pos_myth_type[pos_u];
        if (mt >= 1 && mt <= 5) t[kF + 15 + (mt - 1)] = 1.0f;
        t[kF + 20] = pos_has_offering[pos_u]
                         ? (pos_offering_disc[pos_u] > 0 ? static_cast<float>(pos_offering_disc[pos_u]) / 4.0f : 0.25f)
                         : 0.0f;
      }
      const int slot_idx = slot_for_draft_pos(display_age, pl.position, has_agora);
      const float max_slots = has_agora ? (display_age == 3 ? 23.0f : 25.0f) : 20.0f;
      const int center_col = has_agora ? 7 : 6;
      t[kF + 63] = static_cast<float>(r_pos) / 7.0f;
      t[kF + 64] = static_cast<float>(c_pos - center_col) / 6.0f;
      t[kF + 65] = (slot_idx >= 0) ? (static_cast<float>(slot_idx + 1) / max_slots) : 0.0f;
      t[kF + 66] = static_cast<float>(sole_unlocks_cnt[m]) / 2.0f;
      t[kF + 67] = static_cast<float>(sole_unlocks_facedown[m]) / 2.0f;
      t[kF + 68] = sole_unlocks_token[m] ? 1.0f : 0.0f;
    }

    if (!visible) return;  // Never leak hidden building identity!

    if (bd.age >= 1 && bd.age <= 6 && bd.age != 4) t[kF + 6 + (bd.age - 1)] = 1.0f;
    t[kF + 69] = (bd.age == 4) ? 1.0f : 0.0f;  // Explicit Base Guild (67..73) indicator!

    const int bt_i = static_cast<int>(bd.type);
    if (bt_i >= 1 && bt_i <= 8) t[kF + 21 + (bt_i - 1)] = 1.0f;
    t[kF + 29] = (bd.subtype == BuildingSubtype::kPolitician) ? 1.0f : 0.0f;
    t[kF + 30] = (bd.subtype == BuildingSubtype::kConspirator) ? 1.0f : 0.0f;
    t[kF + 31] = static_cast<float>(bd.item.victory_points) / 10.0f;
    t[kF + 32] = static_cast<float>(bd.item.military) / 3.0f;

    const GuildEval ge = (bd.age == 4) ? evaluate_base_guild(d, ref->id, me, built_wonders_p) : GuildEval{};
    const int dyn_coins =
        bd.item.coins + bd.coins_per_wonder * own_built_wonders_me +
        (bd.coins_per_building_type != BuildingType::kNone
             ? bd.coins_per_building_amount * rules::BuiltBuildingCount(d, me, bd.coins_per_building_type)
             : 0) +
        ge.imm_coins;
    t[kF + 33] = static_cast<float>(dyn_coins) / 15.0f;

    if (bd.item.scientific_symbol >= 1 && bd.item.scientific_symbol <= 7) {
      t[kF + 34 + (bd.item.scientific_symbol - 1)] = 1.0f;
    }
    bool has_live_downstream_chain = false;
    for (int bi = 0; bi < 91; ++bi) {
      if (kBuildings[bi].linked_building == ref->id) {
        const Zone tz = d.materials[b_off + static_cast<MaterialIndex>(bi)].zone;
        if (tz != Zone::kExcluded && tz != Zone::kDiscard && tz != Zone::kPlayerArea) {
          has_live_downstream_chain = true;
          break;
        }
      }
    }
    t[kF + 77] = has_live_downstream_chain ? 1.0f : 0.0f;
    t[kF + 41] = (bd.linked_building > 0) ? 1.0f : 0.0f;
    t[kF + 42] = ((pl.flags & static_cast<MaterialFlags>(MaterialFlag::kSnakeMarked)) != 0) ? 1.0f : 0.0f;

    for (int r = 0; r < 6; ++r) {
      t[kF + 44 + r] = static_cast<float>(bd.item.cost.values[static_cast<std::size_t>(r)]) / 4.0f;
    }
    for (int r = 1; r <= 5; ++r) {
      t[kF + 50 + (r - 1)] = static_cast<float>(bd.resources.values[static_cast<std::size_t>(r)]) / 2.0f;
    }

    if (on_board || pl.zone == Zone::kSelection) {
      const auto mp = rules::MinimumPayment(d, me, m);
      const auto op = rules::MinimumPayment(d, opp, m);
      const int me_coin_cost = mp.coin_cost;
      const int opp_coin_cost = op.coin_cost;
      const bool me_free = mp.chain_free;
      const bool opp_free = op.chain_free;
      const int spendable_me = spendable_p[static_cast<std::size_t>(me)];
      const int spendable_opp = spendable_p[static_cast<std::size_t>(opp)];
      const int discard_gain_me = discard_gain_p[static_cast<std::size_t>(me)];
      const int discard_gain_opp = discard_gain_p[static_cast<std::size_t>(opp)];
      t[kF + 55] = static_cast<float>(me_coin_cost) / 20.0f;
      t[kF + 56] = (me_coin_cost <= spendable_me) ? 1.0f : 0.0f;
      t[kF + 57] = me_free ? 1.0f : 0.0f;
      t[kF + 58] = static_cast<float>(opp_coin_cost) / 20.0f;
      t[kF + 59] = (opp_coin_cost <= spendable_opp) ? 1.0f : 0.0f;
      t[kF + 60] = opp_free ? 1.0f : 0.0f;

      t[kF + 81] = clamp01(static_cast<float>(std::max(0, me_coin_cost - spendable_me)) / 15.0f);
      t[kF + 82] = clamp01(static_cast<float>(std::max(0, opp_coin_cost - spendable_opp)) / 15.0f);
      t[kF + 83] = (me_coin_cost <= spendable_me + discard_gain_me) ? 1.0f : 0.0f;
      t[kF + 84] = (opp_coin_cost <= spendable_opp + discard_gain_opp) ? 1.0f : 0.0f;
      const int me_trade_tax = me_free ? 0 : std::max(0, me_coin_cost - static_cast<int>(bd.item.cost.values[0]));
      const int opp_trade_tax = opp_free ? 0 : std::max(0, opp_coin_cost - static_cast<int>(bd.item.cost.values[0]));
      t[kF + 85] = has_economy_p[static_cast<std::size_t>(opp)]
                       ? clamp01(static_cast<float>(me_trade_tax) / 10.0f)
                       : 0.0f;
      t[kF + 86] = has_economy_p[static_cast<std::size_t>(me)]
                       ? clamp01(static_cast<float>(opp_trade_tax) / 10.0f)
                       : 0.0f;

      int res_units = 0;
      for (int r = 1; r <= 5; ++r) res_units += bd.resources.values[static_cast<std::size_t>(r)];
      if (bd.item.resource_choice_mask != 0) ++res_units;
      auto est_value_for = [&](int p) -> float {
        const GuildEval ge_p = (bd.age == 4) ? evaluate_base_guild(d, ref->id, p, built_wonders_p) : GuildEval{};
        const int dyn_c =
            bd.item.coins + bd.coins_per_wonder * built_wonders_p[static_cast<std::size_t>(p)] +
            (bd.coins_per_building_type != BuildingType::kNone
                 ? bd.coins_per_building_amount * rules::BuiltBuildingCount(d, p, bd.coins_per_building_type)
                 : 0) +
            ge_p.imm_coins;
        int live_bonus = 0;
        if (bd.age == 4) {
          live_bonus = ge_p.live_vp;
        } else if (bd.age == 6) {
          const int pgt = built_gt_p[static_cast<std::size_t>(p)];
          live_bonus = (pgt >= 2) ? 9 : ((pgt == 1) ? 7 : 5);
        }
        return static_cast<float>(bd.item.victory_points) +
               static_cast<float>(bd.item.military) * 1.5f +
               static_cast<float>(dyn_c) / 3.0f +
               static_cast<float>(res_units) * 2.0f +
               static_cast<float>(live_bonus);
      };
      const float est_me = est_value_for(me);
      const float est_opp = est_value_for(opp);
      if (on_board) {
        const bool in_plan_me = draft_in_plan[static_cast<std::size_t>(me)][m];
        const bool in_plan_opp = draft_in_plan[static_cast<std::size_t>(opp)][m];
        t[kF + 87] = in_plan_me ? clamp01(est_me / 15.0f) : 0.0f;
        t[kF + 88] = in_plan_opp ? clamp01(est_opp / 15.0f) : 0.0f;
        const float planned_sum = (in_plan_me ? est_me : 0.0f) + (in_plan_opp ? est_opp : 0.0f);
        t[kF + 89] = (in_plan_me || in_plan_opp) ? clamp01(planned_sum / 25.0f) : 0.0f;
        t[kF + 92] = in_plan_me ? 1.0f : 0.0f;
        t[kF + 93] = in_plan_opp ? 1.0f : 0.0f;
      } else {
        t[kF + 87] = clamp01(est_me / 15.0f);
        t[kF + 88] = clamp01(est_opp / 15.0f);
        t[kF + 89] = clamp01((est_me + est_opp) / 25.0f);
      }
      const int sym = bd.item.scientific_symbol;
      t[kF + 90] = (sym >= 1 && sym <= 7 && sci_sym_counts_p[static_cast<std::size_t>(me)][static_cast<std::size_t>(sym)] <= 1)
                       ? 1.0f
                       : 0.0f;
      t[kF + 91] = (sym >= 1 && sym <= 7 && sci_sym_counts_p[static_cast<std::size_t>(opp)][static_cast<std::size_t>(sym)] <= 1)
                       ? 1.0f
                       : 0.0f;
    }
    if (bd.age == 6) {
      const int gt_type = (ref->id - 87) + 1;
      if (gt_type >= 1 && gt_type <= 5) {
        t[kF + 61] = player_has_myth[static_cast<std::size_t>(me)][static_cast<std::size_t>(gt_type)] ? 1.0f : 0.0f;
        t[kF + 62] = player_has_myth[static_cast<std::size_t>(opp)][static_cast<std::size_t>(gt_type)] ? 1.0f : 0.0f;
      }
      const int my_gt = built_gt_p[static_cast<std::size_t>(me)];
      const int op_gt = built_gt_p[static_cast<std::size_t>(opp)];
      const int my_marg = (my_gt >= 2) ? 9 : ((my_gt == 1) ? 7 : 5);
      const int op_marg = (op_gt >= 2) ? 9 : ((op_gt == 1) ? 7 : 5);
      const bool in_plan_me = !on_board || draft_in_plan[static_cast<std::size_t>(me)][m];
      const bool in_plan_opp = !on_board || draft_in_plan[static_cast<std::size_t>(opp)][m];
      t[kF + 71] = in_plan_me ? (static_cast<float>(my_marg) / 15.0f) : 0.0f;
      t[kF + 72] = static_cast<float>(my_gt) / 3.0f;
      t[kF + 73] = static_cast<float>(op_gt) / 3.0f;
      t[kF + 74] = (my_gt >= op_gt) ? 1.0f : 0.0f;
      t[kF + 75] = in_plan_opp ? (static_cast<float>(op_marg) / 15.0f) : 0.0f;
    } else if (bd.age == 4) {
      const bool in_plan_me = !on_board || draft_in_plan[static_cast<std::size_t>(me)][m];
      const bool in_plan_opp = !on_board || draft_in_plan[static_cast<std::size_t>(opp)][m];
      t[kF + 70] = static_cast<float>(ge.imm_coins) / 10.0f;
      t[kF + 71] = in_plan_me ? (static_cast<float>(ge.live_vp) / 15.0f) : 0.0f;
      t[kF + 72] = static_cast<float>(ge.my_units) / 10.0f;
      t[kF + 73] = static_cast<float>(ge.opp_units) / 10.0f;
      t[kF + 74] = (ge.my_units >= ge.opp_units) ? 1.0f : 0.0f;
      t[kF + 75] = in_plan_opp ? (static_cast<float>(ge.live_vp) / 15.0f) : 0.0f;
    }

    // Relations (including full Base Guild 67..73, Grand Temple 87..91, and 4 rel_links)
    int l0 = (bd.linked_building > 0) ? (kRelBuildingBase + (bd.linked_building - 1)) : 0;
    int l1 = 0, l2 = 0, l3 = 0;
    const int rkey = building_rel_key(d, ref->id);
    if (bd.age == 4 && ge.rel_id > 0) {
      l0 = ge.rel_id;
      top_two_cost_resource_rels(bd.item.cost, l1, l2);
    } else if (bd.type == BuildingType::kSenator && bd.senate_section >= 1 && bd.senate_section <= 3) {
      const int ch0 = (bd.senate_section - 1) * 2;
      l1 = kRelChamberBase + ch0;
      l2 = kRelChamberBase + ch0 + 1;
    } else if (bd.age == 6) {
      l0 = kRelGuildTargetBase + 7;
      const int gt_type = (ref->id - 87) + 1;
      if (gt_type >= 1 && gt_type <= 5) l1 = kRelDivTypeBase + (gt_type - 1);
      top_two_cost_resource_rels(bd.item.cost, l2, l3);
    } else {
      top_two_cost_resource_rels(bd.item.cost, l1, l2);
      if (!has_pantheon) {
        const int grel = guild_target_rel_for_building_type(bd.type);
        if (grel > 0) {
          if (l0 == 0) l0 = grel;
          else if (l1 == 0) l1 = grel;
          else if (l2 == 0) l2 = grel;
          else if (l3 == 0) l3 = grel;
        }
      }
    }
    set_rel(t, rkey, l0, l1, l2, l3);
  };

  auto draft_card_rel_key = [&](MaterialIndex x) -> int {
    const auto& xpl = d.materials[x];
    if (is_visible_to(xpl, me)) {
      if (const auto xref = ToMaterialRef(x)) {
        return building_rel_key(d, xref->id);
      }
      return 0;
    }
    const int s = slot_for_draft_pos(display_age, xpl.position, has_agora);
    return (s >= 0 && s < 25) ? (kRelDraftSlotBase + s) : 0;
  };

  // =========================================================================
  // 6. kTokDraftCard (pyramid cards in current age, 2D pos = col, row)
  // =========================================================================
  std::array<std::uint32_t, 25> cone_mask{};
  for (MaterialIndex m : board_cards) {
    const int idx = slot_for_draft_pos(display_age, d.materials[m].position, has_agora);
    if (idx >= 0 && idx < 25) cone_mask[static_cast<std::size_t>(idx)] = (1u << idx);
  }
  for (int r = 7; r >= 1; --r) {
    for (MaterialIndex m : board_cards) {
      const auto [rm, cm] = card_rc[m];
      if (rm != r) continue;
      const int idx_m = slot_for_draft_pos(display_age, d.materials[m].position, has_agora);
      if (idx_m < 0 || idx_m >= 25) continue;
      for (MaterialIndex u : board_cards) {
        if (u == m) continue;
        const auto [ru, cu] = card_rc[u];
        if (ru == rm + 1 && std::abs(cu - cm) == 1) {
          const int idx_u = slot_for_draft_pos(display_age, d.materials[u].position, has_agora);
          if (idx_u >= 0 && idx_u < 25) {
            cone_mask[static_cast<std::size_t>(idx_m)] |= cone_mask[static_cast<std::size_t>(idx_u)];
          }
        }
      }
    }
  }
  for (MaterialIndex m : board_cards) {
    const auto& pl = d.materials[m];
    const bool vis = is_visible_to(pl, me);
    const auto [row, col] = card_rc[m];
    const int ent_id = vis ? (static_cast<int>(m) + 1) : 0;
    const int anc_idx = vis ? (kAnchorMaterialBase + static_cast<int>(m)) : -1;
    float* t = push_token(*out, ent_id, anc_idx, kTokDraftCard, /*has_pos=*/true, col, row);
    fill_building_features(t, m, pl, vis, /*on_board=*/true);
    const int slot_idx = slot_for_draft_pos(display_age, pl.position, has_agora);
    if (slot_idx >= 0 && slot_idx < 25) {
      const int cone_sz = std::max(0, __builtin_popcount(cone_mask[static_cast<std::size_t>(slot_idx)]) - 1);
      t[kF + 78] = clamp01(static_cast<float>(cone_sz) / 6.0f);
      t[kF + 79] = (cone_sz == 1) ? 1.0f : 0.0f;
      t[kF + 80] = (cone_sz == 2) ? 1.0f : 0.0f;
    }
    if (!vis) {
      const int rkey = draft_card_rel_key(m);
      int cov_links[2] = {0, 0};
      int ci = 0;
      for (MaterialIndex b : board_cards) {
        if (b == m || ci >= 2) continue;
        const auto [rb, cb] = card_rc[b];
        if (rb == row + 1 && std::abs(cb - col) == 1) {
          cov_links[ci++] = draft_card_rel_key(b);
        }
      }
      set_rel(t, rkey, cov_links[0], cov_links[1]);
    } else {
      emitted[m] = true;
      for (MaterialIndex a : board_cards) {
        if (a == m) continue;
        const auto [ra, ca] = card_rc[a];
        if (ra == row - 1 && std::abs(ca - col) == 1) {
          const int ukey = draft_card_rel_key(a);
          if (ukey <= 0) continue;
          bool already = false;
          int free_slot = -1;
          for (int k = 0; k < kRelLinkCount; ++k) {
            const int cur = static_cast<int>(t[kRelLinkCol + k]);
            if (cur == ukey) {
              already = true;
              break;
            }
            if (cur == 0 && free_slot < 0) free_slot = k;
          }
          if (!already && free_slot >= 0) {
            t[kRelLinkCol + free_slot] = static_cast<float>(ukey);
          }
        }
      }
      if (!st.prefix.empty()) {
        const int b_idx = static_cast<int>(m) - 16;
        if (st.prefix[0] == atom::kWonderMatBase + b_idx || st.prefix[0] == atom::kConspMatBase + b_idx) {
          t[kF + 43] = 1.0f;
        }
      }
    }
  }

  // =========================================================================
  // 7. kTokWonder (draft pool + player areas, skipping Zone::kExcluded)
  // =========================================================================
  for (MaterialIndex m = w_off; m < w_off + 16; ++m) {
    const auto& pl = d.materials[m];
    if (pl.zone == Zone::kExcluded || pl.zone == Zone::kBox || pl.zone == Zone::kDeck) continue;
    if (!is_visible_to(pl, me)) continue;
    const auto& wd = kWonders[m - w_off];
    float* t = push_token(*out, static_cast<int>(m) + 1, kAnchorMaterialBase + static_cast<int>(m), kTokWonder);
    emitted[m] = true;
    const bool constructed = (pl.flags & static_cast<MaterialFlags>(MaterialFlag::kConstructed)) != 0;
    t[kF + 0] = (pl.zone == Zone::kDraftPool || pl.zone == Zone::kSelection) ? 1.0f : 0.0f;
    t[kF + 1] = (pl.zone == Zone::kPlayerArea) ? 1.0f : 0.0f;
    t[kF + 2] = static_cast<float>(relative_owner(pl.owner, me));
    t[kF + 3] = constructed ? 1.0f : 0.0f;
    t[kF + 4] = wd.extra_turn ? 1.0f : 0.0f;
    t[kF + 5] = wd.progress_token_from_box ? 1.0f : 0.0f;
    t[kF + 6] = static_cast<float>(wd.opponent_coin_loss) / 5.0f;
    t[kF + 7] = (wd.discard_opponent_building != BuildingType::kNone) ? 1.0f : 0.0f;
    t[kF + 8] = static_cast<float>(wd.item.victory_points) / 10.0f;
    t[kF + 9] = static_cast<float>(wd.item.military) / 3.0f;
    t[kF + 10] = static_cast<float>(wd.item.coins) / 12.0f;
    for (int r = 0; r < 6; ++r) {
      t[kF + 11 + r] = static_cast<float>(wd.item.cost.values[static_cast<std::size_t>(r)]) / 4.0f;
    }
    if (!constructed && (pl.owner == me || pl.owner == opp)) {
      const int wo = pl.owner;
      const auto mp = rules::MinimumPayment(d, wo, m);
      const int wo_cost = mp.coin_cost;
      t[kF + 17] = static_cast<float>(wo_cost) / 20.0f;
      t[kF + 18] = (wo_cost <= spendable_p[static_cast<std::size_t>(wo)]) ? 1.0f : 0.0f;
      t[kF + 19] = static_cast<float>(mp.trade_cost) / 15.0f;
      if (pl.zone == Zone::kPlayerArea && built_wonders_total < 7) {
        const int wo_sp = spendable_p[static_cast<std::size_t>(wo)];
        const int wo_dg = discard_gain_p[static_cast<std::size_t>(wo)];
        t[kF + 24] = clamp01(static_cast<float>(wo_cost) / 20.0f);
        t[kF + 25] = clamp01(static_cast<float>(std::max(0, wo_cost - wo_sp)) / 15.0f);
        t[kF + 26] = (wo_cost <= wo_sp) ? 1.0f : 0.0f;
        t[kF + 27] = (wo_cost <= wo_sp + wo_dg) ? 1.0f : 0.0f;
        t[kF + 28] = (wo == opp && wo_cost <= wo_sp &&
                      (wd.extra_turn || has_theology_p[static_cast<std::size_t>(wo)]))
                         ? 1.0f
                         : 0.0f;
        t[kF + 29] = (built_wonders_total == 6) ? 1.0f : 0.0f;
      }
    }
    const bool owner_has_theology =
        (pl.owner == me || pl.owner == opp) && is_owned_by(d, mat_idx(MaterialKind::kProgress, 9), pl.owner);
    t[kF + 20] = (!constructed && built_wonders_total < 7 && (wd.extra_turn || owner_has_theology)) ? 1.0f : 0.0f;
    t[kF + 21] = (wd.item.resource_choice_mask & 0x0E) ? 1.0f : 0.0f;
    t[kF + 22] = (wd.item.resource_choice_mask & 0x30) ? 1.0f : 0.0f;
    t[kF + 23] = (!constructed && built_wonders_total >= 7) ? 1.0f : 0.0f;
    t[kF + 30] = wonder_in_plan[m] ? 1.0f : 0.0f;
    t[kF + 31] = wonder_in_plan[m] ? clamp01(wonder_vp_equiv[m] / 15.0f) : 0.0f;
    int l0 = 0, l1 = 0;
    top_two_cost_resource_rels(wd.item.cost, l0, l1);
    const int w_rel = kRelGuildTargetBase + 2;  // 110: Builders Guild (#69) & Wonder source link
    set_rel(t, w_rel, l0, l1, !has_pantheon ? w_rel : 0);
  }

  // =========================================================================
  // 8. kTokProgress (board, player areas, selection, known box, conspiracy foundation)
  // =========================================================================
  const MaterialIndex pt_off =
      static_cast<MaterialIndex>(kMaterialOffsets[static_cast<std::size_t>(MaterialKind::kProgress)]);
  bool has_unknown_consp_foundation = false;
  int unknown_consp_foundation_owner = -1;
  for (MaterialIndex m = pt_off; m < pt_off + 15; ++m) {
    const auto& pl = d.materials[m];
    if (pl.zone == Zone::kExcluded || pl.zone == Zone::kDeck) continue;
    const bool vis = is_visible_to(pl, me);
    if (pl.zone == Zone::kConspiracyFoundation && !vis) {
      has_unknown_consp_foundation = true;
      unknown_consp_foundation_owner = pl.owner;
      continue;
    }
    if (!vis) continue;
    if (pl.zone != Zone::kBoard && pl.zone != Zone::kPlayerArea &&
        pl.zone != Zone::kSelection && pl.zone != Zone::kBox &&
        pl.zone != Zone::kConspiracyFoundation) continue;
    const auto& item = kProgressTokens[m - pt_off];
    const bool in_box = (pl.zone == Zone::kBox);
    const bool in_cf = (pl.zone == Zone::kConspiracyFoundation);
    const int anc = (in_box || in_cf) ? -1 : (kAnchorMaterialBase + static_cast<int>(m));
    float* t = push_token(*out, static_cast<int>(m) + 1, anc, kTokProgress);
    if (!in_box && !in_cf) emitted[m] = true;
    t[kF + 0] = (pl.zone == Zone::kBoard) ? 1.0f : 0.0f;
    t[kF + 1] = (pl.zone == Zone::kPlayerArea) ? 1.0f : 0.0f;
    t[kF + 2] = (pl.zone == Zone::kSelection) ? 1.0f : 0.0f;
    t[kF + 3] = static_cast<float>(relative_owner(pl.owner, me));
    t[kF + 4] = ((pl.flags & static_cast<MaterialFlags>(MaterialFlag::kLocked)) != 0) ? 1.0f : 0.0f;
    t[kF + 5] = static_cast<float>(item.victory_points) / 10.0f;
    t[kF + 6] = static_cast<float>(item.coins) / 10.0f;
    if (item.scientific_symbol >= 1 && item.scientific_symbol <= 7) {
      t[kF + 7 + (item.scientific_symbol - 1)] = 1.0f;
    }
    t[kF + 14] = (pl.zone == Zone::kSelection && pl.position > 2800 && pl.position <= 2802) ? 1.0f : 0.0f;
    t[kF + 15] = in_box ? 1.0f : 0.0f;
    t[kF + 16] = in_cf ? 1.0f : 0.0f;
  }
  if (has_unknown_consp_foundation) {
    float* t = push_token(*out, 0, -1, kTokProgress);
    t[kF + 3] = static_cast<float>(relative_owner(unknown_consp_foundation_owner, me));
    t[kF + 4] = 1.0f;
    t[kF + 16] = 1.0f;
  }

  // =========================================================================
  // 9. kTokDivinity (ONLY when has_pantheon, skipping Zone::kExcluded)
  // =========================================================================
  if (has_pantheon) {
    for (MaterialIndex m = div_off; m < div_off + 16; ++m) {
      const auto& pl = d.materials[m];
      if (pl.zone == Zone::kExcluded || pl.zone == Zone::kBox || pl.zone == Zone::kDiscard) continue;
      if (!is_visible_to(pl, me)) continue;
      const bool in_deck = (pl.zone == Zone::kDeck);
      const auto& dd = kDivinities[m - div_off];
      const int anc = in_deck ? -1 : (kAnchorMaterialBase + static_cast<int>(m));
      float* t = push_token(*out, static_cast<int>(m) + 1, anc, kTokDivinity);
      if (!in_deck) emitted[m] = true;
      t[kF + 0] = (pl.zone == Zone::kPantheon) ? 1.0f : 0.0f;
      t[kF + 1] = (pl.zone == Zone::kSelection) ? 1.0f : 0.0f;
      t[kF + 2] = (pl.zone == Zone::kPlayerArea) ? 1.0f : 0.0f;
      t[kF + 3] = static_cast<float>(relative_owner(pl.owner, me));
      t[kF + 4] = ((pl.flags & static_cast<MaterialFlags>(MaterialFlag::kFaceUp)) != 0) ? 1.0f : 0.0f;
      if (dd.type >= 1 && dd.type <= 5) t[kF + 5 + (dd.type - 1)] = 1.0f;
      if (pl.zone == Zone::kPantheon && pl.position >= 1 && pl.position <= 6) {
        t[kF + 10] = static_cast<float>(pl.position) / 6.0f;
        const int my_cost = rules::PantheonActivationCost(d, me, m, {});
        const int op_cost = rules::PantheonActivationCost(d, opp, m, {});
        t[kF + 11] = static_cast<float>(my_cost) / 8.0f;
        t[kF + 12] = (my_cost <= spendable_coins(d, me) + player_offering_discount[static_cast<std::size_t>(me)]) ? 1.0f : 0.0f;
        t[kF + 13] = static_cast<float>(op_cost) / 8.0f;
        t[kF + 14] = (op_cost <= spendable_coins(d, opp) + player_offering_discount[static_cast<std::size_t>(opp)]) ? 1.0f : 0.0f;
        t[kF + 23] = static_cast<float>(std::max(0, my_cost - player_offering_discount[static_cast<std::size_t>(me)])) / 16.0f;
        t[kF + 24] = static_cast<float>(std::max(0, op_cost - player_offering_discount[static_cast<std::size_t>(opp)])) / 16.0f;
        const int s = pl.position - 1;
        t[kF + 27] = slot_in_plan[static_cast<std::size_t>(me)][static_cast<std::size_t>(s)] ? 1.0f : 0.0f;
        t[kF + 28] = slot_in_plan[static_cast<std::size_t>(opp)][static_cast<std::size_t>(s)] ? 1.0f : 0.0f;
        t[kF + 29] = slot_in_plan[static_cast<std::size_t>(me)][static_cast<std::size_t>(s)]
                         ? clamp01(div_vp_equiv[static_cast<std::size_t>(me)][static_cast<std::size_t>(s)] / 12.0f)
                         : 0.0f;
      }
      t[kF + 15] = static_cast<float>(dd.item.victory_points) / 10.0f;
      t[kF + 16] = static_cast<float>(dd.item.military) / 3.0f;
      t[kF + 17] = static_cast<float>(dd.item.coins) / 10.0f;
      t[kF + 20] = in_deck ? 1.0f : 0.0f;
      t[kF + 21] = (dd.item.scientific_symbol == 2) ? 1.0f : 0.0f;
      t[kF + 22] = (dd.type == 6) ? 1.0f : 0.0f;
      if (in_deck) t[kF + 25] = static_cast<float>(pl.position % 10) / 3.0f;
      for (ActionId pa : st.prefix) {
        if (pa == atom::kEntityBase + static_cast<ActionId>(m)) {
          t[kF + 26] = 1.0f;
          break;
        }
      }
      const int rel_key = (dd.type >= 1 && dd.type <= 5) ? (kRelDivTypeBase + (dd.type - 1)) : 0;
      set_rel(t, rel_key, rel_key);
    }
    const MaterialIndex off_off =
        static_cast<MaterialIndex>(kMaterialOffsets[static_cast<std::size_t>(MaterialKind::kOffering)]);
    for (MaterialIndex m = off_off; m < off_off + 3; ++m) {
      const auto& pl = d.materials[m];
      if (pl.zone != Zone::kPlayerArea) continue;
      if (!is_visible_to(pl, me)) continue;
      float* t = push_token(*out, static_cast<int>(m) + 1, kAnchorMaterialBase + static_cast<int>(m), kTokDivinity);
      emitted[m] = true;
      t[kF + 2] = 1.0f;
      t[kF + 3] = static_cast<float>(relative_owner(pl.owner, me));
      t[kF + 18] = 1.0f;
      t[kF + 19] = static_cast<float>(kOfferingTokens[m - off_off].discount) / 4.0f;
      for (ActionId pa : st.prefix) {
        if (pa == atom::kEntityBase + static_cast<ActionId>(m)) {
          t[kF + 26] = 1.0f;
          break;
        }
      }
    }
  }

  // =========================================================================
  // 10. kTokConspiracy (ONLY when has_agora, skipping Zone::kExcluded)
  // =========================================================================
  if (has_agora) {
    for (MaterialIndex m = co_off; m < co_off + 16; ++m) {
      const auto& pl = d.materials[m];
      if (pl.zone == Zone::kExcluded || pl.zone == Zone::kBox || pl.zone == Zone::kDiscard) continue;
      const bool vis = is_visible_to(pl, me);
      const bool in_deck = (pl.zone == Zone::kDeck);
      if (in_deck && !vis) continue;
      if (!vis && pl.zone != Zone::kPlayerArea) continue;
      const int ent_id = vis ? (static_cast<int>(m) + 1) : 0;
      const int anc_idx = (vis && !in_deck) ? (kAnchorMaterialBase + static_cast<int>(m)) : -1;
      float* t = push_token(*out, ent_id, anc_idx, kTokConspiracy);
      if (vis && !in_deck) emitted[m] = true;
      t[kF + 0] = vis ? 1.0f : 0.0f;
      t[kF + 1] = (pl.zone == Zone::kSelection) ? 1.0f : 0.0f;
      t[kF + 2] = (pl.zone == Zone::kPlayerArea) ? 1.0f : 0.0f;
      t[kF + 3] = static_cast<float>(relative_owner(pl.owner, me));
      t[kF + 4] = ((pl.flags & static_cast<MaterialFlags>(MaterialFlag::kPrepared)) != 0) ? 1.0f : 0.0f;
      t[kF + 5] = ((pl.flags & static_cast<MaterialFlags>(MaterialFlag::kTriggered)) != 0) ? 1.0f : 0.0f;
      if (!vis && pl.owner == opp) {
        for (int cid = 0; cid < 16; ++cid) {
          t[kF + 6 + cid] = belief_consp_marginals[static_cast<std::size_t>(cid)];
        }
      }
      if (vis) {
        const int cid = static_cast<int>(m - co_off) + 1;
        const int act_p = (pl.owner == opp) ? opp : me;
        const int tgt_p = 1 - act_p;
        const bool valid_tgt = consp_has_valid_target(cid, act_p);
        const bool in_plan = (pl.zone == Zone::kPlayerArea) && consp_in_plan[static_cast<std::size_t>(cid - 1)];
        t[kF + 25] = valid_tgt ? 1.0f : 0.0f;
        if (in_plan) {
          if (cid == 2) {
            t[kF + 26] = static_cast<float>((static_cast<int>(d.players[tgt_p].coins) + 1) / 2) / 15.0f;
          } else if (cid == 12) {
            const int gain = 12 - static_cast<int>(d.senate_reserve[act_p]);
            const int loss = std::min<int>(d.players[tgt_p].coins,
                                           12 - static_cast<int>(d.senate_reserve[tgt_p]));
            t[kF + 26] = static_cast<float>(gain + loss) / 15.0f;
          }
        }
        t[kF + 27] = (cid == 6) ? 1.0f : 0.0f;
        t[kF + 28] = ((cid >= 1 && cid <= 4) || cid == 9 || cid == 11 || cid == 14 || cid == 15) ? 1.0f : 0.0f;
        t[kF + 31] = in_plan ? 1.0f : 0.0f;
        t[kF + 32] = in_plan ? clamp01(consp_vp_equiv[static_cast<std::size_t>(cid - 1)] / 12.0f) : 0.0f;
      }
      if (in_deck && vis) {
        t[kF + 23] = 1.0f;
        t[kF + 24] = clamp01(static_cast<float>(pl.position) / static_cast<float>(max_consp_deck_pos));
      }
      if (pl.zone == Zone::kSelection) {
        t[kF + 29] = clamp01(static_cast<float>(pl.position) / 6.0f);
      }
      if (vis) {
        for (ActionId pa : st.prefix) {
          if (pa == atom::kEntityBase + static_cast<ActionId>(m)) {
            t[kF + 30] = 1.0f;
            break;
          }
        }
      }
    }
  }

  // =========================================================================
  // 11. kTokBuiltCard (built buildings, discard, selection, foundations — skipping Zone::kExcluded)
  // =========================================================================
  for (MaterialIndex m = b_off; m < b_off + 91; ++m) {
    if (emitted[m]) continue;
    const auto& pl = d.materials[m];
    if (pl.zone == Zone::kExcluded) continue;
    if (pl.zone != Zone::kPlayerArea && pl.zone != Zone::kDiscard &&
        pl.zone != Zone::kSelection && pl.zone != Zone::kDraftPool &&
        pl.zone != Zone::kWonderFoundation && pl.zone != Zone::kConspiracyFoundation &&
        !(pl.zone == Zone::kBox && d.current.kind == NodeKind::kConstructBuildingFromBox)) continue;
    if (!is_visible_to(pl, me)) continue;
    const bool in_foundation =
        (pl.zone == Zone::kWonderFoundation || pl.zone == Zone::kConspiracyFoundation);
    const int anc_idx = in_foundation ? -1 : (kAnchorMaterialBase + static_cast<int>(m));
    float* t = push_token(*out, static_cast<int>(m) + 1, anc_idx, kTokBuiltCard);
    if (!in_foundation) emitted[m] = true;
    fill_building_features(t, m, pl, /*visible=*/true, /*on_board=*/false);
    t[kF + 66] = (pl.zone == Zone::kWonderFoundation) ? 1.0f : 0.0f;
    t[kF + 67] = (pl.zone == Zone::kConspiracyFoundation) ? 1.0f : 0.0f;
    t[kF + 68] = (pl.zone == Zone::kWonderFoundation && pl.position >= 1 && pl.position <= 16)
                     ? (static_cast<float>(pl.position) / 16.0f)
                     : 0.0f;
    for (ActionId pa : st.prefix) {
      if (pa == atom::kEntityBase + static_cast<ActionId>(m)) {
        t[kF + 78] = 1.0f;
        break;
      }
    }
  }
}

std::string SevenWondersDuelV2TokenEncoder::layout_json() {
  std::ostringstream oss;
  oss << "{"
      << "\"variable_tokens\":true,"
      << "\"token_positions\":true,"
      << "\"token_dim\":" << kTokenDim << ","
      << "\"num_token_types\":" << kNumTokenTypes << ","
      << "\"num_entity_ids\":" << kNumEntityIds << ","
      << "\"num_pointer_heads\":" << kNumPointerHeads << ","
      << "\"num_anchor_ids\":" << kNumAnchors << ","
      << "\"relation_key_column\":" << kRelKeyCol << ","
      << "\"relation_link_column\":" << kRelLinkCol << ","
      << "\"relation_link_count\":" << kRelLinkCount << ","
      << "\"relation_max_id\":" << kRelMaxId << ","
      << "\"action_space\":" << kActionSpace
      << "}";
  return oss.str();
}

}  // namespace board_ai::sevenwondersduel
