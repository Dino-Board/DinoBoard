#include "swd_encoder.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <sstream>

#include "core/swd_core_rules.h"
#include "swd_belief.h"

namespace board_ai::sevenwondersduel {

namespace {

using namespace core;
using namespace core::generated;

constexpr int kF = SevenWondersDuelTokenEncoder::kHeaderDim;  // 7

inline float clamp01(float v) { return std::max(0.0f, std::min(1.0f, v)); }

inline float* push_token(std::vector<float>& out, int entity_id, int anchor_idx,
                         int token_type, bool has_pos = false, int px = 0, int py = 0) {
  const std::size_t off = out.size();
  out.resize(off + SevenWondersDuelTokenEncoder::kTokenDim, 0.0f);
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

inline void set_rel(float* t, int key, int l0 = 0, int l1 = 0, int l2 = 0) {
  t[SevenWondersDuelTokenEncoder::kRelKeyCol] = static_cast<float>(key);
  t[SevenWondersDuelTokenEncoder::kRelLinkCol + 0] = static_cast<float>(l0);
  t[SevenWondersDuelTokenEncoder::kRelLinkCol + 1] = static_cast<float>(l1);
  t[SevenWondersDuelTokenEncoder::kRelLinkCol + 2] = static_cast<float>(l2);
}

inline int spendable_coins(const DuelStateData& d, int p) {
  return d.players[p].coins + d.players[p].astarte_coins;
}

// Official Pantheon cost gradient matching core/swd_core_rules.cpp:427 exactly:
//   game_start_player: spaces 1..6 cost 8, 7, 6, 5, 4, 3  (9 - space)
//   other player:      spaces 1..6 cost 3, 4, 5, 6, 7, 8  (space + 2)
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

// Live 10-category unrealized score breakdown (works during non-terminal turns!).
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

  for (std::int16_t id = 1; id <= static_cast<std::int16_t>(kDivinities.size()); ++id) {
    if (is_owned_by(data, mat_idx(MaterialKind::kDivinity, id), player)) {
      scores[4] += kDivinities[static_cast<std::size_t>(id - 1)].item.victory_points;
    }
  }
  scores[4] += data.players[static_cast<std::size_t>(player)].astarte_coins;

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
  if (is_owned_by(data, mat_idx(MaterialKind::kProgress, 13), player)) {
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
  constexpr std::array<int, 6> chamber_points{{1, 2, 3, 3, 2, 1}};
  for (std::size_t c = 0; c < 6; ++c) {
    if (data.senate_influence[static_cast<std::size_t>(player)][c] >
        data.senate_influence[static_cast<std::size_t>(1 - player)][c]) {
      scores[9] += chamber_points[c];
    }
  }
  return scores;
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
      r0 = SevenWondersDuelTokenEncoder::kRelResourceBase + (r - 1);
    } else if (c > best1) {
      best1 = c;
      r1 = SevenWondersDuelTokenEncoder::kRelResourceBase + (r - 1);
    }
  }
}

inline int primary_produced_resource_rel(const BuildingData& bd) {
  for (int r = 1; r <= 5; ++r) {
    if (bd.resources.values[static_cast<std::size_t>(r)] > 0) {
      return SevenWondersDuelTokenEncoder::kRelResourceBase + (r - 1);
    }
  }
  return 0;
}

inline bool is_visible_to(const MaterialPlacement& pl, int perspective) {
  return (pl.known_to & KnownToPlayer(perspective)) != 0;
}

inline int relative_owner(int owner, int perspective) {
  if (owner == perspective) return 1;
  if (owner == 1 - perspective) return -1;
  return 0;
}

}  // namespace

SevenWondersDuelTokenEncoder::SevenWondersDuelTokenEncoder() {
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

  // Global anchor
  bind(kAnchorGlobal, 0, atom::kConfirm);
  bind(kAnchorGlobal, 1, atom::kConspiratorPlace);
  bind(kAnchorGlobal, 2, atom::kConspire);

  // 183 material anchors
  for (int m = 0; m < sevenwondersduel::kMaterialCount; ++m) {
    bind(kAnchorMaterialBase + m, 0, atom::kEntityBase + m);
  }
  // 91 buildings get heads 1, 2, 3 for Discard, ConstructWonder sacrifice, PrepareConspiracy sacrifice
  const int b_offset = static_cast<int>(kMaterialOffsets[static_cast<std::size_t>(MaterialKind::kBuilding)]);  // 16
  for (int b = 0; b < atom::kBuildingCount; ++b) {
    bind(kAnchorMaterialBase + b_offset + b, 1, atom::kDiscardBase + b);
    bind(kAnchorMaterialBase + b_offset + b, 2, atom::kWonderMatBase + b);
    bind(kAnchorMaterialBase + b_offset + b, 3, atom::kConspMatBase + b);
  }

  // 6 Senate chambers
  for (int c = 0; c < 6; ++c) {
    bind(kAnchorChamberBase + c, 0, atom::kChamberBase + c);
    bind(kAnchorChamberBase + c, 1, atom::kChamberAltBase + c);
  }

  // 6 Pantheon spaces
  for (int s = 0; s < 6; ++s) {
    bind(kAnchorPantheonBase + s, 0, atom::kPantheonSlotBase + s);
  }

  // 2 Player anchors: seat-equivariant SelectStartPlayer(0..1) pointer head!
  bind(kAnchorPlayerBase + 0, 0, atom::kStartPlayerBase + 0);
  bind(kAnchorPlayerBase + 1, 0, atom::kStartPlayerBase + 1);
}

void SevenWondersDuelTokenEncoder::encode_features(
    const IGameState& masked_state, int perspective_player,
    const IBeliefTracker* tracker, std::vector<float>* out) const {
  out->clear();
  out->reserve(120 * kTokenDim);

  const auto& st = checked_cast<SevenWondersDuelState>(masked_state);
  const DuelStateData& d = st.synced_core().Data();
  const int me = perspective_player;
  const int opp = 1 - me;

  // Precompute board cards in current age & covering topology
  const int cur_age = d.tracks.age;
  const int display_age = (cur_age == 0) ? 1 : cur_age;
  std::vector<MaterialIndex> board_cards;
  board_cards.reserve(25);
  std::array<std::pair<int, int>, sevenwondersduel::kMaterialCount> card_rc{};
  int discarded_buildings_cnt = 0;
  for (MaterialIndex m = 0; m < sevenwondersduel::kMaterialCount; ++m) {
    const auto ref = ToMaterialRef(m);
    if (!ref || ref->kind != MaterialKind::kBuilding) continue;
    const auto& pl = d.materials[m];
    if (pl.zone == Zone::kDraftPool) {
      if (auto dp = DecodeDraftPosition(pl.position)) {
        if (dp->age == display_age) {
          board_cards.push_back(m);
          card_rc[m] = {dp->row, dp->column};
        }
      }
    } else if (pl.zone == Zone::kDiscard) {
      ++discarded_buildings_cnt;
    }
  }

  // Precompute mythology / offering tokens sitting on board positions & collected per player
  std::array<int, 4000> pos_myth_type{};
  std::array<bool, 4000> pos_has_offering{};
  std::array<std::array<bool, 6>, 2> player_has_myth{};
  std::array<int, 2> player_myth_count{};
  std::array<int, 2> player_offering_discount{};
  for (MaterialIndex m = 0; m < sevenwondersduel::kMaterialCount; ++m) {
    const auto ref = ToMaterialRef(m);
    const auto& pl = d.materials[m];
    if (!ref) continue;
    if (pl.zone == Zone::kBoard && pl.position >= 0 && pl.position < 4000) {
      if (ref->kind == MaterialKind::kMythology) {
        pos_myth_type[static_cast<std::size_t>(pl.position)] = kMythologyTokens[ref->id - 1].type;
      } else if (ref->kind == MaterialKind::kOffering) {
        pos_has_offering[static_cast<std::size_t>(pl.position)] = true;
      }
    } else if (pl.zone == Zone::kPlayerArea && (pl.owner == 0 || pl.owner == 1)) {
      if (ref->kind == MaterialKind::kMythology) {
        const int mt = kMythologyTokens[ref->id - 1].type;
        if (mt >= 1 && mt <= 5) player_has_myth[static_cast<std::size_t>(pl.owner)][static_cast<std::size_t>(mt)] = true;
        ++player_myth_count[static_cast<std::size_t>(pl.owner)];
      } else if (ref->kind == MaterialKind::kOffering) {
        player_offering_discount[static_cast<std::size_t>(pl.owner)] += kOfferingTokens[ref->id - 1].discount;
      }
    }
  }

  // Remaining Divinity cards per Mythology deck (for Gate evaluation) & Conspiracy deck size
  std::array<int, 6> div_deck_counts{};
  const MaterialIndex div_off = static_cast<MaterialIndex>(kMaterialOffsets[static_cast<std::size_t>(MaterialKind::kDivinity)]);
  for (MaterialIndex m = div_off; m < div_off + 15; ++m) {
    if (d.materials[m].zone == Zone::kDeck) {
      const int dt = kDivinities[m - div_off].type;
      if (dt >= 1 && dt <= 5) ++div_deck_counts[static_cast<std::size_t>(dt)];
    }
  }
  const MaterialIndex co_off = static_cast<MaterialIndex>(kMaterialOffsets[static_cast<std::size_t>(MaterialKind::kConspiracy)]);
  int consp_deck_size = 0;
  int max_consp_deck_pos = 1;
  std::array<int, 16> unseen_consp_pool{};
  int unseen_consp_pool_sz = 0;
  for (int c = 0; c < 16; ++c) {
    const auto& pl = d.materials[co_off + c];
    if (pl.zone == Zone::kDeck) {
      ++consp_deck_size;
      if (pl.position > max_consp_deck_pos) max_consp_deck_pos = pl.position;
    }
    if (!is_visible_to(pl, me)) {
      unseen_consp_pool[static_cast<std::size_t>(c)] = 1;
      ++unseen_consp_pool_sz;
    }
  }

  // Available (exposed) draft buildings & covering topology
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

  // Belief marginals (or exact uniform prior over unseen pool so Phase 1 -> Phase 2 has zero OOD!)
  const auto* bt = dynamic_cast<const SevenWondersDuelBeliefTracker*>(tracker);
  std::array<float, 16> belief_marginals{};
  bool has_learned_belief = false;
  if (bt) {
    has_learned_belief = bt->get_marginals(me, &belief_marginals);
  }
  int opp_hidden_consp_cnt = 0;
  for (int c = 0; c < 16; ++c) {
    const auto& pl = d.materials[co_off + c];
    if (!is_visible_to(pl, me) && pl.zone == Zone::kPlayerArea && pl.owner == opp &&
        (pl.flags & static_cast<MaterialFlags>(MaterialFlag::kTriggered)) == 0) {
      ++opp_hidden_consp_cnt;
    }
  }
  if (!has_learned_belief && opp_hidden_consp_cnt > 0 && unseen_consp_pool_sz > 0) {
    const float p_unif = clamp01(static_cast<float>(opp_hidden_consp_cnt) /
                                 static_cast<float>(unseen_consp_pool_sz));
    for (int c = 0; c < 16; ++c) {
      belief_marginals[static_cast<std::size_t>(c)] = unseen_consp_pool[static_cast<std::size_t>(c)] ? p_unif : 0.0f;
    }
  }

  // Precompute player summaries & unrealized potential VP for BOTH players!
  const auto me_res = rules::ProducedResources(d, me);
  const auto opp_res = rules::ProducedResources(d, opp);
  const int me_sci = rules::DistinctScientificSymbols(d, me);
  const int opp_sci = rules::DistinctScientificSymbols(d, opp);
  const int me_vp = rules::CivilianScore(d, me);
  const int opp_vp = rules::CivilianScore(d, opp);
  const int built_wonders_total = rules::BuiltWonderCount(d);
  const int rem_wonder_slots = std::max(0, 7 - built_wonders_total);

  std::array<int, 2> unrealized_wonder_vp{};
  std::array<int, 2> unrealized_grand_temple_vp{};
  const MaterialIndex w_off = static_cast<MaterialIndex>(kMaterialOffsets[static_cast<std::size_t>(MaterialKind::kWonder)]);
  for (int p = 0; p < 2; ++p) {
    std::vector<int> unbuilt_vps;
    for (MaterialIndex m = w_off; m < w_off + 16; ++m) {
      const auto& pl = d.materials[m];
      if (pl.zone == Zone::kPlayerArea && pl.owner == p &&
          (pl.flags & static_cast<MaterialFlags>(MaterialFlag::kConstructed)) == 0) {
        unbuilt_vps.push_back(kWonders[m - w_off].item.victory_points);
      }
    }
    std::sort(unbuilt_vps.rbegin(), unbuilt_vps.rend());
    for (int i = 0; i < std::min<int>(rem_wonder_slots, static_cast<int>(unbuilt_vps.size())); ++i) {
      unrealized_wonder_vp[static_cast<std::size_t>(p)] += unbuilt_vps[static_cast<std::size_t>(i)];
    }
    // Grand Temple unrealized VP: count already-built Grand Temples vs held Mythology tokens (up to 3 total)
    int built_gt = 0;
    const MaterialIndex b_off_tmp = static_cast<MaterialIndex>(kMaterialOffsets[static_cast<std::size_t>(MaterialKind::kBuilding)]);
    for (int gid = 87; gid <= 91; ++gid) {
      if (is_owned_by(d, b_off_tmp + (gid - 1), p)) ++built_gt;
    }
    const int cur_gt_vp = built_gt >= 3 ? 21 : built_gt == 2 ? 12 : built_gt == 1 ? 5 : 0;
    const int pot_gt = std::min(3, std::max(built_gt, player_myth_count[static_cast<std::size_t>(p)]));
    const int pot_gt_vp = pot_gt >= 3 ? 21 : pot_gt == 2 ? 12 : pot_gt == 1 ? 5 : 0;
    unrealized_grand_temple_vp[static_cast<std::size_t>(p)] = std::max(0, pot_gt_vp - cur_gt_vp);
  }
  const int me_proj_vp = me_vp + unrealized_wonder_vp[static_cast<std::size_t>(me)] +
                         unrealized_grand_temple_vp[static_cast<std::size_t>(me)];
  const int opp_proj_vp = opp_vp + unrealized_wonder_vp[static_cast<std::size_t>(opp)] +
                          unrealized_grand_temple_vp[static_cast<std::size_t>(opp)];

  int me_chambers = 0, opp_chambers = 0;
  for (int c = 0; c < 6; ++c) {
    if (d.senate_influence[me][c] > d.senate_influence[opp][c]) ++me_chambers;
    else if (d.senate_influence[opp][c] > d.senate_influence[me][c]) ++opp_chambers;
  }

  // Signed conflict from perspective (+9 = me military win, -9 = opp military win)
  const int conflict_sign = (me == d.tracks.game_start_player) ? 1 : -1;
  const int persp_conflict = conflict_sign * static_cast<int>(d.tracks.conflict_position);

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
    // Explicit absolute-seat & conflict-axis orientation disambiguators (fixes P0 #2!)
    t[kF + 6] = (me == 0) ? 1.0f : 0.0f;
    t[kF + 7] = (me == d.tracks.game_start_player) ? 1.0f : 0.0f;
    t[kF + 8] = (d.tracks.age_start_player == me) ? 1.0f : 0.0f;

    // Conflict track (both perspective-rotated AND raw absolute coordinates for Minerva/MilitaryToken actions)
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

    // Tempo, board parity, wonder cap, extra turns, pending depth
    t[kF + 24] = static_cast<float>(board_cards.size()) / 25.0f;
    t[kF + 25] = static_cast<float>(avail_vec.size()) / 10.0f;
    t[kF + 26] = (board_cards.size() % 2 == 1) ? 1.0f : 0.0f;
    t[kF + 27] = static_cast<float>(built_wonders_total) / 7.0f;
    t[kF + 28] = (built_wonders_total >= 7) ? 1.0f : 0.0f;
    t[kF + 29] = (d.pending_turn && d.pending_turn->extra_turn && d.pending_turn->actor == me) ? 1.0f : 0.0f;
    t[kF + 30] = (d.pending_turn && d.pending_turn->extra_turn && d.pending_turn->actor == opp) ? 1.0f : 0.0f;
    t[kF + 31] = d.may_trigger_prepared_conspiracy ? 1.0f : 0.0f;
    t[kF + 32] = static_cast<float>(d.pending.size()) / 8.0f;

    // 4 Victory path threat bars + live & projected VP differentials
    t[kF + 33] = static_cast<float>(me_sci) / 6.0f;
    t[kF + 34] = static_cast<float>(opp_sci) / 6.0f;
    t[kF + 35] = (me_sci >= 5) ? 1.0f : 0.0f;
    t[kF + 36] = (opp_sci >= 5) ? 1.0f : 0.0f;
    t[kF + 37] = static_cast<float>(me_chambers) / 6.0f;
    t[kF + 38] = static_cast<float>(opp_chambers) / 6.0f;
    t[kF + 39] = (me_chambers >= 5) ? 1.0f : 0.0f;
    t[kF + 40] = (opp_chambers >= 5) ? 1.0f : 0.0f;
    t[kF + 41] = clamp01((static_cast<float>(me_vp - opp_vp) + 40.0f) / 80.0f);
    t[kF + 42] = clamp01((static_cast<float>(me_proj_vp - opp_proj_vp) + 50.0f) / 100.0f);
    t[kF + 43] = static_cast<float>(me_vp) / 80.0f;
    t[kF + 44] = static_cast<float>(opp_vp) / 80.0f;
    t[kF + 45] = static_cast<float>(consp_deck_size) / 16.0f;
    t[kF + 46] = static_cast<float>(discarded_buildings_cnt) / 20.0f;

    // Factored prefix intent
    t[kF + 47] = static_cast<float>(st.prefix.size()) / static_cast<float>(kMaxPrefix);
    if (!st.prefix.empty()) {
      const ActionId p0 = st.prefix[0];
      t[kF + 48] = (p0 >= atom::kWonderMatBase && p0 < atom::kWonderMatBase + atom::kBuildingCount) ? 1.0f : 0.0f;
      t[kF + 49] = (p0 >= atom::kConspMatBase && p0 < atom::kConspMatBase + atom::kBuildingCount) ? 1.0f : 0.0f;
      t[kF + 50] = (p0 >= atom::kPantheonSlotBase && p0 < atom::kPantheonSlotBase + 6) ? 1.0f : 0.0f;
      t[kF + 51] = (p0 >= atom::kChamberAltBase && p0 < atom::kChamberAltBase + 6) ? 1.0f : 0.0f;
      t[kF + 52] = (p0 >= atom::kEntityBase + 122 && p0 < atom::kEntityBase + 138) ? 1.0f : 0.0f;
    }

    // Remaining cards in each of the 5 Mythology decks (Gate EV!)
    for (int dt = 1; dt <= 5; ++dt) {
      t[kF + 53 + (dt - 1)] = static_cast<float>(div_deck_counts[static_cast<std::size_t>(dt)]) / 3.0f;
    }

    // Compact tracker behavioral summary
    if (bt) {
      const auto opp_u = static_cast<std::size_t>(opp);
      const auto me_u = static_cast<std::size_t>(me);
      t[kF + 58] = static_cast<float>(bt->conspire_counts()[opp_u]) / 5.0f;
      t[kF + 59] = static_cast<float>(bt->prepare_counts()[opp_u]) / 5.0f;
      const int lp = bt->last_prepare_step()[opp_u];
      t[kF + 60] = (lp >= 0) ? clamp01(static_cast<float>(bt->public_event_count() - lp) / 40.0f) : 0.0f;
      const int lt = bt->last_top_deck_step()[me_u];
      const int lc = bt->last_conspire_step()[opp_u];
      t[kF + 61] = (lt >= 0 && lc > lt) ? 1.0f : 0.0f;
    }
  }

  // =========================================================================
  // 2. kTokDecision (1 token: lossless 49-kind NodeKind + exact current.source!)
  // =========================================================================
  {
    int src_entity_id = 0;
    int src_rel_link = 0;
    const auto src_mat = DecodeMaterialNodeSource(d.current.source);
    const auto src_mil = DecodeMilitaryTokenNodeSource(d.current.source);
    if (src_mat.has_value()) {
      // Only expose material entity_id if visible to perspective (never leak hidden source!)
      const MaterialIndex sm = *src_mat;
      if (is_visible_to(d.materials[sm], me)) {
        src_entity_id = static_cast<int>(sm) + 1;
        if (const auto sref = ToMaterialRef(sm)) {
          if (sref->kind == MaterialKind::kBuilding) {
            src_rel_link = kRelBuildingBase + (sref->id - 1);
          } else if (sref->kind == MaterialKind::kDivinity) {
            const int dt = kDivinities[static_cast<std::size_t>(sref->id - 1)].type;
            if (dt >= 1 && dt <= 5) src_rel_link = kRelDivTypeBase + (dt - 1);
          }
        }
      }
    }
    float* t = push_token(*out, src_entity_id, -1, kTokDecision);
    const int nk_idx = static_cast<int>(d.current.kind);
    if (nk_idx >= 0 && nk_idx < 49) {
      t[kF + nk_idx] = 1.0f;  // Lossless one-hot over all 49 NodeKinds!
    }
    t[kF + 49] = (d.current.source != kNoNodeSource) ? 1.0f : 0.0f;
    t[kF + 50] = (src_entity_id > 0) ? 1.0f : 0.0f;
    if (src_mil.has_value() && *src_mil < 4) {
      t[kF + 51 + static_cast<int>(*src_mil)] = 1.0f;
    }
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
    if (src_rel_link > 0) {
      set_rel(t, 0, src_rel_link);
    }
  }

  // =========================================================================
  // 3. kTokPlayer (2 tokens: self, opponent — anchored for seat-equivariant SelectStartPlayer!)
  // =========================================================================
  for (int rel_p = 0; rel_p < 2; ++rel_p) {
    const int p = (rel_p == 0) ? me : opp;
    const auto& res = (rel_p == 0) ? me_res : opp_res;
    float* t = push_token(*out, 0, kAnchorPlayerBase + p, kTokPlayer);
    t[kF + 0] = (rel_p == 0) ? 1.0f : 0.0f;  // is_self
    t[kF + 1] = (d.current.actor == p) ? 1.0f : 0.0f;
    t[kF + 2] = (p == d.tracks.game_start_player) ? 1.0f : 0.0f;
    t[kF + 3] = static_cast<float>(d.players[p].coins) / 25.0f;
    t[kF + 4] = static_cast<float>(d.players[p].astarte_coins) / 7.0f;
    t[kF + 5] = static_cast<float>(spendable_coins(d, p)) / 25.0f;
    for (int r = 0; r < 5; ++r) {
      t[kF + 6 + r] = static_cast<float>(res[static_cast<std::size_t>(r)]) / 5.0f;
    }
    for (int bt_i = 1; bt_i <= 8; ++bt_i) {
      t[kF + 11 + (bt_i - 1)] = static_cast<float>(rules::BuiltBuildingCount(d, p, static_cast<BuildingType>(bt_i))) / 8.0f;
    }
    std::array<bool, 5> fixed_trade{};
    int brown_choice = 0, grey_choice = 0, own_wonders_built = 0, own_wonders_unbuilt = 0;
    int own_unprep_consp = 0, own_prep_consp = 0, own_offerings = 0, own_progress = 0;
    std::array<int, 8> sci_sym_counts{};
    for (MaterialIndex m = 0; m < sevenwondersduel::kMaterialCount; ++m) {
      const auto& pl = d.materials[m];
      if (pl.owner != p) continue;
      const auto ref = ToMaterialRef(m);
      if (!ref) continue;
      if (ref->kind == MaterialKind::kBuilding && pl.zone == Zone::kPlayerArea) {
        const auto& bd = kBuildings[ref->id - 1];
        for (int r = 1; r <= 5; ++r) {
          if (bd.fixed_price_resources.values[static_cast<std::size_t>(r)] > 0) {
            fixed_trade[static_cast<std::size_t>(r - 1)] = true;
          }
        }
        if (bd.item.resource_choice_mask != 0) {
          if (bd.item.resource_choice_mask & 0x0E) ++brown_choice;
          if (bd.item.resource_choice_mask & 0x30) ++grey_choice;
        }
        if (bd.item.scientific_symbol >= 1 && bd.item.scientific_symbol <= 7) {
          ++sci_sym_counts[static_cast<std::size_t>(bd.item.scientific_symbol)];
        }
      } else if (ref->kind == MaterialKind::kWonder && pl.zone == Zone::kPlayerArea) {
        if ((pl.flags & static_cast<MaterialFlags>(MaterialFlag::kConstructed)) != 0) ++own_wonders_built;
        else ++own_wonders_unbuilt;
      } else if (ref->kind == MaterialKind::kProgress && pl.zone == Zone::kPlayerArea) {
        ++own_progress;
        const int sym = kProgressTokens[ref->id - 1].scientific_symbol;
        if (sym >= 1 && sym <= 7) ++sci_sym_counts[static_cast<std::size_t>(sym)];
      } else if (ref->kind == MaterialKind::kConspiracy && pl.zone == Zone::kPlayerArea) {
        if ((pl.flags & static_cast<MaterialFlags>(MaterialFlag::kTriggered)) == 0) {
          if ((pl.flags & static_cast<MaterialFlags>(MaterialFlag::kPrepared)) != 0) ++own_prep_consp;
          else ++own_unprep_consp;
        }
      } else if (ref->kind == MaterialKind::kOffering && pl.zone == Zone::kPlayerArea) {
        ++own_offerings;
      }
    }
    int sci_pairs = 0;
    for (int s = 1; s <= 7; ++s) {
      if (sci_sym_counts[static_cast<std::size_t>(s)] >= 2) ++sci_pairs;
    }

    for (int r = 0; r < 5; ++r) t[kF + 19 + r] = fixed_trade[static_cast<std::size_t>(r)] ? 1.0f : 0.0f;
    t[kF + 24] = static_cast<float>(brown_choice) / 3.0f;
    t[kF + 25] = static_cast<float>(grey_choice) / 3.0f;
    t[kF + 26] = static_cast<float>(own_wonders_built) / 4.0f;
    t[kF + 27] = static_cast<float>(own_wonders_unbuilt) / 4.0f;
    t[kF + 28] = static_cast<float>(own_progress) / 6.0f;
    t[kF + 29] = static_cast<float>(own_unprep_consp) / 3.0f;
    t[kF + 30] = static_cast<float>(own_prep_consp) / 3.0f;
    t[kF + 31] = static_cast<float>(own_offerings) / 3.0f;
    t[kF + 32] = static_cast<float>(player_offering_discount[static_cast<std::size_t>(p)]) / 7.0f;
    t[kF + 33] = static_cast<float>(d.senate_reserve[p]) / 12.0f;
    t[kF + 34] = static_cast<float>(rel_p == 0 ? me_chambers : opp_chambers) / 6.0f;
    t[kF + 35] = static_cast<float>(rel_p == 0 ? me_sci : opp_sci) / 6.0f;
    for (int s = 1; s <= 7; ++s) {
      t[kF + 36 + (s - 1)] = std::min(1.0f, static_cast<float>(sci_sym_counts[static_cast<std::size_t>(s)]) / 2.0f);
    }
    // Collected Mythology tokens (types 1..5 -> Grand Temple free link & Mysticism VP!)
    for (int mt = 1; mt <= 5; ++mt) {
      t[kF + 43 + (mt - 1)] = player_has_myth[static_cast<std::size_t>(p)][static_cast<std::size_t>(mt)] ? 1.0f : 0.0f;
    }
    // Live 10-category unrealized score breakdown (NON-ZERO during play for BOTH me and opp!)
    const auto live_cats = compute_live_score_categories(d, p);
    for (int k = 0; k < 10; ++k) {
      t[kF + 48 + k] = static_cast<float>(live_cats[static_cast<std::size_t>(k)]) / 30.0f;
    }
    const int p_vp = (rel_p == 0) ? me_vp : opp_vp;
    t[kF + 58] = static_cast<float>(p_vp) / 80.0f;
    t[kF + 59] = static_cast<float>(rules::BlueVictoryPoints(d, p)) / 30.0f;
    // Unrealized endgame VP potentials (unbuilt wonders & Grand Temple conversions)
    t[kF + 60] = static_cast<float>(unrealized_wonder_vp[static_cast<std::size_t>(p)]) / 25.0f;
    t[kF + 61] = static_cast<float>(unrealized_grand_temple_vp[static_cast<std::size_t>(p)]) / 21.0f;
    t[kF + 62] = static_cast<float>(rel_p == 0 ? me_proj_vp : opp_proj_vp) / 100.0f;
    t[kF + 63] = is_constructed_wonder(d, mat_idx(MaterialKind::kWonder, 15), p) ? 1.0f : 0.0f;  // Sanctuary (-2 Pantheon)
    t[kF + 64] = static_cast<float>(sci_pairs) / 3.0f;
    t[kF + 65] = static_cast<float>(player_myth_count[static_cast<std::size_t>(p)]) / 5.0f;
  }

  // Track emitted materials so no non-zero anchor_id is ever duplicated
  std::array<bool, sevenwondersduel::kMaterialCount> emitted{};

  // =========================================================================
  // 4. kTokChamber (6 tokens, anchors kAnchorChamberBase + 0..5)
  // =========================================================================
  constexpr std::array<float, 6> kChamberVpNorm{{1.0f / 3.0f, 2.0f / 3.0f, 1.0f, 1.0f, 2.0f / 3.0f, 1.0f / 3.0f}};
  for (int c = 0; c < 6; ++c) {
    int decree_id = 0;
    bool decree_faceup = false;
    MaterialIndex decree_mat = kNoMaterialIndex;
    for (MaterialIndex m = kMaterialOffsets[static_cast<std::size_t>(MaterialKind::kDecree)];
         m < kMaterialOffsets[static_cast<std::size_t>(MaterialKind::kDecree)] + 16; ++m) {
      const auto& pl = d.materials[m];
      if (pl.zone == Zone::kSenate && pl.position == c + 1) {
        decree_mat = m;
        if (is_visible_to(pl, me)) {
          decree_id = static_cast<int>(m - kMaterialOffsets[static_cast<std::size_t>(MaterialKind::kDecree)]) + 1;
          decree_faceup = (pl.flags & static_cast<MaterialFlags>(MaterialFlag::kFaceUp)) != 0;
        }
        break;
      }
    }
    const int ent_id = (decree_id > 0) ? (static_cast<int>(decree_mat) + 1) : 0;
    float* t = push_token(*out, ent_id, kAnchorChamberBase + c, kTokChamber);
    const int my_inf = d.senate_influence[me][c];
    const int op_inf = d.senate_influence[opp][c];
    t[kF + 0] = static_cast<float>(c) / 5.0f;
    t[kF + 1] = (c < 2) ? 1.0f : 0.0f;
    t[kF + 2] = (c >= 2 && c < 4) ? 1.0f : 0.0f;
    t[kF + 3] = (c >= 4) ? 1.0f : 0.0f;
    t[kF + 4] = static_cast<float>(my_inf) / 6.0f;
    t[kF + 5] = static_cast<float>(op_inf) / 6.0f;
    t[kF + 6] = static_cast<float>(my_inf - op_inf) / 6.0f;
    t[kF + 7] = (my_inf > op_inf) ? 1.0f : 0.0f;
    t[kF + 8] = (op_inf > my_inf) ? 1.0f : 0.0f;
    t[kF + 9] = (my_inf == op_inf) ? 1.0f : 0.0f;
    t[kF + 10] = (decree_id > 0) ? 1.0f : 0.0f;
    t[kF + 11] = decree_faceup ? 1.0f : 0.0f;
    if (decree_id >= 1 && decree_id <= 16) {
      t[kF + 12 + (decree_id - 1)] = 1.0f;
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
    t[kF + 31] = kChamberVpNorm[static_cast<std::size_t>(c)];  // Chamber VP weight (1/2/3/3/2/1)

    set_rel(t, kRelChamberBase + c);
  }

  // =========================================================================
  // 5. kTokPantheonSlot (6 tokens, anchors kAnchorPantheonBase + 0..5)
  // =========================================================================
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
    const int my_eff = std::max(0, my_base - (is_constructed_wonder(d, mat_idx(MaterialKind::kWonder, 15), me) ? 2 : 0) -
                                       player_offering_discount[static_cast<std::size_t>(me)]);
    const int op_eff = std::max(0, op_base - (is_constructed_wonder(d, mat_idx(MaterialKind::kWonder, 15), opp) ? 2 : 0) -
                                       player_offering_discount[static_cast<std::size_t>(opp)]);
    t[kF + 0] = static_cast<float>(s) / 5.0f;
    t[kF + 1] = static_cast<float>(my_base) / 8.0f;
    t[kF + 2] = static_cast<float>(op_base) / 8.0f;
    t[kF + 3] = occupied ? 1.0f : 0.0f;
    t[kF + 4] = faceup ? 1.0f : 0.0f;
    t[kF + 5] = known_to_me ? 1.0f : 0.0f;
    if (div_type >= 1 && div_type <= 5) {
      t[kF + 6 + (div_type - 1)] = 1.0f;
    }
    if (!st.prefix.empty() && st.prefix[0] == atom::kPantheonSlotBase + s) t[kF + 11] = 1.0f;
    t[kF + 12] = static_cast<float>(my_eff) / 8.0f;
    t[kF + 13] = static_cast<float>(op_eff) / 8.0f;
    // BGA Pantheon tell: who placed this hidden divinity?
    if (bt) {
      const int plcr = bt->pantheon_placer()[static_cast<std::size_t>(s)];
      t[kF + 14] = (plcr == me + 1) ? 1.0f : 0.0f;
      t[kF + 15] = (plcr == opp + 1) ? 1.0f : 0.0f;
    }
    set_rel(t, (div_type >= 1 && div_type <= 5) ? (kRelDivTypeBase + (div_type - 1)) : 0);
  }

  // Helper to fill common building features onto token `t` (fits cleanly in [kF+0 .. kF+62])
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
    if (bd.age >= 1 && bd.age <= 6) t[kF + 6 + (bd.age - 1)] = 1.0f;

    if (on_board) {
      t[kF + 12] = is_exposed[m] ? 1.0f : 0.0f;
      t[kF + 13] = static_cast<float>(covered_by_cnt[m]) / 2.0f;
      t[kF + 14] = static_cast<float>(covers_cnt[m]) / 2.0f;
      if (pl.position >= 0 && pl.position < 4000) {
        const int mt = pos_myth_type[static_cast<std::size_t>(pl.position)];
        if (mt >= 1 && mt <= 5) t[kF + 15 + (mt - 1)] = 1.0f;
        t[kF + 20] = pos_has_offering[static_cast<std::size_t>(pl.position)] ? 1.0f : 0.0f;
      }
    }

    if (!visible) return;  // Never leak hidden building identity!

    const int bt_i = static_cast<int>(bd.type);
    if (bt_i >= 1 && bt_i <= 8) t[kF + 21 + (bt_i - 1)] = 1.0f;
    t[kF + 29] = (bd.subtype == BuildingSubtype::kPolitician) ? 1.0f : 0.0f;
    t[kF + 30] = (bd.subtype == BuildingSubtype::kConspirator) ? 1.0f : 0.0f;
    t[kF + 31] = static_cast<float>(bd.item.victory_points) / 10.0f;
    t[kF + 32] = static_cast<float>(bd.item.military) / 3.0f;
    t[kF + 33] = static_cast<float>(bd.item.coins) / 10.0f;
    // 7-dim science symbol one-hot (replaces lossy scalar!)
    if (bd.item.scientific_symbol >= 1 && bd.item.scientific_symbol <= 7) {
      t[kF + 34 + (bd.item.scientific_symbol - 1)] = 1.0f;
    }
    t[kF + 41] = (bd.linked_building > 0) ? 1.0f : 0.0f;
    // Dedicated SnakeMarked channel (no longer overwritten by prefix!)
    t[kF + 42] = ((pl.flags & static_cast<MaterialFlags>(MaterialFlag::kSnakeMarked)) != 0) ? 1.0f : 0.0f;
    // t[kF + 43] reserved for prefix_selected (set by caller on draft cards)

    // Resource costs (Coin + 5 resources)
    for (int r = 0; r < 6; ++r) {
      t[kF + 44 + r] = static_cast<float>(bd.item.cost.values[static_cast<std::size_t>(r)]) / 4.0f;
    }
    // Produced resources (5)
    for (int r = 1; r <= 5; ++r) {
      t[kF + 50 + (r - 1)] = static_cast<float>(bd.resources.values[static_cast<std::size_t>(r)]) / 2.0f;
    }

    // Derived tactical payment preview for BOTH me & opp (including opp chain_free!)
    if (on_board || pl.zone == Zone::kSelection) {
      const auto mp = rules::MinimumPayment(d, me, m);
      const auto op = rules::MinimumPayment(d, opp, m);
      const int my_total = mp.coin_cost + mp.trade_cost;
      const int op_total = op.coin_cost + op.trade_cost;
      t[kF + 55] = static_cast<float>(my_total) / 15.0f;
      t[kF + 56] = (my_total <= spendable_coins(d, me)) ? 1.0f : 0.0f;
      t[kF + 57] = mp.chain_free ? 1.0f : 0.0f;
      t[kF + 58] = static_cast<float>(op_total) / 15.0f;
      t[kF + 59] = (op_total <= spendable_coins(d, opp)) ? 1.0f : 0.0f;
      t[kF + 60] = op.chain_free ? 1.0f : 0.0f;
    }
    if (bd.age == 6) {
      const int gt_type = (ref->id - 87) + 1;
      if (gt_type >= 1 && gt_type <= 5) {
        t[kF + 61] = player_has_myth[static_cast<std::size_t>(me)][static_cast<std::size_t>(gt_type)] ? 1.0f : 0.0f;
        t[kF + 62] = player_has_myth[static_cast<std::size_t>(opp)][static_cast<std::size_t>(gt_type)] ? 1.0f : 0.0f;
      }
    }

    // Relations
    int l0 = (bd.linked_building > 0) ? (kRelBuildingBase + (bd.linked_building - 1)) : 0;
    int l1 = 0, l2 = 0;
    if (bd.type == BuildingType::kSenator && bd.senate_section >= 1 && bd.senate_section <= 3) {
      const int ch0 = (bd.senate_section - 1) * 2;
      l1 = kRelChamberBase + ch0;
      l2 = kRelChamberBase + ch0 + 1;
    } else if (bd.age == 6) {
      const int gt_type = (ref->id - 87) + 1;
      if (gt_type >= 1 && gt_type <= 5) l1 = kRelDivTypeBase + (gt_type - 1);
      top_two_cost_resource_rels(bd.item.cost, l2, l0);
      if (l0 == 0 && bd.linked_building > 0) l0 = kRelBuildingBase + (bd.linked_building - 1);
    } else {
      top_two_cost_resource_rels(bd.item.cost, l1, l2);
    }
    int rkey = kRelBuildingBase + (ref->id - 1);
    if (bd.type == BuildingType::kBrown || bd.type == BuildingType::kGrey) {
      int pr = primary_produced_resource_rel(bd);
      if (pr > 0) rkey = pr;
    }
    set_rel(t, rkey, l0, l1, l2);
  };

  // =========================================================================
  // 6. kTokDraftCard (pyramid cards in current age, 2D pos = col, row)
  // =========================================================================
  for (MaterialIndex m : board_cards) {
    const auto& pl = d.materials[m];
    const bool vis = is_visible_to(pl, me);
    const auto [row, col] = card_rc[m];
    const int ent_id = vis ? (static_cast<int>(m) + 1) : 0;
    const int anc_idx = vis ? (kAnchorMaterialBase + static_cast<int>(m)) : -1;
    float* t = push_token(*out, ent_id, anc_idx, kTokDraftCard, /*has_pos=*/true, col, row);
    fill_building_features(t, m, pl, vis, /*on_board=*/true);
    if (vis) emitted[m] = true;
    if (vis && !st.prefix.empty()) {
      const int b_idx = static_cast<int>(m) - 16;
      if (st.prefix[0] == atom::kWonderMatBase + b_idx || st.prefix[0] == atom::kConspMatBase + b_idx) {
        t[kF + 43] = 1.0f;  // Dedicated prefix_selected channel!
      }
    }
  }

  // =========================================================================
  // 7. kTokWonder (draft pool + player areas)
  // =========================================================================
  for (MaterialIndex m = w_off; m < w_off + 16; ++m) {
    const auto& pl = d.materials[m];
    if (pl.zone == Zone::kBox || pl.zone == Zone::kDeck) continue;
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
      const auto mp = rules::MinimumPayment(d, pl.owner, m);
      const int tot = mp.coin_cost + mp.trade_cost;
      t[kF + 17] = static_cast<float>(tot) / 15.0f;
      t[kF + 18] = (tot <= spendable_coins(d, pl.owner)) ? 1.0f : 0.0f;
    }
    int l0 = 0, l1 = 0;
    top_two_cost_resource_rels(wd.item.cost, l0, l1);
    set_rel(t, 0, l0, l1, 0);
  }

  // =========================================================================
  // 8. kTokProgress (board, player areas, selection, conspiracy foundation)
  // =========================================================================
  const MaterialIndex pt_off = static_cast<MaterialIndex>(kMaterialOffsets[static_cast<std::size_t>(MaterialKind::kProgress)]);
  for (MaterialIndex m = pt_off; m < pt_off + 15; ++m) {
    const auto& pl = d.materials[m];
    if (pl.zone == Zone::kBox || pl.zone == Zone::kDeck) continue;
    if (!is_visible_to(pl, me)) continue;
    const auto& item = kProgressTokens[m - pt_off];
    float* t = push_token(*out, static_cast<int>(m) + 1, kAnchorMaterialBase + static_cast<int>(m), kTokProgress);
    emitted[m] = true;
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
  }

  // =========================================================================
  // 9. kTokDivinity (Pantheon, Selection, PlayerArea + KNOWN TOP-OF-DECK DIVINITIES + Offerings!)
  // =========================================================================
  for (MaterialIndex m = div_off; m < div_off + 16; ++m) {
    const auto& pl = d.materials[m];
    if (pl.zone == Zone::kBox || pl.zone == Zone::kDiscard) continue;
    if (!is_visible_to(pl, me)) continue;
    const bool in_deck = (pl.zone == Zone::kDeck);
    const auto& dd = kDivinities[m - div_off];
    // Known top-of-deck Divinities (BGA #1 Gate trick!) get anchor = -1 so they never collide with clickable actions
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
    }
    t[kF + 15] = static_cast<float>(dd.item.victory_points) / 10.0f;
    t[kF + 16] = static_cast<float>(dd.item.military) / 3.0f;
    t[kF + 17] = static_cast<float>(dd.item.coins) / 10.0f;
    t[kF + 20] = in_deck ? 1.0f : 0.0f;  // Known top-of-deck Divinity (Gate planning!)
    const int rel_key = (dd.type >= 1 && dd.type <= 5) ? (kRelDivTypeBase + (dd.type - 1)) : 0;
    set_rel(t, rel_key, rel_key);
  }
  // Visible offering tokens held by players
  const MaterialIndex off_off = static_cast<MaterialIndex>(kMaterialOffsets[static_cast<std::size_t>(MaterialKind::kOffering)]);
  for (MaterialIndex m = off_off; m < off_off + 3; ++m) {
    const auto& pl = d.materials[m];
    if (pl.zone != Zone::kPlayerArea) continue;
    if (!is_visible_to(pl, me)) continue;
    float* t = push_token(*out, static_cast<int>(m) + 1, kAnchorMaterialBase + static_cast<int>(m), kTokDivinity);
    emitted[m] = true;
    t[kF + 2] = 1.0f;
    t[kF + 3] = static_cast<float>(relative_owner(pl.owner, me));
    t[kF + 18] = 1.0f;  // is_offering flag
    t[kF + 19] = static_cast<float>(kOfferingTokens[m - off_off].discount) / 4.0f;
  }

  // =========================================================================
  // 10. kTokConspiracy (visible own/triggered/selection + KNOWN IN-DECK + anonymous opp hidden with belief prior!)
  // =========================================================================
  for (MaterialIndex m = co_off; m < co_off + 16; ++m) {
    const auto& pl = d.materials[m];
    if (pl.zone == Zone::kBox || pl.zone == Zone::kDiscard) continue;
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
      // Always populated: learned belief marginals OR exact uniform prior over unseen pool (zero Phase 1->2 OOD!)
      for (int cid = 0; cid < 16; ++cid) {
        t[kF + 6 + cid] = belief_marginals[static_cast<std::size_t>(cid)];
      }
      t[kF + 22] = has_learned_belief ? 1.0f : 0.0f;
    }
    if (in_deck && vis) {
      t[kF + 23] = 1.0f;  // Known in Conspiracy deck (BGA #2 top/bottom memory!)
      t[kF + 24] = clamp01(static_cast<float>(pl.position) / static_cast<float>(max_consp_deck_pos));
    }
  }

  // =========================================================================
  // 11. kTokBuiltCard (built buildings, discard pile, selection buildings — visible only)
  // =========================================================================
  const MaterialIndex b_off = static_cast<MaterialIndex>(kMaterialOffsets[static_cast<std::size_t>(MaterialKind::kBuilding)]);
  for (MaterialIndex m = b_off; m < b_off + 91; ++m) {
    if (emitted[m]) continue;
    const auto& pl = d.materials[m];
    if (pl.zone != Zone::kPlayerArea && pl.zone != Zone::kDiscard &&
        pl.zone != Zone::kSelection && pl.zone != Zone::kDraftPool &&
        !(pl.zone == Zone::kBox && d.current.kind == NodeKind::kConstructBuildingFromBox)) continue;
    if (!is_visible_to(pl, me)) continue;
    float* t = push_token(*out, static_cast<int>(m) + 1, kAnchorMaterialBase + static_cast<int>(m), kTokBuiltCard);
    emitted[m] = true;
    fill_building_features(t, m, pl, /*visible=*/true, /*on_board=*/false);
  }
}

std::string SevenWondersDuelTokenEncoder::layout_json() {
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
