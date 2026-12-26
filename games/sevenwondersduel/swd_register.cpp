#include <algorithm>
#include <any>
#include <array>
#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

#include "../../engine/core/game_registry.h"
#include "../../heuristic/random_heuristic.h"
#include "core/swd_core_rules.h"
#include "heuristic/swd_rule_heuristic.h"
#include "swd_actions.h"
#include "swd_rules.h"
#include "swd_state.h"
#include "swd_v2_belief.h"
#include "swd_v2_encoder.h"

namespace {

using board_ai::ActionId;
using board_ai::AnyMap;
using board_ai::IGameState;
using namespace board_ai::sevenwondersduel;

bool is_identity_visible(const SevenWondersDuelState& st,
                         const core::MaterialPlacement& pl,
                         core::MaterialIndex m) {
  if (pl.known_to == core::kKnownToBoth) return true;
  if (!st.masked_) return true;
  const int v = st.masked_perspective_;
  if (v < 0 || v >= kPlayers) return false;
  if ((pl.known_to & core::KnownToPlayer(v)) == 0) return false;
  const std::int32_t packed = st.private_mat[static_cast<std::size_t>(v)][m];
  return packed != kNoPrivateSlot && packed != kHiddenPrivateSlot;
}

int pyramid_slot_index(int age, int pos, bool has_agora) {
  static const std::array<std::vector<int>, 3> kAgoraAgePos = {{
      {1105, 1107, 1109, 1204, 1206, 1208, 1210, 1303, 1305, 1307, 1309, 1311,
       1402, 1404, 1406, 1408, 1410, 1412, 1501, 1503, 1505, 1507, 1509, 1511, 1513},
      {2101, 2103, 2105, 2107, 2109, 2111, 2113, 2202, 2204, 2206, 2208, 2210, 2212,
       2303, 2305, 2307, 2309, 2311, 2404, 2406, 2408, 2410, 2505, 2507, 2509},
      {3106, 3108, 3205, 3207, 3209, 3304, 3306, 3308, 3310, 3403, 3405, 3407, 3409, 3411,
       3504, 3506, 3508, 3510, 3605, 3607, 3609, 3706, 3708},
  }};
  static const std::array<std::vector<int>, 3> kBaseAgePos = {{
      {1105, 1107, 1204, 1206, 1208, 1303, 1305, 1307, 1309, 1402,
       1404, 1406, 1408, 1410, 1501, 1503, 1505, 1507, 1509, 1511},
      {2101, 2103, 2105, 2107, 2109, 2111, 2202, 2204, 2206, 2208,
       2210, 2303, 2305, 2307, 2309, 2404, 2406, 2408, 2505, 2507},
      {3105, 3107, 3204, 3206, 3208, 3303, 3305, 3307, 3309, 3404,
       3408, 3503, 3505, 3507, 3509, 3604, 3606, 3608, 3705, 3707},
  }};
  if (age < 1 || age > 3) return -1;
  const auto& table = has_agora ? kAgoraAgePos : kBaseAgePos;
  const auto& vec = table[static_cast<std::size_t>(age - 1)];
  for (std::size_t i = 0; i < vec.size(); ++i) {
    if (vec[i] == pos) return static_cast<int>(i);
  }
  return -1;
}

std::vector<int> live_score_categories(const core::DuelStateData& d, int player) {
  using namespace core;
  using namespace core::generated;
  std::vector<int> sc(10, 0);
  auto is_built = [&](MaterialKind kind, std::int16_t id, int p) -> bool {
    const auto idx = ToMaterialIndex({kind, id});
    if (!idx) return false;
    const auto& pl = d.materials[*idx];
    return pl.zone == Zone::kPlayerArea && pl.owner == p &&
           (pl.flags & static_cast<MaterialFlags>(MaterialFlag::kConstructed)) != 0;
  };
  auto is_owned = [&](MaterialKind kind, std::int16_t id, int p) -> bool {
    const auto idx = ToMaterialIndex({kind, id});
    if (!idx) return false;
    const auto& pl = d.materials[*idx];
    return pl.zone == Zone::kPlayerArea && pl.owner == p;
  };

  constexpr std::size_t kBtCount = static_cast<std::size_t>(BuildingType::kSenator) + 1;
  std::array<int, 2> wonder_counts{};
  std::array<std::array<int, kBtCount>, 2> bld_counts{};
  int grand_temples = 0;

  for (std::int16_t id = 1; id <= static_cast<std::int16_t>(kWonders.size()); ++id) {
    for (int p = 0; p < kPlayers; ++p) {
      if (is_built(MaterialKind::kWonder, id, p)) {
        ++wonder_counts[static_cast<std::size_t>(p)];
        if (p == player) sc[5] += kWonders[static_cast<std::size_t>(id - 1)].item.victory_points;
      }
    }
  }
  for (std::int16_t id = 1; id <= static_cast<std::int16_t>(kBuildings.size()); ++id) {
    const auto& bd = kBuildings[static_cast<std::size_t>(id - 1)];
    for (int p = 0; p < kPlayers; ++p) {
      if (is_built(MaterialKind::kBuilding, id, p)) {
        ++bld_counts[static_cast<std::size_t>(p)][static_cast<std::size_t>(bd.type)];
        if (p == player) {
          if (bd.age == 6) ++grand_temples;
          switch (bd.type) {
            case BuildingType::kBlue: sc[0] += bd.item.victory_points; break;
            case BuildingType::kGreen: sc[1] += bd.item.victory_points; break;
            case BuildingType::kYellow: sc[2] += bd.item.victory_points; break;
            case BuildingType::kPurple: sc[3] += bd.item.victory_points; break;
            default: break;
          }
        }
      }
    }
  }
  if (!d.has_pantheon()) {
    for (std::int16_t id = 1; id <= static_cast<std::int16_t>(kBuildings.size()); ++id) {
      if (!is_built(MaterialKind::kBuilding, id, player)) continue;
      const auto& bd = kBuildings[static_cast<std::size_t>(id - 1)];
      if (bd.guild_reward_wonders) {
        sc[3] += 2 * std::max(wonder_counts[0], wonder_counts[1]);
      }
      if (bd.guild_reward_coin_triplets) {
        sc[3] += std::max(d.players[0].coins / 3, d.players[1].coins / 3);
      }
      if (bd.guild_reward_building_types_mask != 0) {
        int c0 = 0, c1 = 0;
        for (std::size_t t = 0; t < kBtCount; ++t) {
          if ((bd.guild_reward_building_types_mask & (1U << t)) != 0) {
            c0 += bld_counts[0][t];
            c1 += bld_counts[1][t];
          }
        }
        sc[3] += std::max(c0, c1);
      }
    }
  } else {
    sc[3] += grand_temples >= 3 ? 21 : grand_temples == 2 ? 12 : grand_temples == 1 ? 5 : 0;
    for (std::int16_t id = 1; id <= static_cast<std::int16_t>(kDivinities.size()); ++id) {
      if (is_owned(MaterialKind::kDivinity, id, player)) {
        sc[4] += kDivinities[static_cast<std::size_t>(id - 1)].item.victory_points;
      }
    }
    sc[4] += d.players[static_cast<std::size_t>(player)].astarte_coins;
  }

  int prog_cnt = 0;
  for (std::int16_t id = 1; id <= static_cast<std::int16_t>(kProgressTokens.size()); ++id) {
    if (is_owned(MaterialKind::kProgress, id, player)) {
      ++prog_cnt;
      sc[6] += kProgressTokens[static_cast<std::size_t>(id - 1)].victory_points;
    }
  }
  if (is_owned(MaterialKind::kProgress, 6, player)) sc[6] += 3 * prog_cnt;
  if (d.has_pantheon() && is_owned(MaterialKind::kProgress, 13, player)) {
    int tok_cnt = 0;
    for (std::int16_t id = 1; id <= static_cast<std::int16_t>(kMythologyTokens.size()); ++id) {
      if (is_owned(MaterialKind::kMythology, id, player)) ++tok_cnt;
    }
    for (std::int16_t id = 1; id <= static_cast<std::int16_t>(kOfferingTokens.size()); ++id) {
      if (is_owned(MaterialKind::kOffering, id, player)) ++tok_cnt;
    }
    sc[6] += 2 * tok_cnt;
  }

  sc[7] = d.players[static_cast<std::size_t>(player)].coins / 3;
  const int conflict = d.tracks.conflict_position;
  if (conflict != 0) {
    const int ben = conflict > 0 ? d.tracks.game_start_player : 1 - d.tracks.game_start_player;
    if (player == ben) {
      const int dist = std::abs(conflict);
      sc[8] = dist >= 6 ? 10 : dist >= 3 ? 5 : 2;
    }
  }
  if (d.has_agora()) {
    static constexpr std::array<int, 6> kChPts{{1, 2, 3, 3, 2, 1}};
    for (std::size_t c = 0; c < 6; ++c) {
      if (d.senate_influence[static_cast<std::size_t>(player)][c] >
          d.senate_influence[static_cast<std::size_t>(1 - player)][c]) {
        sc[9] += kChPts[c];
      }
    }
  }
  return sc;
}

AnyMap serialize_swd(const IGameState& state) {
  using namespace core;
  using namespace core::generated;
  const auto& st = board_ai::checked_cast<SevenWondersDuelState>(state);
  const auto& d = st.synced_core().Data();
  AnyMap m;
  m["current_player"] = std::any(state.current_player());
  m["is_terminal"] = std::any(state.is_terminal());
  m["winner"] = std::any(state.winner());
  m["num_players"] = std::any(kPlayers);
  m["expansion_mask"] = std::any(static_cast<int>(d.expansion_mask));
  m["has_pantheon"] = std::any(d.has_pantheon());
  m["has_agora"] = std::any(d.has_agora());
  m["age"] = std::any(static_cast<int>(d.tracks.age));
  m["conflict_position"] = std::any(static_cast<int>(d.tracks.conflict_position));
  m["game_start_player"] = std::any(static_cast<int>(d.tracks.game_start_player));
  m["age_start_player"] = std::any(static_cast<int>(d.tracks.age_start_player));
  m["minerva_position"] = std::any(
      d.tracks.minerva_position ? static_cast<int>(*d.tracks.minerva_position) : -99);
  std::vector<int> mil_toks(4, 0);
  for (int i = 0; i < 4; ++i) {
    mil_toks[static_cast<std::size_t>(i)] = static_cast<int>(d.tracks.military_tokens[static_cast<std::size_t>(i)]);
  }
  m["military_tokens"] = std::any(mil_toks);
  m["terminal_reason"] = std::any(state.is_terminal() ? static_cast<int>(d.terminal.reason) : -1);
  m["node_kind"] = std::any(static_cast<int>(d.current.kind));
  m["node_actor"] = std::any(static_cast<int>(d.current.actor));
  int pub_source = static_cast<int>(d.current.source);
  if (auto sm = DecodeMaterialNodeSource(d.current.source)) {
    if (!is_identity_visible(st, d.materials[*sm], *sm)) {
      pub_source = static_cast<int>(kNoNodeSource);
    }
  }
  m["node_source"] = std::any(pub_source);
  m["pending_count"] = std::any(static_cast<int>(d.pending.size()));
  m["pending_turn_extra"] = std::any(d.pending_turn.has_value() && d.pending_turn->extra_turn);
  m["may_trigger_prepared_conspiracy"] = std::any(d.may_trigger_prepared_conspiracy);
  m["pending_opponent_building_type"] = std::any(static_cast<int>(d.pending_opponent_building_type));
  m["built_wonder_count"] = std::any(rules::BuiltWonderCount(d));

  m["coins"] = std::any(std::vector<int>{
      static_cast<int>(d.players[0].coins), static_cast<int>(d.players[1].coins)});
  m["astarte_coins"] = std::any(std::vector<int>{
      static_cast<int>(d.players[0].astarte_coins), static_cast<int>(d.players[1].astarte_coins)});
  m["scores"] = std::any(std::vector<int>{
      rules::CivilianScore(d, 0), rules::CivilianScore(d, 1)});
  m["senate_influence_p0"] = std::any(std::vector<int>(
      d.senate_influence[0].begin(), d.senate_influence[0].end()));
  m["senate_influence_p1"] = std::any(std::vector<int>(
      d.senate_influence[1].begin(), d.senate_influence[1].end()));
  m["senate_reserve"] = std::any(std::vector<int>{
      static_cast<int>(d.senate_reserve[0]), static_cast<int>(d.senate_reserve[1])});

  std::string prefix_str;
  std::vector<int> prefix_atoms;
  prefix_atoms.reserve(st.prefix.size());
  for (ActionId a : st.prefix) {
    if (!prefix_str.empty()) prefix_str += " ";
    prefix_str += atom_name(a);
    prefix_atoms.push_back(static_cast<int>(a));
  }
  m["prefix"] = std::any(prefix_str);
  m["prefix_atoms"] = std::any(prefix_atoms);

  // Precompute exposed draft buildings & board tokens (mythology/offering)
  const int cur_age = static_cast<int>(d.tracks.age);
  std::array<bool, core::generated::kMaterialCount> is_exposed{};
  if (cur_age >= 1 && cur_age <= 3) {
    for (MaterialIndex em : rules::AvailableDraftBuildings(d, cur_age)) {
      is_exposed[em] = true;
    }
  }
  std::map<int, int> pos_myth_type;
  std::map<int, int> pos_offering_disc;
  std::map<int, bool> pos_has_offering;
  for (MaterialIndex mi = 0; mi < core::generated::kMaterialCount; ++mi) {
    const auto ref = ToMaterialRef(mi);
    if (!ref) continue;
    const auto& pl = d.materials[mi];
    if (pl.zone != Zone::kBoard) continue;
    if (ref->kind == MaterialKind::kMythology) {
      // Mythology type (1..5) is on the token back (public)
      pos_myth_type[pl.position] = kMythologyTokens[static_cast<std::size_t>(ref->id - 1)].type;
    } else if (ref->kind == MaterialKind::kOffering) {
      pos_has_offering[pl.position] = true;
      pos_offering_disc[pl.position] = is_identity_visible(st, pl, mi)
                                           ? kOfferingTokens[static_cast<std::size_t>(ref->id - 1)].discount
                                           : 0;
    }
  }

  // Wonder foundations map: wonder_id -> building back_age (public)
  std::map<int, int> wonder_foundation_age;
  for (MaterialIndex mi = 0; mi < core::generated::kMaterialCount; ++mi) {
    const auto ref = ToMaterialRef(mi);
    if (!ref || ref->kind != MaterialKind::kBuilding) continue;
    const auto& pl = d.materials[mi];
    if (pl.zone == Zone::kWonderFoundation && pl.position > 0) {
      wonder_foundation_age[pl.position] = kBuildings[static_cast<std::size_t>(ref->id - 1)].age;
    }
  }

  // Deck counts
  std::vector<int> div_decks(5, 0);
  int consp_deck = 0;
  int prog_box = 0;
  int discard_cnt = 0;
  int box_bld_cnt = 0;
  std::vector<int> discard_buildings;
  std::vector<int> box_known_buildings;
  std::vector<AnyMap> pyramid;
  std::vector<AnyMap> progress_board;
  std::vector<AnyMap> senate_decrees;
  std::vector<int> wonders_draft;

  struct SelSort {
    int vis;
    int kind;
    int subtype;
    int owner;
    int pos;
    int id;
    bool face_up;
  };
  std::vector<SelSort> sel_items;

  struct PyrSort {
    int pos;
    AnyMap card;
  };
  std::vector<PyrSort> pyr_items;

  struct ProgSort {
    int pos;
    int id;
    AnyMap tok;
  };
  std::vector<ProgSort> prog_items;

  struct DecSort {
    int pos;
    AnyMap dec;
  };
  std::vector<DecSort> dec_items;

  // Pantheon spaces 1..6
  std::array<AnyMap, 6> pantheon_slots;
  for (int s = 1; s <= 6; ++s) {
    AnyMap pm;
    pm["space"] = std::any(s);
    pm["present"] = std::any(false);
    pm["face_up"] = std::any(false);
    pm["id"] = std::any(0);
    pm["div_type"] = std::any(0);
    pm["cost_p0"] = std::any(s + 2);
    pm["cost_p1"] = std::any(9 - s);
    pantheon_slots[static_cast<std::size_t>(s - 1)] = std::move(pm);
  }

  // Per-player item buckets
  struct ConspSort {
    int vis;
    int triggered;
    int prepared;
    int pos;
    int id;
  };
  std::array<std::vector<AnyMap>, kPlayers> pl_wonders;
  std::array<std::vector<std::tuple<int, int, AnyMap>>, kPlayers> pl_buildings;
  std::array<std::vector<std::pair<int, AnyMap>>, kPlayers> pl_progress;
  std::array<std::vector<int>, kPlayers> pl_divinities;
  std::array<std::vector<std::pair<int, AnyMap>>, kPlayers> pl_mythology;
  std::array<std::vector<std::pair<int, AnyMap>>, kPlayers> pl_offerings;
  std::array<std::vector<ConspSort>, kPlayers> pl_conspiracies;

  for (MaterialIndex mi = 0; mi < core::generated::kMaterialCount; ++mi) {
    const auto ref = ToMaterialRef(mi);
    if (!ref) continue;
    const auto& pl = d.materials[mi];
    const bool vis = is_identity_visible(st, pl, mi);
    const bool face_up = (pl.flags & static_cast<MaterialFlags>(MaterialFlag::kFaceUp)) != 0;
    const bool constructed = (pl.flags & static_cast<MaterialFlags>(MaterialFlag::kConstructed)) != 0;
    const bool prepared = (pl.flags & static_cast<MaterialFlags>(MaterialFlag::kPrepared)) != 0;
    const bool triggered = (pl.flags & static_cast<MaterialFlags>(MaterialFlag::kTriggered)) != 0;
    const bool snake = (pl.flags & static_cast<MaterialFlags>(MaterialFlag::kSnakeMarked)) != 0;
    const bool locked = vis && ((pl.flags & static_cast<MaterialFlags>(MaterialFlag::kLocked)) != 0);

    // Excluded materials (disabled expansion)
    if (pl.zone == Zone::kExcluded) {
      continue;
    }

    // Count decks/boxes
    if (pl.zone == Zone::kDeck) {
      if (ref->kind == MaterialKind::kDivinity) {
        const int dt = kDivinities[static_cast<std::size_t>(ref->id - 1)].type;
        if (dt >= 1 && dt <= 5) ++div_decks[static_cast<std::size_t>(dt - 1)];
      } else if (ref->kind == MaterialKind::kConspiracy) {
        ++consp_deck;
      }
      continue;
    }
    if (pl.zone == Zone::kBox) {
      if (ref->kind == MaterialKind::kProgress) ++prog_box;
      else if (ref->kind == MaterialKind::kBuilding) {
        ++box_bld_cnt;
        if (vis) box_known_buildings.push_back(static_cast<int>(ref->id));
      }
      continue;
    }
    if (pl.zone == Zone::kDiscard) {
      if (ref->kind == MaterialKind::kBuilding) {
        ++discard_cnt;
        if (vis) discard_buildings.push_back(static_cast<int>(ref->id));
      }
      continue;
    }

    // Pyramid draft pool
    if (pl.zone == Zone::kDraftPool && ref->kind == MaterialKind::kBuilding) {
      const int display_age = (cur_age == 0) ? 1 : cur_age;
      if (auto dp = DecodeDraftPosition(pl.position, d.has_agora())) {
        if (dp->age == display_age) {
          AnyMap cm;
          cm["pos"] = std::any(static_cast<int>(pl.position));
          cm["row"] = std::any(static_cast<int>(dp->row));
          cm["col"] = std::any(static_cast<int>(dp->column));
          const int sidx = pyramid_slot_index(display_age, pl.position, d.has_agora());
          cm["slot_idx"] = std::any(sidx);
          cm["face_up"] = std::any(face_up);
          cm["exposed"] = std::any(is_exposed[mi]);
          cm["id"] = std::any(vis ? static_cast<int>(ref->id) : 0);
          cm["back_age"] = std::any(static_cast<int>(kBuildings[static_cast<std::size_t>(ref->id - 1)].age));
          cm["myth_type"] = std::any((display_age == 1 && pos_myth_type.count(sidx)) ? pos_myth_type[sidx] : 0);
          cm["has_offering"] = std::any((display_age == 2 && pos_has_offering.count(sidx)) ? pos_has_offering[sidx] : false);
          cm["offering_discount"] = std::any((display_age == 2 && pos_offering_disc.count(sidx)) ? pos_offering_disc[sidx] : 0);
          if (vis && face_up) {
            const auto p0 = rules::MinimumPayment(d, 0, mi);
            const auto p1 = rules::MinimumPayment(d, 1, mi);
            cm["cost_p0"] = std::any(p0.coin_cost);
            cm["cost_p1"] = std::any(p1.coin_cost);
            cm["chain_p0"] = std::any(p0.chain_free);
            cm["chain_p1"] = std::any(p1.chain_free);
          } else {
            cm["cost_p0"] = std::any(-1);
            cm["cost_p1"] = std::any(-1);
            cm["chain_p0"] = std::any(false);
            cm["chain_p1"] = std::any(false);
          }
          pyr_items.push_back({static_cast<int>(pl.position), std::move(cm)});
        }
      }
      continue;
    }

    // Pantheon
    if (pl.zone == Zone::kPantheon && ref->kind == MaterialKind::kDivinity) {
      const int sp = static_cast<int>(pl.position);
      if (sp >= 1 && sp <= 6) {
        AnyMap pm;
        pm["space"] = std::any(sp);
        pm["present"] = std::any(true);
        pm["face_up"] = std::any(face_up);
        pm["id"] = std::any(vis ? static_cast<int>(ref->id) : 0);
        pm["div_type"] = std::any(static_cast<int>(kDivinities[static_cast<std::size_t>(ref->id - 1)].type));
        if (vis && face_up) {
          pm["cost_p0"] = std::any(rules::PantheonActivationCost(d, 0, mi, {}));
          pm["cost_p1"] = std::any(rules::PantheonActivationCost(d, 1, mi, {}));
        } else {
          pm["cost_p0"] = std::any(sp + 2);
          pm["cost_p1"] = std::any(9 - sp);
        }
        pantheon_slots[static_cast<std::size_t>(sp - 1)] = std::move(pm);
      }
      continue;
    }

    // Board progress tokens & Senate decrees
    if (pl.zone == Zone::kBoard) {
      if (ref->kind == MaterialKind::kProgress) {
        AnyMap tm;
        tm["id"] = std::any(vis ? static_cast<int>(ref->id) : 0);
        tm["pos"] = std::any(static_cast<int>(pl.position));
        tm["locked"] = std::any(locked);
        prog_items.push_back({static_cast<int>(pl.position), vis ? static_cast<int>(ref->id) : 0, std::move(tm)});
      } else if (ref->kind == MaterialKind::kDecree) {
        const int ch = static_cast<int>(pl.position) / 10;
        const int sl = static_cast<int>(pl.position) % 10;
        AnyMap dm;
        dm["chamber"] = std::any(ch);
        dm["slot"] = std::any(sl);
        dm["pos"] = std::any(static_cast<int>(pl.position));
        dm["face_up"] = std::any(face_up);
        dm["id"] = std::any(vis ? static_cast<int>(ref->id) : 0);
        int ctrl = -1;
        if (face_up && vis) {
          if (auto c = rules::DecreeController(d, ref->id)) ctrl = *c;
        }
        dm["controller"] = std::any(ctrl);
        dec_items.push_back({static_cast<int>(pl.position), std::move(dm)});
      }
      continue;
    }

    // Selection zone (Wonder draft, Great Library, Enki, Mythology divinity choice, Conspire 2-pick, etc.)
    if (pl.zone == Zone::kSelection) {
      if (ref->kind == MaterialKind::kWonder && vis) {
        wonders_draft.push_back(static_cast<int>(ref->id));
      } else {
        const auto gk = material_group_key(mi);
        sel_items.push_back({
            vis ? 1 : 0,
            static_cast<int>(ref->kind),
            gk.subtype,
            static_cast<int>(pl.owner),
            static_cast<int>(pl.position),
            vis ? static_cast<int>(ref->id) : 0,
            face_up,
        });
      }
      continue;
    }

    // Player area
    if (pl.zone == Zone::kPlayerArea && (pl.owner == 0 || pl.owner == 1)) {
      const std::size_t p = static_cast<std::size_t>(pl.owner);
      if (ref->kind == MaterialKind::kWonder) {
        AnyMap wm;
        wm["id"] = std::any(static_cast<int>(ref->id));
        wm["constructed"] = std::any(constructed);
        const auto plan = rules::MinimumPayment(d, pl.owner, mi);
        wm["cost"] = std::any(plan.coin_cost);
        wm["foundation_age"] = std::any(
            wonder_foundation_age.count(ref->id) ? wonder_foundation_age[ref->id] : 0);
        pl_wonders[p].push_back(std::move(wm));
      } else if (ref->kind == MaterialKind::kBuilding && constructed) {
        const auto& bd = kBuildings[static_cast<std::size_t>(ref->id - 1)];
        AnyMap bm;
        bm["id"] = std::any(static_cast<int>(ref->id));
        bm["type"] = std::any(static_cast<int>(bd.type));
        bm["subtype"] = std::any(static_cast<int>(bd.subtype));
        bm["snake_marked"] = std::any(snake);
        pl_buildings[p].push_back({static_cast<int>(bd.type), static_cast<int>(ref->id), std::move(bm)});
      } else if (ref->kind == MaterialKind::kProgress) {
        AnyMap pm;
        pm["id"] = std::any(static_cast<int>(ref->id));
        pm["locked"] = std::any(locked);
        pl_progress[p].push_back({static_cast<int>(ref->id), std::move(pm)});
      } else if (ref->kind == MaterialKind::kDivinity) {
        pl_divinities[p].push_back(static_cast<int>(ref->id));
      } else if (ref->kind == MaterialKind::kMythology) {
        AnyMap mm;
        mm["id"] = std::any(static_cast<int>(ref->id));
        mm["type"] = std::any(static_cast<int>(kMythologyTokens[static_cast<std::size_t>(ref->id - 1)].type));
        pl_mythology[p].push_back({static_cast<int>(ref->id), std::move(mm)});
      } else if (ref->kind == MaterialKind::kOffering) {
        AnyMap om;
        om["id"] = std::any(vis ? static_cast<int>(ref->id) : 0);
        om["discount"] = std::any(vis ? static_cast<int>(kOfferingTokens[static_cast<std::size_t>(ref->id - 1)].discount) : 0);
        pl_offerings[p].push_back({vis ? static_cast<int>(ref->id) : 0, std::move(om)});
      } else if (ref->kind == MaterialKind::kConspiracy) {
        pl_conspiracies[p].push_back({
            vis ? 1 : 0,
            triggered ? 1 : 0,
            prepared ? 1 : 0,
            static_cast<int>(pl.position),
            vis ? static_cast<int>(ref->id) : 0,
        });
      }
    }
  }

  std::sort(pyr_items.begin(), pyr_items.end(),
            [](const PyrSort& a, const PyrSort& b) { return a.pos < b.pos; });
  for (auto& it : pyr_items) pyramid.push_back(std::move(it.card));

  std::sort(prog_items.begin(), prog_items.end(),
            [](const ProgSort& a, const ProgSort& b) {
              return std::tie(a.pos, a.id) < std::tie(b.pos, b.id);
            });
  for (auto& it : prog_items) progress_board.push_back(std::move(it.tok));

  std::sort(dec_items.begin(), dec_items.end(),
            [](const DecSort& a, const DecSort& b) { return a.pos < b.pos; });
  for (auto& it : dec_items) senate_decrees.push_back(std::move(it.dec));

  std::sort(wonders_draft.begin(), wonders_draft.end());
  std::sort(discard_buildings.begin(), discard_buildings.end());
  std::sort(box_known_buildings.begin(), box_known_buildings.end());

  std::sort(sel_items.begin(), sel_items.end(), [](const SelSort& a, const SelSort& b) {
    return std::tie(a.kind, a.subtype, a.owner, a.pos, a.vis, a.id) <
           std::tie(b.kind, b.subtype, b.owner, b.pos, b.vis, b.id);
  });
  std::vector<AnyMap> selection;
  for (const auto& s : sel_items) {
    AnyMap sm;
    sm["kind"] = std::any(s.kind);
    sm["subtype"] = std::any(s.subtype);
    sm["owner"] = std::any(s.owner);
    sm["pos"] = std::any(s.pos);
    sm["id"] = std::any(s.id);
    sm["face_up"] = std::any(s.face_up);
    sm["visible"] = std::any(s.vis != 0);
    selection.push_back(std::move(sm));
  }

  std::vector<AnyMap> pantheon(pantheon_slots.begin(), pantheon_slots.end());

  AnyMap deck_counts;
  deck_counts["divinity_decks"] = std::any(div_decks);
  deck_counts["conspiracy_deck"] = std::any(consp_deck);
  deck_counts["progress_box"] = std::any(prog_box);
  deck_counts["discard_count"] = std::any(discard_cnt);
  deck_counts["box_buildings_count"] = std::any(box_bld_cnt);

  std::vector<AnyMap> players_out;
  for (int p = 0; p < kPlayers; ++p) {
    const std::size_t pu = static_cast<std::size_t>(p);
    AnyMap pm;
    pm["coins"] = std::any(static_cast<int>(d.players[pu].coins));
    pm["astarte_coins"] = std::any(static_cast<int>(d.players[pu].astarte_coins));
    pm["score"] = std::any(rules::CivilianScore(d, p));
    pm["score_cats"] = std::any(live_score_categories(d, p));
    pm["senate_reserve"] = std::any(static_cast<int>(d.senate_reserve[pu]));
    pm["senate_influence"] = std::any(std::vector<int>(
        d.senate_influence[pu].begin(), d.senate_influence[pu].end()));
    const auto prod = rules::ProducedResources(d, p);
    pm["produced"] = std::any(std::vector<int>(prod.begin(), prod.end()));
    pm["distinct_science"] = std::any(rules::DistinctScientificSymbols(d, p));

    std::sort(pl_wonders[pu].begin(), pl_wonders[pu].end(),
              [](const AnyMap& a, const AnyMap& b) {
                return std::any_cast<int>(a.at("id")) < std::any_cast<int>(b.at("id"));
              });
    pm["wonders"] = std::any(std::move(pl_wonders[pu]));

    std::sort(pl_buildings[pu].begin(), pl_buildings[pu].end(),
              [](const auto& a, const auto& b) {
                return std::tie(std::get<0>(a), std::get<1>(a)) <
                       std::tie(std::get<0>(b), std::get<1>(b));
              });
    std::vector<AnyMap> blds;
    for (auto& tup : pl_buildings[pu]) blds.push_back(std::move(std::get<2>(tup)));
    pm["buildings"] = std::any(std::move(blds));

    std::sort(pl_progress[pu].begin(), pl_progress[pu].end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    std::vector<AnyMap> progs;
    for (auto& kv : pl_progress[pu]) progs.push_back(std::move(kv.second));
    pm["progress"] = std::any(std::move(progs));

    std::sort(pl_divinities[pu].begin(), pl_divinities[pu].end());
    pm["divinities"] = std::any(std::move(pl_divinities[pu]));

    std::sort(pl_mythology[pu].begin(), pl_mythology[pu].end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    std::vector<AnyMap> myths;
    for (auto& kv : pl_mythology[pu]) myths.push_back(std::move(kv.second));
    pm["mythology"] = std::any(std::move(myths));

    std::sort(pl_offerings[pu].begin(), pl_offerings[pu].end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    std::vector<AnyMap> offs;
    for (auto& kv : pl_offerings[pu]) offs.push_back(std::move(kv.second));
    pm["offerings"] = std::any(std::move(offs));

    std::sort(pl_conspiracies[pu].begin(), pl_conspiracies[pu].end(),
              [](const ConspSort& a, const ConspSort& b) {
                return std::tie(a.triggered, a.prepared, a.pos, a.vis, a.id) <
                       std::tie(b.triggered, b.prepared, b.pos, b.vis, b.id);
              });
    std::vector<AnyMap> consps;
    for (const auto& c : pl_conspiracies[pu]) {
      AnyMap cm;
      cm["id"] = std::any(c.id);
      cm["prepared"] = std::any(c.prepared != 0);
      cm["triggered"] = std::any(c.triggered != 0);
      cm["slot_pos"] = std::any(c.pos);
      cm["visible"] = std::any(c.vis != 0);
      consps.push_back(std::move(cm));
    }
    pm["conspiracies"] = std::any(std::move(consps));
    players_out.push_back(std::move(pm));
  }

  m["pyramid"] = std::any(std::move(pyramid));
  m["pantheon"] = std::any(std::move(pantheon));
  m["progress_board"] = std::any(std::move(progress_board));
  m["senate_decrees"] = std::any(std::move(senate_decrees));
  m["wonders_draft"] = std::any(std::move(wonders_draft));
  m["discard_buildings"] = std::any(std::move(discard_buildings));
  m["box_known_buildings"] = std::any(std::move(box_known_buildings));
  m["selection"] = std::any(std::move(selection));
  m["deck_counts"] = std::any(std::move(deck_counts));
  m["players"] = std::any(std::move(players_out));
  return m;
}

AnyMap describe_swd(ActionId action) {
  AnyMap m;
  m["action_id"] = std::any(static_cast<int>(action));
  m["name"] = std::any(atom_name(action));
  return m;
}

std::vector<float> extract_final_scores(const IGameState& state) {
  const auto& d = board_ai::checked_cast<SevenWondersDuelState>(state).synced_core().Data();
  float s0 = static_cast<float>(core::rules::CivilianScore(d, 0));
  float s1 = static_cast<float>(core::rules::CivilianScore(d, 1));
  // If ended by immediate supremacy (Military/Scientific/Political), ensure winner reflects supremacy bonus
  if (state.is_terminal() &&
      d.terminal.reason != core::TerminalReason::kCivilian &&
      d.terminal.reason != core::TerminalReason::kDraw &&
      d.terminal.winner >= 0 && d.terminal.winner < kPlayers) {
    if (d.terminal.winner == 0 && s0 <= s1) s0 = s1 + 10.0f;
    if (d.terminal.winner == 1 && s1 <= s0) s1 = s0 + 10.0f;
  }
  return {s0, s1};
}

// 10-category score breakdown per seat (aligned with kTokPlayer live_cats and CivilianScore):
// [Blue, Green, Yellow, Purple+GrandTemple, Divinity+Astarte, Wonder, Progress, Coins, Military, Senate].
// Uses live_score_categories so immediate supremacy wins (Military/Scientific/Political) still report
// current board category scores for smooth auxiliary head supervision.
std::vector<float> extract_score_breakdown(const IGameState& state) {
  const auto& d = board_ai::checked_cast<SevenWondersDuelState>(state).synced_core().Data();
  std::vector<float> out;
  out.reserve(20);
  for (int p = 0; p < kPlayers; ++p) {
    const auto sc = live_score_categories(d, p);
    for (int v : sc) out.push_back(static_cast<float>(v));
  }
  return out;
}

std::map<std::string, double> extract_episode_stats(
    const IGameState& final_state,
    const IGameState& /*initial_state*/,
    const std::vector<board_ai::SelfplaySampleView>& /*samples*/) {
  const auto& d = board_ai::checked_cast<SevenWondersDuelState>(final_state).synced_core().Data();
  std::map<std::string, double> stats;
  const int s0 = core::rules::CivilianScore(d, 0);
  const int s1 = core::rules::CivilianScore(d, 1);
  stats["score_p0"] = static_cast<double>(s0);
  stats["score_p1"] = static_cast<double>(s1);
  stats["score_margin_abs"] = static_cast<double>(s0 >= s1 ? s0 - s1 : s1 - s0);
  stats["final_age"] = static_cast<double>(d.tracks.age);
  const bool has_t = final_state.is_terminal();
  stats["win_military"] = (has_t && d.terminal.reason == core::TerminalReason::kMilitary) ? 1.0 : 0.0;
  stats["win_scientific"] = (has_t && d.terminal.reason == core::TerminalReason::kScientific) ? 1.0 : 0.0;
  stats["win_political"] = (has_t && d.terminal.reason == core::TerminalReason::kPolitical) ? 1.0 : 0.0;
  stats["win_civilian"] = (has_t && d.terminal.reason == core::TerminalReason::kCivilian) ? 1.0 : 0.0;
  stats["wonders_built"] = static_cast<double>(core::rules::BuiltWonderCount(d));
  stats["expansion_mask"] = static_cast<double>(d.expansion_mask);
  stats["has_pantheon"] = d.has_pantheon() ? 1.0 : 0.0;
  stats["has_agora"] = d.has_agora() ? 1.0 : 0.0;
  return stats;
}

board_ai::GameBundle make_swd_bundle(const std::string& game_id, SwdMixMode mode,
                                     std::uint64_t seed) {
  board_ai::GameBundle b;
  b.game_id = game_id;
  auto s = std::make_unique<SevenWondersDuelState>(mode);
  s->reset_with_seed(seed);
  b.state = std::move(s);
  b.rules = std::make_unique<SevenWondersDuelRules>();
  b.value_model = std::make_unique<board_ai::DefaultStateValueModel>();
  b.encoder = std::make_unique<SevenWondersDuelV2TokenEncoder>();
  b.belief_tracker = std::make_unique<SevenWondersDuelV2BeliefTracker>();
  if (mode != SwdMixMode::kFixedBase) {
    b.belief_feature_extractor = std::make_unique<SevenWondersDuelV2BeliefFeatureExtractor>();
    b.belief_label_extractor = std::make_unique<SevenWondersDuelV2BeliefLabelExtractor>();
  }
  b.state_serializer = serialize_swd;
  b.action_descriptor = describe_swd;
  b.heuristics.register_named("rule_v1", std::make_unique<SevenWondersDuelRuleHeuristic>("rule_v1"));
  b.heuristics.register_named("random", std::make_unique<board_ai::heuristic::RandomHeuristic>("random"));
  b.final_score_extractor = extract_final_scores;
  b.score_breakdown_categories = 10;
  b.final_score_breakdown_extractor = extract_score_breakdown;
  b.episode_stats_extractor = extract_episode_stats;
  b.install_event_protocol(board_ai::viz::no_events_extractor,
                           []() -> const board_ai::viz::VisibilitySchema& {
                             return SevenWondersDuelState::schema();
                           });
  return b;
}

board_ai::GameRegistrar reg_swd("sevenwondersduel", [](std::uint64_t seed) {
  return make_swd_bundle("sevenwondersduel", SwdMixMode::kFixedPA, seed);
});
board_ai::GameRegistrar reg_swd_mix("sevenwondersduel_mix", [](std::uint64_t seed) {
  return make_swd_bundle("sevenwondersduel_mix", SwdMixMode::kMixAll, seed);
});
board_ai::GameRegistrar reg_swd_base("sevenwondersduel_base", [](std::uint64_t seed) {
  return make_swd_bundle("sevenwondersduel_base", SwdMixMode::kFixedBase, seed);
});
board_ai::GameRegistrar reg_swd_pantheon("sevenwondersduel_pantheon", [](std::uint64_t seed) {
  return make_swd_bundle("sevenwondersduel_pantheon", SwdMixMode::kFixedPantheon, seed);
});
board_ai::GameRegistrar reg_swd_agora("sevenwondersduel_agora", [](std::uint64_t seed) {
  return make_swd_bundle("sevenwondersduel_agora", SwdMixMode::kFixedAgora, seed);
});
board_ai::GameRegistrar reg_swd_pa("sevenwondersduel_pa", [](std::uint64_t seed) {
  return make_swd_bundle("sevenwondersduel_pa", SwdMixMode::kFixedPA, seed);
});

}  // namespace
