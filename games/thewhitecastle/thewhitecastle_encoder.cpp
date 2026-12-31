#include "thewhitecastle_encoder.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>

#include "thewhitecastle_rules.h"
#include "thewhitecastle_state.h"

namespace board_ai::thewhitecastle {

namespace {

inline std::size_t at(int i) noexcept { return static_cast<std::size_t>(i); }

constexpr int kRelDieColorBase = 1;    // 1..3  (Red, Black, White)
constexpr int kRelBridgeBase = 4;      // 4..6  (Red, Black, White bridge)
constexpr int kRelCastleRoomBase = 7;  // 7=Gate, 8..10=S0..S2, 11..12=D0..D1
constexpr int kRelDaimyoRoom = 13;     // 13=3F Daimyo
constexpr int kRelClanBase = 14;       // 14=Courtier, 15=Gardener, 16=Warrior
constexpr int kRelPlayerBase = 17;     // 17=Self, 18..20=Opps

constexpr int kEffectVecDim = 19;
constexpr int kBlockVecDim = 21;  // is_dark(1) + seal_cost(1) + EffectVec(19)

constexpr int kCourtierFlagAudienceDone = 1;
constexpr int kCourtierFlagClimbDone = 2;

void bind_thewhitecastle_anchors(TokenLayout& layout) {
  auto bind = [&](int anchor_1based, int head, int action) {
    layout.anchor_action[at((anchor_1based - 1) * TheWhiteCastleEncoder::kNumPointerHeads + head)] =
        action;
  };

  for (int k = 0; k < kActDraftPickCount; ++k) {
    bind(TheWhiteCastleEncoder::kAnchorDraftPairBase + k, 0, kActDraftPickBase + k);
  }

  // Gate (r=0)
  bind(TheWhiteCastleEncoder::kAnchorCastleRoomBase + kRoomGate, 0, kActCourtierEnterGate);

  // 1F Steward rooms (r=1..3 -> space 0..2)
  for (int s = 0; s < 3; ++s) {
    const int anchor = TheWhiteCastleEncoder::kAnchorCastleRoomBase + kRoomSteward0 + s;
    for (int b = 0; b < kNumBridges; ++b) {
      for (int er = 0; er < 2; ++er) {
        bind(anchor, b * 2 + er, encode_place_die_action(b, er, kSpaceSteward0 + s));
      }
    }
    bind(anchor, 6, 83 + s);  // Gate -> S_s
    bind(anchor, 7, kActChooseAnyLightBlockBase + 2 * s + 0);
    bind(anchor, 8, kActChooseAnyLightBlockBase + 2 * s + 1);
  }

  // 2F Diplomat rooms (r=4..5 -> space 3..4)
  for (int d = 0; d < 2; ++d) {
    const int anchor = TheWhiteCastleEncoder::kAnchorCastleRoomBase + kRoomDiplomat0 + d;
    for (int b = 0; b < kNumBridges; ++b) {
      for (int er = 0; er < 2; ++er) {
        bind(anchor, b * 2 + er, encode_place_die_action(b, er, kSpaceDiplomat0 + d));
      }
    }
    bind(anchor, 6, 86 + d);   // Gate -> D_d
    bind(anchor, 7, 88 + d);   // S0 -> D_d
    bind(anchor, 8, 91 + d);   // S1 -> D_d
    bind(anchor, 9, 94 + d);   // S2 -> D_d
    bind(anchor, 10, kActChooseAnyLightBlockBase + 6 + d);
  }

  // 3F Daimyo room (r=6)
  {
    const int anchor = TheWhiteCastleEncoder::kAnchorCastleRoomBase + kRoomDaimyo;
    for (int sl = 0; sl < 3; ++sl) {
      bind(anchor, sl, kActChooseDaimyoSlotBase + sl);
    }
    bind(anchor, 3, 90);  // S0 -> Daimyo
    bind(anchor, 4, 93);  // S1 -> Daimyo
    bind(anchor, 5, 96);  // S2 -> Daimyo
    bind(anchor, 6, 97);  // D0 -> Daimyo
    bind(anchor, 7, 98);  // D1 -> Daimyo
  }

  for (int s = 0; s < kNumCastleDieSlots; ++s) {
    bind(TheWhiteCastleEncoder::kAnchorCastleDieSlotBase + s, 0,
         kActChooseCastleDieTileBase + s);
  }
  for (int g = 0; g < kNumGardenSlots; ++g) {
    bind(TheWhiteCastleEncoder::kAnchorGardenBase + g, 0, kActAssignGardenerBase + g);
  }
  for (int y = 0; y < kNumTrainingYards; ++y) {
    bind(TheWhiteCastleEncoder::kAnchorYardBase + y, 0, kActAssignWarriorBase + y);
  }
  for (int o = 0; o < 2; ++o) {
    const int anchor = TheWhiteCastleEncoder::kAnchorOutsideBase + o;
    for (int b = 0; b < kNumBridges; ++b) {
      for (int er = 0; er < 2; ++er) {
        bind(anchor, b * 2 + er, encode_place_die_action(b, er, kSpaceOutside0 + o));
      }
    }
  }
  for (int b = 0; b < kNumBridges; ++b) {
    for (int er = 0; er < 2; ++er) {
      bind(TheWhiteCastleEncoder::kAnchorWell, b * 2 + er,
           encode_place_die_action(b, er, kSpaceWell));
    }
  }
  for (int row = 0; row < kNumColors; ++row) {
    const int anchor = TheWhiteCastleEncoder::kAnchorSelfDomainBase + row;
    bind(anchor, 0, encode_place_die_action(row, 0, kSpaceDomainRed + row));
    bind(anchor, 1, encode_place_die_action(row, 1, kSpaceDomainRed + row));
    bind(anchor, 2, kActBonusPersonalDomainBase + row);
  }
}

void add_effect_atom(float* dst, const EffectAtom& atom) noexcept {
  if (atom.kind == EffectKind::kNone || atom.amount <= 0) return;
  const float amt = static_cast<float>(atom.amount);
  const int idx = static_cast<int>(atom.kind) - 1;  // 0..18
  if (idx < 0 || idx >= kEffectVecDim) return;
  float scale = 1.0f;
  if (idx <= 2 || idx == 5 || idx == 6 || idx == 7) scale = 1.0f / 3.0f;
  else if (idx == 3) scale = 1.0f / 5.0f;
  else if (idx == 4) scale = 1.0f / 2.0f;
  dst[idx] += amt * scale;
}

void encode_action_block(float* dst, const CardActionBlock& blk) noexcept {
  dst[0] = blk.is_dark ? 1.0f : 0.0f;
  dst[1] = static_cast<float>(blk.seal_cost);
  add_effect_atom(dst + 2, blk.effects[0]);
  add_effect_atom(dst + 2, blk.effects[1]);
}

int player_turn_rank(const TheWhiteCastleState& st, int seat) noexcept {
  const int n = st.num_players();
  for (int i = 0; i < n; ++i) {
    if (st.turn_order[at(i)] == seat) return i;
  }
  return n - 1;
}

int rem_round_dice_for(const TheWhiteCastleState& st, int seat) noexcept {
  if (st.terminal_ || st.phase == Phase::kPhaseGameOver ||
      st.phase == Phase::kPhaseEndOfRound) {
    return 0;
  }
  if (st.phase == Phase::kPhaseDraft) return kTurnsPerRound;
  const int n = st.num_players();
  const int rank = player_turn_rank(st, seat);
  int placed = 0;
  for (int t = 0; t < kTurnsPerRound; ++t) {
    if (t * n + rank < st.turns_taken_in_round) ++placed;
  }
  const int turn_owner = st.turn_order[at(st.turns_taken_in_round % n)];
  if (seat == turn_owner &&
      (st.players[at(seat)].seal_exchange_flags & kSealFlagPlacedDie) != 0) {
    ++placed;
  }
  return std::max(0, kTurnsPerRound - placed);
}

int remaining_main_turns_for(const TheWhiteCastleState& st, int seat) noexcept {
  if (st.terminal_ || st.phase == Phase::kPhaseGameOver) return 0;
  if (st.phase == Phase::kPhaseDraft) return kTotalPlayerTurns;
  const int rem_this = rem_round_dice_for(st, seat);
  const int future_rounds = std::max(0, kNumRounds - static_cast<int>(st.round));
  return rem_this + future_rounds * kTurnsPerRound;
}

float lantern_single_equiv(const PlayerState& ps) noexcept {
  return 0.45f * static_cast<float>(ps.lantern_counts[kLanternFood] +
                                    ps.lantern_counts[kLanternIron] +
                                    ps.lantern_counts[kLanternPearl]) +
         0.25f * static_cast<float>(ps.lantern_counts[kLanternCoin]) +
         0.60f * static_cast<float>(ps.lantern_counts[kLanternSeal]) +
         1.00f * static_cast<float>(ps.lantern_counts[kLanternVp]) +
         0.55f * static_cast<float>(ps.lantern_counts[kLanternTime]);
}

struct GreedyRealizablePlan {
  int rem_round_dice = 0;
  int t_rem = 0;
  int pending_quota = 0;
  int actions_allocated = 0;

  // Player-level deduped realizable net VP & flags
  float realizable_warrior_net_vp = 0.0f;
  float realizable_courtier_net_vp = 0.0f;
  float realizable_gardener_net_vp = 0.0f;
  float realizable_passage_net_vp = 0.0f;
  float total_realizable_net_vp = 0.0f;
  float garden_eor_potential = 0.0f;
  float future_lantern_vp = 0.0f;
  bool passage_cross_flag = false;

  // Remaining shared virtual coins & seals after clan/passage plan
  int rem_coins = 0;
  int rem_seals = 0;

  // Per-entity realizable selections (deduped)
  std::array<bool, kNumCastleRooms> room_selected{};
  std::array<float, kNumCastleRooms> room_realizable_net_vp{};
  std::array<bool, kNumGardenSlots> garden_selected{};
  std::array<float, kNumGardenSlots> garden_realizable_net_vp{};
  std::array<bool, kNumGardenSlots> garden_plant_affordable{};
  std::array<bool, kNumTrainingYards> yard_selected{};
  std::array<float, kNumTrainingYards> yard_realizable_net_vp{};

  // BridgeDie & Die-placement space caps (rem_round_dice + shared coins/seals)
  std::array<std::array<bool, kMaxDicePerBridge>, kNumBridges> bridge_die_selected{};
  std::array<bool, kNumActionSpaces> space_selected{};
  std::array<bool, kNumCastleDieSlots> castle_die_slot_left{};
  std::array<bool, kNumCastleDieSlots> castle_die_slot_right{};
};

int room_card_id_for(const TheWhiteCastleState& st, int room) noexcept {
  if (room >= kRoomSteward0 && room <= kRoomSteward2) {
    return static_cast<int>(st.steward_slots[at(room - kRoomSteward0)]);
  }
  if (room == kRoomDiplomat0 || room == kRoomDiplomat1) {
    return static_cast<int>(st.diplomat_slots[at(room - kRoomDiplomat0)]);
  }
  if (room == kRoomDaimyo) {
    return static_cast<int>(st.daimyo_card_id);
  }
  return 0;
}

bool has_free_daimyo_slot(const TheWhiteCastleState& st) noexcept {
  for (int sl = 0; sl < 3; ++sl) {
    if (st.daimyo_slot_owner[at(sl)] < 0) return true;
  }
  return false;
}

int leftover_vp_of(int food, int iron, int pearl, int coins, int seals) noexcept {
  return std::max(0, coins + seals) / 5 + resource_endgame_vp(food) +
         resource_endgame_vp(iron) + resource_endgame_vp(pearl);
}

struct VirtualBudget {
  int food = 0;
  int iron = 0;
  int pearl = 0;
  int coins = 0;
  int seals = 0;
};

bool try_compute_spend(const VirtualBudget& vb, int need_food, int need_iron,
                       int need_pearl, int need_coins, int need_seals,
                       VirtualBudget& out_next, int& out_lost_leftover_vp) noexcept {
  const int sf = std::max(0, need_food - vb.food);
  const int si = std::max(0, need_iron - vb.iron);
  const int sp = std::max(0, need_pearl - vb.pearl);
  const int sc = std::max(0, need_coins - vb.coins);
  const int seals_needed = need_seals + 2 * (sf + si + sp) + sc;
  if (seals_needed > vb.seals) return false;

  out_next.food = vb.food - (need_food - sf);
  out_next.iron = vb.iron - (need_iron - si);
  out_next.pearl = vb.pearl - (need_pearl - sp);
  out_next.coins = vb.coins - (need_coins - sc);
  out_next.seals = vb.seals - seals_needed;

  const int before_lvp = leftover_vp_of(vb.food, vb.iron, vb.pearl, vb.coins, vb.seals);
  const int after_lvp =
      leftover_vp_of(out_next.food, out_next.iron, out_next.pearl, out_next.coins, out_next.seals);
  out_lost_leftover_vp = before_lvp - after_lvp;
  return true;
}

GreedyRealizablePlan compute_greedy_realizable_plan(const TheWhiteCastleState& st,
                                                    int seat,
                                                    bool compute_board_dice_plan) noexcept {
  GreedyRealizablePlan plan;
  const int n = st.num_players();
  if (seat < 0 || seat >= n) return plan;
  const auto& ps = st.players[at(seat)];

  plan.rem_round_dice = rem_round_dice_for(st, seat);
  plan.t_rem = remaining_main_turns_for(st, seat);

  bool pend_audience = false;
  bool pend_climb = false;
  bool pend_gardener = false;
  bool pend_warrior = false;
  bool pend_passage = false;
  bool pend_generic = false;
  int opt_plant_slot = -1;

  for (int i = 0; i < st.pending_len; ++i) {
    const auto& pf = st.pending[at(i)];
    if (pf.player != seat) continue;
    const auto pk = static_cast<PendingKind>(pf.kind);
    switch (pk) {
      case PendingKind::kPendActCourtier:
        if ((pf.params[0] & kCourtierFlagAudienceDone) == 0) {
          pend_audience = true;
          ++plan.pending_quota;
        }
        if ((pf.params[0] & kCourtierFlagClimbDone) == 0) {
          pend_climb = true;
          ++plan.pending_quota;
        }
        break;
      case PendingKind::kPendActGardener:
        pend_gardener = true;
        ++plan.pending_quota;
        break;
      case PendingKind::kPendActWarrior:
        pend_warrior = true;
        ++plan.pending_quota;
        break;
      case PendingKind::kPendChooseClanAction:
        if ((pf.params[0] & 1) != 0) {
          pend_audience = true;
          pend_climb = true;
        }
        if ((pf.params[0] & 2) != 0) pend_gardener = true;
        if ((pf.params[0] & 4) != 0) pend_warrior = true;
        ++plan.pending_quota;
        break;
      case PendingKind::kPendPassageCheckpoint:
        pend_passage = true;
        ++plan.pending_quota;
        break;
      case PendingKind::kPendOptPlantGarden:
      case PendingKind::kPendEndRoundGarden:
        opt_plant_slot = pf.params[0];
        break;
      case PendingKind::kPendEorChooseGarden:
        ++plan.pending_quota;
        break;
      case PendingKind::kPendResolveCardBlock:
      case PendingKind::kPendChooseMatchingRow:
      case PendingKind::kPendChooseLightBlock:
      case PendingKind::kPendChooseAnyLightBlock:
      case PendingKind::kPendConfirmSealAction:
      case PendingKind::kPendChooseDaimyoSlot:
      case PendingKind::kPendChooseCastleDieTile:
      case PendingKind::kPendBonusPersonalDomain:
      case PendingKind::kPendResolveWellTile:
      case PendingKind::kPendResolveYardTile:
      case PendingKind::kPendChooseYardTileOrder:
        pend_generic = true;
        ++plan.pending_quota;
        break;
      default:
        break;
    }
  }

  VirtualBudget vb{ps.food, ps.iron, ps.pearl, ps.coins, ps.seals};
  const float l_val = lantern_single_equiv(ps);
  if (plan.t_rem > 0) {
    const float exp_left_takes = std::min(4.0f, 0.42f * static_cast<float>(plan.t_rem));
    plan.future_lantern_vp = l_val * exp_left_takes;
  } else {
    plan.future_lantern_vp = 0.0f;
  }

  const int max_actions = plan.pending_quota + plan.t_rem;
  if (max_actions > 0) {
    int v_c_sup = ps.courtiers_supply;
    int v_g_sup = ps.gardeners_supply;
    int v_w_sup = ps.warriors_supply;
    std::array<int, kNumCastleRooms> v_room_c{};
    for (int r = 0; r < kNumCastleRooms; ++r) {
      v_room_c[at(r)] = st.courtiers_in_room[at(r)][at(seat)];
    }
    int v_w_war = st.weighted_training_warriors(seat);
    int v_inner_c = st.inner_castle_courtiers(seat);
    std::uint8_t v_garden_occ = 0;
    const auto p_bit = static_cast<std::uint8_t>(1u << seat);
    for (int g = 0; g < kNumGardenSlots; ++g) {
      if ((st.garden_occupants[at(g)] & p_bit) != 0) {
        v_garden_occ = static_cast<std::uint8_t>(v_garden_occ | (1u << g));
      }
    }
    int v_passage_pos = ps.passage_pos;

    const auto& c_moves = courtier_moves();
    const auto& yards = training_yards();

    enum class CandKind : std::uint8_t {
      kNone = 0,
      kCourtierMove = 1,
      kGardener = 2,
      kWarrior = 3,
      kPassage = 4,
    };

    // Order-invariant canonical tie-break key (never depends on board slot indices
    // when card/entity content differs).
    struct CandTieKey {
      int kind_rank = 0;
      int key0 = 0;
      int key1 = 0;
      int key2 = 0;
      int key3 = 0;
    };
    auto tie_better = [](const CandTieKey& a, const CandTieKey& b) noexcept {
      if (a.kind_rank != b.kind_rank) return a.kind_rank > b.kind_rank;
      if (a.key0 != b.key0) return a.key0 > b.key0;
      if (a.key1 != b.key1) return a.key1 > b.key1;
      if (a.key2 != b.key2) return a.key2 > b.key2;
      return a.key3 > b.key3;
    };

    for (int step = 0; step < max_actions; ++step) {
      CandKind best_kind = CandKind::kNone;
      int best_idx = -1;
      float best_net = 0.0f;
      CandTieKey best_tie{};
      VirtualBudget best_vb{};
      auto is_better_cand = [&](float net_vp, const CandTieKey& tk) noexcept {
        if (net_vp > best_net + 1e-5f) return true;
        if (net_vp + 1e-5f < best_net) return false;
        if (best_kind == CandKind::kNone) return net_vp > 0.0f;
        return tie_better(tk, best_tie);
      };

      const bool any_turn_or_gen = (plan.t_rem > 0) || pend_generic;
      const bool allow_aud = any_turn_or_gen || pend_audience;
      const bool allow_clm = any_turn_or_gen || pend_climb;
      const bool allow_gar = any_turn_or_gen || pend_gardener;
      const bool allow_war = any_turn_or_gen || pend_warrior;
      const bool allow_pas = any_turn_or_gen || pend_passage;

      // 1. Courtier moves
      for (int m = 0; m < kNumCourtierMoves; ++m) {
        if (m == 0 && !allow_aud) continue;
        if (m >= 1 && !allow_clm) continue;
        const auto& mv = c_moves[at(m)];
        if (m == 0) {
          if (v_c_sup <= 0) continue;
        } else {
          const int fr = static_cast<int>(mv.from_room);
          if (fr < 0 || v_room_c[at(fr)] <= 0) continue;
        }
        VirtualBudget next_vb{};
        int lost_lvp = 0;
        if (!try_compute_spend(vb, 0, 0, mv.pearl_cost, mv.coin_cost, 0, next_vb, lost_lvp)) {
          continue;
        }
        float raw_vp = 0.0f;
        if (m == 0) {
          raw_vp = static_cast<float>(kCastleRoomEndgameVp[at(kRoomGate)]);
        } else {
          const int fr = static_cast<int>(mv.from_room);
          const int tr = static_cast<int>(mv.to_room);
          raw_vp = static_cast<float>(kCastleRoomEndgameVp[at(tr)] - kCastleRoomEndgameVp[at(fr)]);
          if (mv.from_room == kRoomGate) {
            raw_vp += static_cast<float>(v_w_war);
          }
        }
        const float net_vp = raw_vp - static_cast<float>(lost_lvp);
        const int fr = (m == 0) ? -1 : static_cast<int>(mv.from_room);
        const int tr = static_cast<int>(mv.to_room);
        const CandTieKey tk{
            4,
            static_cast<int>(kCastleRoomFloors[at(tr)]),
            room_card_id_for(st, tr),
            fr >= 0 ? static_cast<int>(kCastleRoomFloors[at(fr)]) : -1,
            fr >= 0 ? room_card_id_for(st, fr) : 0,
        };
        if (net_vp > 0.0f && is_better_cand(net_vp, tk)) {
          best_net = net_vp;
          best_kind = CandKind::kCourtierMove;
          best_idx = m;
          best_tie = tk;
          best_vb = next_vb;
        }
      }

      // 2. Gardener slots
      if (allow_gar && v_g_sup > 0) {
        for (int g = 0; g < kNumGardenSlots; ++g) {
          if ((v_garden_occ & (1u << g)) != 0) continue;
          const int cid = st.garden_card_ids[at(g)];
          if (cid < 1 || cid > kNumGardenCards) continue;
          const auto& gc = garden_card(cid);
          VirtualBudget next_vb{};
          int lost_lvp = 0;
          if (!try_compute_spend(vb, gc.food_cost, 0, 0, 0, 0, next_vb, lost_lvp)) {
            continue;
          }
          float raw_vp = static_cast<float>(gc.endgame_vp);
          if (gc.kind == GardenKind::kRock && gc.effect.kind == EffectKind::kVp) {
            raw_vp += static_cast<float>(gc.effect.amount);
          }
          const float net_vp = raw_vp - static_cast<float>(lost_lvp);
          const CandTieKey tk{3, cid, gc.endgame_vp, -gc.food_cost, 0};
          if (net_vp > 0.0f && is_better_cand(net_vp, tk)) {
            best_net = net_vp;
            best_kind = CandKind::kGardener;
            best_idx = g;
            best_tie = tk;
            best_vb = next_vb;
          }
        }
      }

      // 3. Warrior training yards
      if (allow_war && v_w_sup > 0) {
        for (int y = 0; y < kNumTrainingYards; ++y) {
          const auto& yd = yards[at(y)];
          VirtualBudget next_vb{};
          int lost_lvp = 0;
          if (!try_compute_spend(vb, 0, yd.iron_cost, 0, 0, 0, next_vb, lost_lvp)) {
            continue;
          }
          const float raw_vp = static_cast<float>(yd.warrior_weight * v_inner_c);
          const float net_vp = raw_vp - static_cast<float>(lost_lvp);
          const CandTieKey tk{2, yd.warrior_weight, -yd.iron_cost, yd.bga_id, 0};
          if (net_vp > 0.0f && is_better_cand(net_vp, tk)) {
            best_net = net_vp;
            best_kind = CandKind::kWarrior;
            best_idx = y;
            best_tie = tk;
            best_vb = next_vb;
          }
        }
      }

      // 4. Passage of Time season gate crossing
      if (allow_pas && v_passage_pos <= 14) {
        int next_gap = 0;
        int next_dvp = 0;
        int next_pos = v_passage_pos;
        if (v_passage_pos <= 5) {
          next_gap = 1;
          next_dvp = 3;
          next_pos = 6;
        } else if (v_passage_pos <= 10) {
          next_gap = 2;
          next_dvp = 3;
          next_pos = 11;
        } else {
          next_gap = 3;
          next_dvp = 4;
          next_pos = 15;
        }
        VirtualBudget next_vb{};
        int lost_lvp = 0;
        if (try_compute_spend(vb, 0, 0, 0, 0, next_gap, next_vb, lost_lvp)) {
          const float net_vp = static_cast<float>(next_dvp) - static_cast<float>(lost_lvp);
          const CandTieKey tk{1, next_pos, 0, 0, 0};
          if (net_vp > 0.0f && is_better_cand(net_vp, tk)) {
            best_net = net_vp;
            best_kind = CandKind::kPassage;
            best_idx = next_pos;
            best_tie = tk;
            best_vb = next_vb;
          }
        }
      }

      if (best_kind == CandKind::kNone || best_net <= 0.0f) break;

      vb = best_vb;
      ++plan.actions_allocated;
      plan.total_realizable_net_vp += best_net;

      if (best_kind == CandKind::kCourtierMove) {
        const auto& mv = c_moves[at(best_idx)];
        if (best_idx == 0) {
          --v_c_sup;
          ++v_room_c[at(kRoomGate)];
          if (plan.t_rem == 0 && !pend_generic) pend_audience = false;
        } else {
          const int fr = static_cast<int>(mv.from_room);
          const int tr = static_cast<int>(mv.to_room);
          --v_room_c[at(fr)];
          ++v_room_c[at(tr)];
          if (mv.from_room == kRoomGate) ++v_inner_c;
          if (plan.t_rem == 0 && !pend_generic) pend_climb = false;
        }
        const int tr = static_cast<int>(mv.to_room);
        plan.room_selected[at(tr)] = true;
        plan.room_realizable_net_vp[at(tr)] += best_net;
        plan.realizable_courtier_net_vp += best_net;
      } else if (best_kind == CandKind::kGardener) {
        --v_g_sup;
        v_garden_occ = static_cast<std::uint8_t>(v_garden_occ | (1u << best_idx));
        plan.garden_selected[at(best_idx)] = true;
        plan.garden_realizable_net_vp[at(best_idx)] += best_net;
        plan.realizable_gardener_net_vp += best_net;
        if (plan.t_rem == 0 && !pend_generic) pend_gardener = false;
      } else if (best_kind == CandKind::kWarrior) {
        --v_w_sup;
        v_w_war += yards[at(best_idx)].warrior_weight;
        plan.yard_selected[at(best_idx)] = true;
        plan.yard_realizable_net_vp[at(best_idx)] += best_net;
        plan.realizable_warrior_net_vp += best_net;
        if (plan.t_rem == 0 && !pend_generic) pend_warrior = false;
      } else if (best_kind == CandKind::kPassage) {
        v_passage_pos = best_idx;
        plan.passage_cross_flag = true;
        plan.realizable_passage_net_vp += best_net;
        if (plan.t_rem == 0 && !pend_generic) pend_passage = false;
      }
    }
  }

  plan.rem_coins = vb.coins;
  plan.rem_seals = vb.seals;

  // Post-plan garden EOR & plant trigger affordability (shared coin budget, zeroed in R3 when no active pend)
  // Order-invariant: process gardens in canonical descending card_id order, never slot index.
  {
    struct GardenPostItem {
      int g = 0;
      int cid = 0;
    };
    std::array<GardenPostItem, kNumGardenSlots> items{};
    int num_items = 0;
    for (int g = 0; g < kNumGardenSlots; ++g) {
      const int cid = st.garden_card_ids[at(g)];
      if (cid >= 1 && cid <= kNumGardenCards) {
        items[at(num_items++)] = GardenPostItem{g, cid};
      }
    }
    for (int i = 0; i < num_items; ++i) {
      for (int j = i + 1; j < num_items; ++j) {
        if (items[at(j)].cid > items[at(i)].cid) {
          std::swap(items[at(i)], items[at(j)]);
        }
      }
    }

    const auto p_bit = static_cast<std::uint8_t>(1u << seat);
    int v_coins_plant = vb.coins;
    int v_coins_eor = vb.coins;
    for (int ii = 0; ii < num_items; ++ii) {
      const int g = items[at(ii)].g;
      const int cid = items[at(ii)].cid;
      const auto& gc = garden_card(cid);
      const bool occ = (st.garden_occupants[at(g)] & p_bit) != 0;
      const bool active_eor = (st.round < kNumRounds && st.bridge_count[at(g / 2)] > 0);
      if (occ && active_eor) {
        if (gc.kind == GardenKind::kRock) {
          plan.garden_eor_potential += 1.2f;
        } else if (v_coins_eor >= gc.trigger_coin_cost) {
          v_coins_eor -= gc.trigger_coin_cost;
          plan.garden_eor_potential += 1.4f;
        }
      }
      if (gc.kind == GardenKind::kPlant) {
        const bool eligible = plan.garden_selected[at(g)] || (occ && active_eor) ||
                              (opt_plant_slot == g);
        if (eligible && v_coins_plant >= gc.trigger_coin_cost) {
          v_coins_plant -= gc.trigger_coin_cost;
          plan.garden_plant_affordable[at(g)] = true;
        }
      }
    }
  }

  if (!compute_board_dice_plan || plan.rem_round_dice <= 0) {
    return plan;
  }

  // ---- BridgeDie greedy dedup (capped by rem_round_dice & shared rem_coins/rem_seals) ----
  const int reg_cap = regular_space_die_cap(n);
  {
    struct BridgeCand {
      int b = 0;
      int idx = 0;
      int val = 0;
      bool is_left = false;
      int min_cost = 0;
      float prio = 0.0f;
    };
    std::array<BridgeCand, kNumBridges * 2> cands{};
    int num_cands = 0;

    for (int b = 0; b < kNumBridges; ++b) {
      const int cnt = st.bridge_count[at(b)];
      if (cnt <= 0) continue;
      for (int end = 0; end < 2; ++end) {
        if (end == 1 && cnt <= 1) continue;
        const int idx = (end == 0) ? 0 : (cnt - 1);
        const int val = static_cast<int>(st.bridge_dice[at(b)][at(idx)]);
        int min_cost = 999;
        for (int sp = 0; sp < kNumActionSpaces; ++sp) {
          if (sp < kNumMainBoardRegularSpaces) {
            if (st.action_space_count[at(sp)] >= reg_cap) continue;
            if (sp <= kSpaceSteward2) {
              if (matching_room_row_mask(st, static_cast<CastleRoomId>(kRoomSteward0 + sp),
                                         static_cast<DieColor>(b)) == 0) {
                continue;
              }
            } else if (sp <= kSpaceDiplomat1) {
              if (matching_room_row_mask(st, static_cast<CastleRoomId>(kRoomDiplomat0 + (sp - 3)),
                                         static_cast<DieColor>(b)) == 0) {
                continue;
              }
            }
          } else if (sp == kSpaceWell) {
            if (st.well_dice_count >= kMaxWellDice) continue;
          } else {
            const int row = sp - kSpaceDomainRed;
            if (row != b || ps.domain_dice[at(row)] != kEmptyDie ||
                ps.domain_row_used_die[at(row)] != 0) {
              continue;
            }
          }
          const int cost = std::max(0, kActionSpaceBaseValues[at(sp)] - val);
          if (cost < min_cost) min_cost = cost;
        }
        if (min_cost > plan.rem_coins + plan.rem_seals) continue;
        const bool is_left = (idx == 0);
        const float prio = (is_left ? l_val : 0.0f) + 0.5f * static_cast<float>(val) -
                           0.5f * static_cast<float>(min_cost);
        if (num_cands < static_cast<int>(cands.size())) {
          cands[at(num_cands++)] = BridgeCand{b, idx, val, is_left, min_cost, prio};
        }
      }
    }
    const int n_cands = std::clamp(num_cands, 0, static_cast<int>(cands.size()));
    auto bridge_better = [](const BridgeCand& a, const BridgeCand& b) noexcept {
      if (std::abs(a.prio - b.prio) > 1e-5f) return a.prio > b.prio;
      if (a.val != b.val) return a.val > b.val;
      if (a.is_left != b.is_left) return a.is_left;
      return a.b < b.b;
    };
    for (int i = 0; i < n_cands; ++i) {
      for (int j = i + 1; j < n_cands; ++j) {
        if (bridge_better(cands[at(j)], cands[at(i)])) {
          std::swap(cands[at(i)], cands[at(j)]);
        }
      }
    }

    int b_coins = plan.rem_coins;
    int b_seals = plan.rem_seals;
    int rem_d = plan.rem_round_dice;
    for (int ci = 0; ci < num_cands && rem_d > 0; ++ci) {
      const auto& c = cands[at(ci)];
      if (c.min_cost > b_coins + b_seals) continue;
      plan.bridge_die_selected[at(c.b)][at(c.idx)] = true;
      int need = c.min_cost;
      const int use_c = std::min(b_coins, need);
      b_coins -= use_c;
      need -= use_c;
      b_seals -= need;
      --rem_d;
    }
  }

  // ---- Action space & CastleDieSlot greedy dedup (capped by rem_round_dice) ----
  {
    struct SpaceCand {
      int sp = 0;
      int b = 0;
      bool is_right = false;
      int slot_idx = -1;
      int cost = 0;
      int card_id = 0;
      int tile_id = 0;
      float prio = 0.0f;
    };
    std::array<SpaceCand, 64> scands{};
    int num_sc = 0;

    std::array<int, kNumActionSpaces> sp_cap{};
    for (int sp = 0; sp < kNumMainBoardRegularSpaces; ++sp) {
      sp_cap[at(sp)] = std::max(0, reg_cap - static_cast<int>(st.action_space_count[at(sp)]));
    }
    sp_cap[at(kSpaceWell)] = std::max(0, kMaxWellDice - static_cast<int>(st.well_dice_count));
    for (int row = 0; row < kNumColors; ++row) {
      const bool ok = (ps.domain_dice[at(row)] == kEmptyDie &&
                       ps.domain_row_used_die[at(row)] == 0);
      sp_cap[at(kSpaceDomainRed + row)] = ok ? 1 : 0;
    }

    const auto& dt_slots = die_tile_slots();
    for (int s = 0; s < kNumCastleDieSlots; ++s) {
      const auto& sd = dt_slots[at(s)];
      const int tid = st.die_tile_ids[at(s)];
      if (tid < 1 || tid > kNumDieTiles) continue;
      const int col = static_cast<int>(die_tile(tid).front_color);
      const int sp = static_cast<int>(sd.room) - kRoomSteward0;
      if (sp_cap[at(sp)] <= 0) continue;
      if (matching_room_row_mask(st, sd.room, static_cast<DieColor>(col)) == 0) continue;
      const int cid = room_card_id_for(st, static_cast<int>(sd.room));
      const int cnt = st.bridge_count[at(col)];
      for (int er = 0; er < 2; ++er) {
        if (cnt <= 0 || (er == 1 && cnt <= 1)) continue;
        const int idx = (er == 0) ? 0 : (cnt - 1);
        const int val = static_cast<int>(st.bridge_dice[at(col)][at(idx)]);
        const int cost = std::max(0, kActionSpaceBaseValues[at(sp)] - val);
        if (cost > plan.rem_coins + plan.rem_seals) continue;
        const float prio = (er == 0 ? l_val : 0.0f) + 0.5f * static_cast<float>(val) +
                           0.3f * static_cast<float>(kActionSpaceBaseValues[at(sp)]);
        if (num_sc < 64) scands[at(num_sc++)] = SpaceCand{sp, col, er != 0, s, cost, cid, tid, prio};
      }
    }

    for (int sp = kSpaceOutside0; sp < kNumActionSpaces; ++sp) {
      if (sp_cap[at(sp)] <= 0) continue;
      for (int b = 0; b < kNumBridges; ++b) {
        if (sp >= kSpaceDomainRed && b != (sp - kSpaceDomainRed)) continue;
        const int cnt = st.bridge_count[at(b)];
        for (int er = 0; er < 2; ++er) {
          if (cnt <= 0 || (er == 1 && cnt <= 1)) continue;
          const int idx = (er == 0) ? 0 : (cnt - 1);
          const int val = static_cast<int>(st.bridge_dice[at(b)][at(idx)]);
          const int cost = std::max(0, kActionSpaceBaseValues[at(sp)] - val);
          if (cost > plan.rem_coins + plan.rem_seals) continue;
          const float prio = (er == 0 ? l_val : 0.0f) + 0.5f * static_cast<float>(val) +
                             0.3f * static_cast<float>(kActionSpaceBaseValues[at(sp)]);
          if (num_sc < 64) scands[at(num_sc++)] = SpaceCand{sp, b, er != 0, -1, cost, 0, 0, prio};
        }
      }
    }

    const int n_sc = std::clamp(num_sc, 0, static_cast<int>(scands.size()));
    if (n_sc > 1) {
      std::sort(scands.begin(), scands.begin() + n_sc,
                [](const SpaceCand& a, const SpaceCand& b) {
                  if (std::abs(a.prio - b.prio) > 1e-5f) return a.prio > b.prio;
                  if (a.cost != b.cost) return a.cost < b.cost;
                  if (a.card_id != b.card_id) return a.card_id > b.card_id;
                  if (a.tile_id != b.tile_id) return a.tile_id > b.tile_id;
                  if (a.b != b.b) return a.b < b.b;
                  if (a.is_right != b.is_right) return !a.is_right;
                  return a.sp < b.sp;
                });
    }

    std::array<bool, kNumBridges> left_avail{};
    std::array<bool, kNumBridges> right_avail{};
    for (int b = 0; b < kNumBridges; ++b) {
      const int cnt = st.bridge_count[at(b)];
      const bool single_right = ((st.bridge_single_right_mask >> b) & 1u) != 0;
      left_avail[at(b)] = cnt >= 2 || (cnt == 1 && !single_right);
      right_avail[at(b)] = cnt >= 2 || (cnt == 1 && single_right);
    }

    int s_coins = plan.rem_coins;
    int s_seals = plan.rem_seals;
    int rem_sp = plan.rem_round_dice;
    for (int ci = 0; ci < num_sc && rem_sp > 0; ++ci) {
      const auto& c = scands[at(ci)];
      if (sp_cap[at(c.sp)] <= 0) continue;
      if (!c.is_right && !left_avail[at(c.b)]) continue;
      if (c.is_right && !right_avail[at(c.b)]) continue;
      if (c.cost > s_coins + s_seals) continue;
      if (c.slot_idx >= 0) {
        if (!c.is_right && plan.castle_die_slot_left[at(c.slot_idx)]) continue;
        if (c.is_right && plan.castle_die_slot_right[at(c.slot_idx)]) continue;
      }

      plan.space_selected[at(c.sp)] = true;
      if (c.slot_idx >= 0) {
        if (!c.is_right) plan.castle_die_slot_left[at(c.slot_idx)] = true;
        else plan.castle_die_slot_right[at(c.slot_idx)] = true;
      }
      --sp_cap[at(c.sp)];
      if (!c.is_right) left_avail[at(c.b)] = false;
      else right_avail[at(c.b)] = false;
      int need = c.cost;
      const int use_c = std::min(s_coins, need);
      s_coins -= use_c;
      need -= use_c;
      s_seals -= need;
      --rem_sp;
    }
  }

  return plan;
}

float draft_pair_heuristic(const DraftPair& dp) noexcept {
  float score = 0.0f;
  if (dp.res_card_id >= 1 && dp.res_card_id <= kNumStartingResourceCards) {
    const auto& src = starting_resource_card(dp.res_card_id);
    for (const auto& ga : src.front_gains) {
      if (ga.kind == EffectKind::kNone || ga.amount <= 0) continue;
      if (ga.kind == EffectKind::kVp) score += 1.0f * static_cast<float>(ga.amount);
      else if (ga.kind == EffectKind::kSeal) score += 0.8f * static_cast<float>(ga.amount);
      else if (ga.kind == EffectKind::kCoin) score += 0.35f * static_cast<float>(ga.amount);
      else if (ga.kind == EffectKind::kTime) score += 0.6f * static_cast<float>(ga.amount);
      else score += 0.55f * static_cast<float>(ga.amount);
    }
    if (src.decree_id >= 1 && src.decree_id <= 3) score += 0.7f;
    score += 0.4f;
  }
  if (dp.act_card_id >= 1 && dp.act_card_id <= 3) {
    score += 0.5f;
  }
  return score;
}

int clan_rel_id(ClanKind clan) noexcept {
  if (clan == kClanCourtier) return kRelClanBase + 0;
  if (clan == kClanGardener) return kRelClanBase + 1;
  if (clan == kClanWarrior) return kRelClanBase + 2;
  return 0;
}

}  // namespace

TheWhiteCastleEncoder::TheWhiteCastleEncoder() {
  layout_.variable_tokens = true;
  layout_.token_positions = false;
  layout_.token_dim = kTokenDim;
  layout_.num_token_types = kNumTokenTypes;
  layout_.num_entity_ids = kNumEntityIds;
  layout_.num_pointer_heads = kNumPointerHeads;
  layout_.action_token.assign(at(kActionSpace), -1);
  layout_.action_head.assign(at(kActionSpace), -1);
  layout_.num_anchor_ids = kNumAnchors;
  layout_.anchor_action.assign(at(kNumAnchors * kNumPointerHeads), -1);
  layout_.relation_key_column = kRelKeyCol;
  layout_.relation_link_column = kRelLinkCol;
  layout_.relation_link_count = kRelLinkCount;
  layout_.relation_max_id = kRelMaxId;
  layout_.graph_sparse_mask = false;
  bind_thewhitecastle_anchors(layout_);
}

std::string TheWhiteCastleEncoder::layout_json() {
  return "{\"token_dim\":96,\"header\":4,"
         "\"header_fields\":[\"valid\",\"entity\",\"anchor\",\"type\"],"
         "\"num_heads\":11,\"relation_key_column\":91,\"relation_link_column\":92,"
         "\"relation_link_count\":4,\"relation_max_id\":64,"
         "\"token_positions\":false,\"graph_sparse_mask\":false,"
         "\"types\":[\"global\",\"self_player\",\"opp_player\",\"bridge_die\",\"castle_room\","
         "\"castle_die_slot\",\"garden\",\"yard_and_space\",\"personal_domain\",\"action_or_draft\"]}";
}

void TheWhiteCastleEncoder::encode_features(const IGameState& masked_state,
                                            int perspective_player,
                                            const IBeliefTracker* /*tracker*/,
                                            std::vector<float>* out) const {
  const auto& st = checked_cast<TheWhiteCastleState>(masked_state);
  const int n = st.num_players();
  const int obs = std::clamp(perspective_player, 0, n - 1);
  const auto& self_ps = st.players[at(obs)];

  auto rel_to_abs = [obs, n](int rel_p) noexcept -> int { return (obs + rel_p) % n; };
  auto abs_to_rel = [obs, n](int abs_p) noexcept -> int { return (abs_p - obs + n) % n; };

  out->clear();
  out->reserve(72 * kTokenDim);

  auto push_token = [&](int entity_id, int anchor_1based, int type_id,
                        int rel_key, int l0, int l1, int l2, int l3) -> float* {
    const std::size_t off = out->size();
    out->resize(off + kTokenDim, 0.0f);
    float* row = out->data() + off;
    row[0] = 1.0f;
    row[1] = static_cast<float>(entity_id);
    row[2] = static_cast<float>(anchor_1based);
    row[3] = static_cast<float>(type_id);
    row[kRelKeyCol] = static_cast<float>(rel_key);
    row[kRelLinkCol + 0] = static_cast<float>(l0);
    row[kRelLinkCol + 1] = static_cast<float>(l1);
    row[kRelLinkCol + 2] = static_cast<float>(l2);
    row[kRelLinkCol + 3] = static_cast<float>(l3);
    return row + kHeader;  // 87 feature floats [0..86]
  };

  // ---- 0. Global Token (1) ----
  {
    float* f = push_token(kEntGlobal, 0, kTypeGlobal, 0, 0, 0, 0, 0);
    if (st.round >= 1 && st.round <= 3) f[st.round - 1] = 1.0f;
    f[3] = static_cast<float>(st.round) / 3.0f;
    const int dr = std::clamp(st.dice_round(), 1, 3);
    f[4 + dr - 1] = 1.0f;
    f[7] = static_cast<float>(st.turns_taken_in_round) / static_cast<float>(3 * n);
    int tot_bridge = 0;
    for (int b = 0; b < kNumBridges; ++b) {
      tot_bridge += st.bridge_count[at(b)];
      f[9 + b] = static_cast<float>(st.bridge_count[at(b)]) / 5.0f;
    }
    f[8] = static_cast<float>(tot_bridge) / 15.0f;
    f[12] = static_cast<float>(remaining_main_turns_for(st, obs)) / 9.0f;
    if (n >= 2 && n <= 4) f[13 + (n - 2)] = 1.0f;
    const int ph = static_cast<int>(st.phase);
    if (ph >= 0 && ph < 4) f[16 + ph] = 1.0f;
    const PendingFrame pf = st.has_pending() ? st.top_pending() : PendingFrame{};
    if (pf.kind >= 0 && pf.kind <= 24) {
      f[20 + pf.kind] = 1.0f;
    } else if (pf.kind == static_cast<int>(PendingKind::kPendEorChooseGarden)) {
      f[44] = 1.0f;
      f[69] = 1.0f;
    }
    f[45] = static_cast<float>(st.pending_len) / 12.0f;
    f[46] = static_cast<float>(pf.params[0]) / 10.0f;
    f[47] = static_cast<float>(pf.params[1]) / 10.0f;
    f[48] = static_cast<float>(pf.params[2]) / 10.0f;
    f[49] = static_cast<float>(st.steward_deck_len) / 12.0f;
    f[50] = static_cast<float>(st.diplomat_deck_len) / 10.0f;
    f[51 + abs_to_rel(st.game_first_player_)] = 1.0f;
    if (st.turn_order[0] >= 0 && st.turn_order[0] < n) {
      f[55 + abs_to_rel(st.turn_order[0])] = 1.0f;
    }
    for (int rp = 0; rp < n; ++rp) {
      f[59 + rp] = static_cast<float>(remaining_main_turns_for(st, rel_to_abs(rp))) / 9.0f;
    }
    if (st.current_player_ >= 0 && st.current_player_ < n) {
      f[63 + abs_to_rel(st.current_player_)] = 1.0f;
    }
    f[67] = static_cast<float>(st.draft_step) / 5.0f;
    f[68] = (st.round < kNumRounds) ? 1.0f : 0.0f;
  }

  // ---- 1. Player Tokens (N, rel_p = 0..N-1) ----
  std::array<GreedyRealizablePlan, kMaxPlayers> plans{};
  for (int rp = 0; rp < n; ++rp) {
    plans[at(rp)] = compute_greedy_realizable_plan(st, rel_to_abs(rp), rp == 0);
  }
  const auto& self_plan = plans[0];

  const float self_lantern_val = lantern_single_equiv(self_ps);
  for (int rp = 0; rp < n; ++rp) {
    const int ap = rel_to_abs(rp);
    const auto& ps = st.players[at(ap)];
    const auto& plan = plans[at(rp)];
    float* f = push_token(rp == 0 ? kEntSelf : kEntOpp, 0,
                          rp == 0 ? kTypeSelfPlayer : kTypeOppPlayer,
                          kRelPlayerBase + rp, kRelDaimyoRoom, 0, 0, 0);
    f[rp] = 1.0f;
    f[4] = (ap == st.current_player_) ? 1.0f : 0.0f;
    const int tr = player_turn_rank(st, ap);
    f[5] = static_cast<float>(tr) / 3.0f;
    if (tr >= 0 && tr < 4) f[6 + tr] = 1.0f;

    f[10] = static_cast<float>(ps.food) / 7.0f;
    f[11] = static_cast<float>(ps.iron) / 7.0f;
    f[12] = static_cast<float>(ps.pearl) / 7.0f;
    f[13] = static_cast<float>(kMaxBasicResource - ps.food) / 7.0f;
    f[14] = static_cast<float>(kMaxBasicResource - ps.iron) / 7.0f;
    f[15] = static_cast<float>(kMaxBasicResource - ps.pearl) / 7.0f;
    f[16] = static_cast<float>(ps.coins) / 20.0f;
    f[17] = static_cast<float>(ps.seals) / 5.0f;
    f[18] = static_cast<float>(ps.coins + ps.seals) / 20.0f;
    f[19] = static_cast<float>(std::max(0, static_cast<int>(ps.coins) + ps.seals) / 5) / 5.0f;
    f[20] = static_cast<float>(ps.seals / 2) / 2.0f;

    f[21] = static_cast<float>(ps.courtiers_supply) / 5.0f;
    f[22] = static_cast<float>(ps.gardeners_supply) / 5.0f;
    f[23] = static_cast<float>(ps.warriors_supply) / 5.0f;

    f[24] = static_cast<float>(ps.passage_pos) / 20.0f;
    f[25] = static_cast<float>(passage_endgame_vp(ps.passage_pos)) / 15.0f;
    int next_gap = 0;
    int next_dvp = 0;
    if (ps.passage_pos <= 5) { next_gap = 1; next_dvp = 3; }
    else if (ps.passage_pos <= 10) { next_gap = 2; next_dvp = 3; }
    else if (ps.passage_pos <= 14) { next_gap = 3; next_dvp = 4; }
    else if (ps.passage_pos < kMaxPassagePos) { next_gap = 0; next_dvp = 1; }
    f[26] = static_cast<float>(next_gap) / 3.0f;
    f[27] = plan.passage_cross_flag ? 1.0f : 0.0f;
    f[28] = static_cast<float>(next_dvp) / 4.0f;

    int wins_tie = 0;
    for (int q = 0; q < n; ++q) {
      if (q == ap) continue;
      const auto& oq = st.players[at(q)];
      if (ps.passage_pos > oq.passage_pos ||
          (ps.passage_pos == oq.passage_pos && ps.passage_prio > oq.passage_prio)) {
        ++wins_tie;
      }
    }
    f[29] = static_cast<float>(wins_tie) / static_cast<float>(std::max(1, n - 1));

    for (int k = 0; k < kNumLanternTypes; ++k) {
      f[30 + k] = static_cast<float>(ps.lantern_counts[at(k)]) / 3.0f;
    }
    f[37] = static_cast<float>(ps.lantern_card_count) / 6.0f;
    const float l_val = lantern_single_equiv(ps);
    f[38] = l_val / 5.0f;
    f[39] = plan.future_lantern_vp / 10.0f;

    const ScoreBreakdown sb = st.compute_score_breakdown(ap);
    int cur_tot = 0;
    for (int k = 0; k < kNumScoreCategories; ++k) {
      f[40 + k] = static_cast<float>(sb[at(k)]) / 20.0f;
      cur_tot += sb[at(k)];
    }
    f[46] = static_cast<float>(cur_tot) / 60.0f;
    f[47] = static_cast<float>(ps.vp_during_game) / 20.0f;

    const int inner_c = st.inner_castle_courtiers(ap);
    const int w_war = st.weighted_training_warriors(ap);
    f[48] = static_cast<float>(inner_c) / 6.0f;
    f[49] = static_cast<float>(st.courtiers_in_room[at(kRoomGate)][at(ap)]) / 4.0f;
    f[50] = static_cast<float>(w_war) / 6.0f;
    f[51] = plan.realizable_warrior_net_vp / 12.0f;
    f[52] = plan.realizable_courtier_net_vp / 15.0f;
    f[53] = plan.realizable_gardener_net_vp / 15.0f;
    f[54] = plan.realizable_passage_net_vp / 10.0f;
    f[55] = plan.garden_eor_potential / 10.0f;
    f[56] = static_cast<float>(plan.t_rem) / 9.0f;
    for (int g = 0; g < kNumBeliefCardGroups; ++g) {
      f[57 + g] = static_cast<float>(ps.unknown_lantern_by_group[at(g)]) / 3.0f;
    }
    for (int d = 0; d < 3; ++d) {
      f[63 + d] = ((ps.decree_mask & (1u << d)) != 0) ? 1.0f : 0.0f;
      f[66 + d] = static_cast<float>(ps.domain_row_used_die[at(d)]);
      f[69 + d] = static_cast<float>(ps.domain_row_used_bonus[at(d)]);
    }
    f[72] = plan.total_realizable_net_vp / 20.0f;
    f[73] = static_cast<float>(plan.actions_allocated) / 9.0f;
    f[74] = (ps.passage_pos <= 14 && ps.seals >= next_gap) ? 1.0f : 0.0f;
    f[75] = static_cast<float>(plan.rem_round_dice) / 3.0f;
  }

  // ---- 2. BridgeDie Tokens (0..15) ----
  const auto self_bit = static_cast<std::uint8_t>(1u << obs);
  const std::uint8_t opp_mask = static_cast<std::uint8_t>(((1u << n) - 1u) & ~self_bit);
  constexpr std::array<int, 5> kBridgeRefBases = {1, 3, 4, 5, 6};

  for (int b = 0; b < kNumBridges; ++b) {
    const int cnt = st.bridge_count[at(b)];
    const bool self_has_garden =
        ((st.garden_occupants[at(2 * b)] | st.garden_occupants[at(2 * b + 1)]) & self_bit) != 0;
    const bool opp_has_garden =
        ((st.garden_occupants[at(2 * b)] | st.garden_occupants[at(2 * b + 1)]) & opp_mask) != 0;
    for (int i = 0; i < cnt; ++i) {
      const int val = static_cast<int>(st.bridge_dice[at(b)][at(i)]);
      float* f = push_token(0, 0, kTypeBridgeDie,
                            kRelBridgeBase + b, kRelDieColorBase + b, 0, 0, 0);
      f[b] = 1.0f;
      f[3] = static_cast<float>(val) / 6.0f;
      if (val >= 1 && val <= 6) f[4 + (val - 1)] = 1.0f;
      f[10] = static_cast<float>(i) / 4.0f;
      const bool is_left = (i == 0);
      const bool is_right = (i == cnt - 1 && cnt > 1);
      f[11] = is_left ? 1.0f : 0.0f;
      f[12] = is_right ? 1.0f : 0.0f;
      f[13] = (cnt == 1) ? 1.0f : 0.0f;
      f[14] = (is_left || is_right) ? 1.0f : 0.0f;
      const bool b_sel = self_plan.bridge_die_selected[at(b)][at(i)];
      for (int k = 0; k < 5; ++k) {
        const int delta = val - kBridgeRefBases[at(k)];
        f[15 + k] = static_cast<float>(delta) / 5.0f;
        // Layer 1 independent facts (never masked by greedy plan or T_rem)
        f[20 + k] = (static_cast<int>(self_ps.coins) + delta >= 0) ? 1.0f : 0.0f;
        f[25 + k] =
            (static_cast<int>(self_ps.coins) + static_cast<int>(self_ps.seals) + delta >= 0)
                ? 1.0f
                : 0.0f;
      }
      f[30] = static_cast<float>(cnt) / 5.0f;
      f[31] = (cnt == 1) ? 1.0f : 0.0f;
      f[32] = (cnt == 2) ? 1.0f : 0.0f;
      if (st.round < kNumRounds && cnt <= 2) {
        f[33] = self_has_garden ? 1.0f : 0.0f;
        f[34] = opp_has_garden ? 1.0f : 0.0f;
      }
      f[35] = (b_sel && is_left) ? (self_lantern_val / 5.0f) : 0.0f;
      f[36] = b_sel ? 1.0f : 0.0f;
    }
  }

  // ---- 3. CastleRoom Tokens (7) ----
  const int reg_cap = regular_space_die_cap(n);
  const auto& c_moves_list = courtier_moves();
  const bool daimyo_has_free = has_free_daimyo_slot(st);
  const int self_w_war = st.weighted_training_warriors(obs);
  for (int r = 0; r < kNumCastleRooms; ++r) {
    const int ent = (r == kRoomGate) ? kEntGate : (r == kRoomDaimyo ? kEntDaimyo : 0);
    const int r_key = (r == kRoomDaimyo) ? kRelDaimyoRoom : (kRelCastleRoomBase + r);
    int l0 = 0, l1 = 0, l2 = 0, l3 = 0;
    if (r == kRoomGate) {
      l0 = kRelCastleRoomBase + kRoomDiplomat0;
      l1 = kRelCastleRoomBase + kRoomDiplomat1;
      l2 = kRelClanBase + 0;
    } else if (r >= kRoomSteward0 && r <= kRoomSteward2) {
      l0 = kRelCastleRoomBase + kRoomGate;
      l1 = kRelCastleRoomBase + kRoomDiplomat0;
      l2 = kRelCastleRoomBase + kRoomDiplomat1;
      l3 = kRelDaimyoRoom;
    } else if (r == kRoomDiplomat0 || r == kRoomDiplomat1) {
      l0 = kRelDaimyoRoom;
      l1 = kRelClanBase + 0;
    } else {
      l0 = kRelClanBase + 0;
    }

    float* f = push_token(ent, kAnchorCastleRoomBase + r, kTypeCastleRoom,
                          r_key, l0, l1, l2, l3);
    f[kCastleRoomFloors[at(r)]] = 1.0f;
    f[4] = static_cast<float>(kCastleRoomEndgameVp[at(r)]) / 10.0f;

    // Layer 1 facts: objective enter/climb reachability (independent of greedy plan & T_rem)
    bool can_enter_cp = false;
    bool can_enter_seals = false;
    if (r == kRoomGate) {
      can_enter_cp = (self_ps.courtiers_supply > 0 && self_ps.coins >= 2);
      can_enter_seals =
          (self_ps.courtiers_supply > 0 && (self_ps.coins + self_ps.seals) >= 2);
    } else {
      const bool room_cap_ok = (r != kRoomDaimyo) || daimyo_has_free;
      if (room_cap_ok) {
        for (int m = 1; m < kNumCourtierMoves; ++m) {
          const auto& mv = c_moves_list[at(m)];
          if (static_cast<int>(mv.to_room) != r) continue;
          if (st.courtiers_in_room[at(mv.from_room)][at(obs)] <= 0) continue;
          if (self_ps.pearl >= mv.pearl_cost) can_enter_cp = true;
          if (self_ps.pearl + self_ps.seals / 2 >= mv.pearl_cost) can_enter_seals = true;
        }
      }
    }
    f[5] = can_enter_cp ? 1.0f : 0.0f;
    f[17] = can_enter_seals ? 1.0f : 0.0f;

    for (int rp = 0; rp < n; ++rp) {
      f[6 + rp] = static_cast<float>(st.courtiers_in_room[at(r)][at(rel_to_abs(rp))]) / 4.0f;
    }
    if (r >= kRoomSteward0 && r <= kRoomDiplomat1) {
      const int sp = r - kRoomSteward0;
      const int cnt = st.action_space_count[at(sp)];
      const int base_val = kActionSpaceBaseValues[at(sp)];
      f[10] = static_cast<float>(cnt) / 2.0f;
      f[11] = (cnt >= reg_cap) ? 1.0f : 0.0f;
      f[13] = self_plan.space_selected[at(sp)] ? 1.0f : 0.0f;

      bool die_coin_ok = false;
      bool die_liq_ok = false;
      bool has_match_bridge = false;
      if (cnt < reg_cap) {
        for (int b = 0; b < kNumBridges; ++b) {
          if (matching_room_row_mask(st, static_cast<CastleRoomId>(r),
                                     static_cast<DieColor>(b)) == 0) {
            continue;
          }
          const int b_cnt = st.bridge_count[at(b)];
          if (b_cnt <= 0) continue;
          const bool single_right = ((st.bridge_single_right_mask >> b) & 1u) != 0;
          has_match_bridge = true;
          for (int er = 0; er < 2; ++er) {
            if (b_cnt == 1 && ((er != 0) != single_right)) continue;
            const int idx = (er == 0) ? 0 : (b_cnt - 1);
            const int val = static_cast<int>(st.bridge_dice[at(b)][at(idx)]);
            if (static_cast<int>(self_ps.coins) + val - base_val >= 0) die_coin_ok = true;
            if (static_cast<int>(self_ps.coins) + static_cast<int>(self_ps.seals) + val -
                    base_val >=
                0) {
              die_liq_ok = true;
            }
          }
        }
      }
      f[18] = die_coin_ok ? 1.0f : 0.0f;
      f[19] = die_liq_ok ? 1.0f : 0.0f;
      f[85] = has_match_bridge ? 1.0f : 0.0f;
    }
    f[12] = self_plan.room_selected[at(r)] ? 1.0f : 0.0f;  // Layer 2 in_budget_plan
    f[83] = (r < kRoomDaimyo || daimyo_has_free) ? 1.0f : 0.0f;
    f[84] = (r >= kRoomSteward0 && st.courtiers_in_room[at(kRoomGate)][at(obs)] > 0)
                ? (static_cast<float>(self_w_war) / 6.0f)
                : 0.0f;
    f[86] = self_plan.room_realizable_net_vp[at(r)] / 10.0f;  // Layer 3 planned_net_vp

    if (r >= kRoomSteward0 && r <= kRoomSteward2) {
      const int cid = st.steward_slots[at(r - kRoomSteward0)];
      if (cid >= 1 && cid <= kNumStewardCards) {
        const auto& sc = steward_card(cid);
        f[14 + static_cast<int>(sc.dark_clan)] = 1.0f;
        for (int b = 0; b < 3; ++b) {
          encode_action_block(f + 20 + b * kBlockVecDim, sc.rows[at(b)]);
        }
      }
    } else if (r == kRoomDiplomat0 || r == kRoomDiplomat1) {
      const int cid = st.diplomat_slots[at(r - kRoomDiplomat0)];
      if (cid >= 1 && cid <= kNumDiplomatCards) {
        const auto& dc = diplomat_card(cid);
        f[14 + static_cast<int>(dc.dark_clan)] = 1.0f;
        for (int b = 0; b < 2; ++b) {
          encode_action_block(f + 20 + b * kBlockVecDim, dc.blocks[at(b)]);
        }
      }
    } else if (r == kRoomDaimyo) {
      if (st.daimyo_card_id >= 1 && st.daimyo_card_id <= kNumDaimyoCards) {
        const auto& dc = daimyo_card(st.daimyo_card_id);
        for (int sl = 0; sl < 3; ++sl) {
          const int own = st.daimyo_slot_owner[at(sl)];
          float* sf = f + 20 + sl * kBlockVecDim;
          sf[0] = (own == obs) ? 1.0f : 0.0f;
          sf[1] = (own >= 0 && own != obs) ? 1.0f : 0.0f;
          add_effect_atom(sf + 2, dc.slots[at(sl)]);
        }
      }
    }
  }

  // ---- 4. CastleDieSlot Tokens (13: slots 0..12) ----
  const auto& dt_slots = die_tile_slots();
  for (int s = 0; s < kNumCastleDieSlots; ++s) {
    const auto& sd = dt_slots[at(s)];
    const int tid = st.die_tile_ids[at(s)];
    if (tid < 1 || tid > kNumDieTiles) continue;
    const auto& dt = die_tile(tid);
    const int col = static_cast<int>(dt.front_color);
    const int sp = static_cast<int>(sd.room) - kRoomSteward0;

    float* f = push_token(0, kAnchorCastleDieSlotBase + s, kTypeCastleDieSlot,
                          kRelDieColorBase + col,
                          st.bridge_count[at(col)] > 0 ? (kRelBridgeBase + col) : 0,
                          kRelCastleRoomBase + static_cast<int>(sd.room),
                          0, 0);
    f[col] = 1.0f;
    f[3] = sd.is_diamond_top ? 1.0f : 0.0f;
    f[4] = sd.is_diamond_top ? 0.0f : 1.0f;
    const bool is_2f = (sd.room == kRoomDiplomat0 || sd.room == kRoomDiplomat1);
    f[is_2f ? 6 : 5] = 1.0f;
    f[7] = static_cast<float>(kActionSpaceBaseValues[at(sp)]) / 6.0f;
    f[8] = static_cast<float>(sd.card_row) / 2.0f;
    const int cnt = st.action_space_count[at(sp)];
    f[9] = static_cast<float>(cnt) / 2.0f;
    f[10] = (cnt >= reg_cap) ? 1.0f : 0.0f;
    f[11] = static_cast<float>(reg_cap) / 2.0f;
    f[12] = self_plan.castle_die_slot_left[at(s)] ? 1.0f : 0.0f;
    f[13] = self_plan.castle_die_slot_right[at(s)] ? 1.0f : 0.0f;
    add_effect_atom(f + 14, dt.back_reward);

    if (!is_2f) {
      const int cid = st.steward_slots[at(sd.room - kRoomSteward0)];
      if (cid >= 1 && cid <= kNumStewardCards && sd.card_row >= 0 && sd.card_row < 3) {
        encode_action_block(f + 33, steward_card(cid).rows[at(sd.card_row)]);
      }
    } else {
      const int cid = st.diplomat_slots[at(sd.room - kRoomDiplomat0)];
      if (cid >= 1 && cid <= kNumDiplomatCards && sd.card_row >= 0 && sd.card_row < 2) {
        encode_action_block(f + 33, diplomat_card(cid).blocks[at(sd.card_row)]);
      }
    }
    f[54 + sp] = 1.0f;

    // Layer 1 facts: independent left/right placement feasibility on this slot
    const int base_val = kActionSpaceBaseValues[at(sp)];
    const int b_cnt = st.bridge_count[at(col)];
    const bool space_open = (cnt < reg_cap);
    bool left_coin_ok = false;
    bool right_coin_ok = false;
    bool left_liq_ok = false;
    bool right_liq_ok = false;
    if (space_open && b_cnt >= 1) {
      const int l_val_d = static_cast<int>(st.bridge_dice[at(col)][0]);
      left_coin_ok = (static_cast<int>(self_ps.coins) + l_val_d - base_val >= 0);
      left_liq_ok =
          (static_cast<int>(self_ps.coins) + static_cast<int>(self_ps.seals) + l_val_d - base_val >=
           0);
      if (b_cnt >= 2) {
        const int r_val_d = static_cast<int>(st.bridge_dice[at(col)][at(b_cnt - 1)]);
        right_coin_ok = (static_cast<int>(self_ps.coins) + r_val_d - base_val >= 0);
        right_liq_ok = (static_cast<int>(self_ps.coins) + static_cast<int>(self_ps.seals) +
                            r_val_d - base_val >=
                        0);
      }
    }
    f[59] = left_coin_ok ? 1.0f : 0.0f;
    f[60] = right_coin_ok ? 1.0f : 0.0f;
    f[61] = left_liq_ok ? 1.0f : 0.0f;
    f[62] = right_liq_ok ? 1.0f : 0.0f;
    // Layer 2 unified in_budget_plan & Layer 3 planned lantern VP
    f[63] = (self_plan.castle_die_slot_left[at(s)] || self_plan.castle_die_slot_right[at(s)])
                ? 1.0f
                : 0.0f;
    f[64] = self_plan.castle_die_slot_left[at(s)] ? (self_lantern_val / 5.0f) : 0.0f;
  }

  // ---- 5. Garden Tokens (6) ----
  for (int g = 0; g < kNumGardenSlots; ++g) {
    const int bridge = g / 2;
    const int cid = st.garden_card_ids[at(g)];
    float* f = push_token(0, kAnchorGardenBase + g, kTypeGarden,
                          0, kRelDieColorBase + bridge,
                          st.bridge_count[at(bridge)] > 0 ? (kRelBridgeBase + bridge) : 0,
                          kRelClanBase + 1, 0);
    f[bridge] = 1.0f;
    if (cid >= 1 && cid <= kNumGardenCards) {
      const auto& gc = garden_card(cid);
      const bool self_occ = (st.garden_occupants[at(g)] & self_bit) != 0;
      f[gc.kind == GardenKind::kRock ? 3 : 4] = 1.0f;
      f[5] = static_cast<float>(gc.food_cost) / 5.0f;
      f[6] = static_cast<float>(gc.endgame_vp) / 9.0f;
      f[7] = static_cast<float>(gc.trigger_coin_cost) / 4.0f;
      add_effect_atom(f + 8, gc.effect);
      // Layer 2 in_budget_plan & Layer 3 planned_net_vp
      f[31] = self_plan.garden_selected[at(g)] ? 1.0f : 0.0f;
      f[32] = self_plan.garden_plant_affordable[at(g)] ? 1.0f : 0.0f;
      f[36] = self_plan.garden_realizable_net_vp[at(g)] / 10.0f;
      // Layer 1 independent facts (never masked by greedy plan or T_rem)
      f[37] = (!self_occ && self_ps.gardeners_supply > 0 && self_ps.food >= gc.food_cost)
                  ? 1.0f
                  : 0.0f;
      f[38] = (!self_occ && self_ps.gardeners_supply > 0 &&
               (self_ps.food + self_ps.seals / 2) >= gc.food_cost)
                  ? 1.0f
                  : 0.0f;
      f[39] = (gc.kind == GardenKind::kPlant && self_ps.coins >= gc.trigger_coin_cost) ? 1.0f : 0.0f;
      f[40] = (gc.kind == GardenKind::kPlant &&
               (self_ps.coins + self_ps.seals) >= gc.trigger_coin_cost)
                  ? 1.0f
                  : 0.0f;
    }
    for (int rp = 0; rp < n; ++rp) {
      const int ap = rel_to_abs(rp);
      f[27 + rp] = ((st.garden_occupants[at(g)] & (1u << ap)) != 0) ? 1.0f : 0.0f;
    }
    const bool active_eor = (st.round < kNumRounds && st.bridge_count[at(bridge)] > 0);
    f[33] = active_eor ? 1.0f : 0.0f;
    f[34] = (active_eor && f[27] > 0.5f) ? 1.0f : 0.0f;
    f[35] = static_cast<float>(st.bridge_count[at(bridge)]) / 5.0f;
  }

  // ---- 6. YardAndBoardSpace Tokens (6: 3 Yards + 2 Outside + 1 Well) ----
  const auto& yards = training_yards();
  auto has_affordable_any_bridge_die = [&](int base_val, int budget_coins) noexcept -> bool {
    for (int b = 0; b < kNumBridges; ++b) {
      const int cnt = st.bridge_count[at(b)];
      if (cnt <= 0) continue;
      for (int er = 0; er < 2; ++er) {
        if (er == 1 && cnt <= 1) continue;
        const int idx = (er == 0) ? 0 : (cnt - 1);
        const int val = static_cast<int>(st.bridge_dice[at(b)][at(idx)]);
        if (budget_coins + val - base_val >= 0) return true;
      }
    }
    return false;
  };
  for (int y = 0; y < kNumTrainingYards; ++y) {
    const auto& yd = yards[at(y)];
    float* f = push_token(0, kAnchorYardBase + y, kTypeYardAndBoardSpace,
                          0, kRelClanBase + 2, 0, 0, 0);
    f[0] = 1.0f;
    f[3] = static_cast<float>(yd.iron_cost) / 5.0f;
    f[4] = static_cast<float>(yd.warrior_weight) / 2.0f;
    for (int rp = 0; rp < n; ++rp) {
      f[5 + rp] = static_cast<float>(st.yard_warriors[at(y)][at(rel_to_abs(rp))]) / 5.0f;
    }
    f[9] = self_plan.yard_selected[at(y)] ? 1.0f : 0.0f;
    f[10] = self_plan.yard_realizable_net_vp[at(y)] / 12.0f;
    for (int t = 0; t < yd.num_tile_slots; ++t) {
      const int ys = yd.tile_slots[at(t)];
      const int tid = st.yard_tile_ids[at(ys)];
      if (tid >= 1 && tid <= kNumYardTiles) {
        const EffectAtom ef = (st.yard_tile_sides[at(ys)] == 0)
                                  ? yard_tile(tid).blue_front
                                  : yard_tile(tid).yellow_back;
        add_effect_atom(f + 11 + t * kEffectVecDim, ef);
        if (st.yard_tile_sides[at(ys)] == 0) f[50] = 1.0f;
      }
    }
    f[49] = (yd.num_tile_slots == 2) ? 1.0f : 0.0f;
    // Layer 1 independent facts
    f[60] = (self_ps.warriors_supply > 0 && self_ps.iron >= yd.iron_cost) ? 1.0f : 0.0f;
    f[61] = (self_ps.warriors_supply > 0 &&
             (self_ps.iron + self_ps.seals / 2) >= yd.iron_cost)
                ? 1.0f
                : 0.0f;
    // Layer 2 unified in_budget_plan
    f[64] = self_plan.yard_selected[at(y)] ? 1.0f : 0.0f;
  }

  for (int o = 0; o < 2; ++o) {
    const int sp = kSpaceOutside0 + o;
    const int l0 = kRelClanBase + 0;  // Courtier
    const int l1 = kRelClanBase + (o == 0 ? 1 : 2);
    float* f = push_token(o == 0 ? kEntOutside0 : kEntOutside1,
                          kAnchorOutsideBase + o, kTypeYardAndBoardSpace,
                          0, l0, l1, 0, 0);
    f[1] = 1.0f;
    const int cnt = st.action_space_count[at(sp)];
    const int base_val = kActionSpaceBaseValues[at(sp)];
    f[51] = static_cast<float>(cnt) / 2.0f;
    f[52] = (cnt >= reg_cap) ? 1.0f : 0.0f;
    f[53] = 1.0f;                   // Courtier allowed
    f[54] = (o == 0) ? 1.0f : 0.0f; // Gardener allowed
    f[55] = (o == 1) ? 1.0f : 0.0f; // Warrior allowed
    f[56] = self_plan.space_selected[at(sp)] ? 1.0f : 0.0f;
    f[57] = static_cast<float>(base_val) / 6.0f;
    // Layer 1 independent facts
    const bool open = (cnt < reg_cap);
    f[62] = (open && has_affordable_any_bridge_die(base_val, static_cast<int>(self_ps.coins)))
                ? 1.0f
                : 0.0f;
    f[63] = (open && has_affordable_any_bridge_die(
                         base_val, static_cast<int>(self_ps.coins) + static_cast<int>(self_ps.seals)))
                ? 1.0f
                : 0.0f;
    // Layer 2 unified in_budget_plan
    f[64] = self_plan.space_selected[at(sp)] ? 1.0f : 0.0f;
  }

  {
    float* f = push_token(kEntWell, kAnchorWell, kTypeYardAndBoardSpace,
                          0, 0, 0, 0, 0);
    f[2] = 1.0f;
    f[58] = static_cast<float>(st.well_dice_count) / 15.0f;
    f[59] = 1.0f;  // +1 Seal
    f[56] = self_plan.space_selected[at(kSpaceWell)] ? 1.0f : 0.0f;
    f[57] = 1.0f / 6.0f;
    for (int t = 0; t < kNumWellDieTileSlots; ++t) {
      const int tid = st.die_tile_ids[at(13 + t)];
      if (tid >= 1 && tid <= kNumDieTiles) {
        add_effect_atom(f + 11 + t * kEffectVecDim, die_tile(tid).back_reward);
      }
    }
    // Layer 1 independent facts
    const bool open = (st.well_dice_count < kMaxWellDice);
    f[62] = (open && has_affordable_any_bridge_die(1, static_cast<int>(self_ps.coins))) ? 1.0f
                                                                                        : 0.0f;
    f[63] = (open && has_affordable_any_bridge_die(
                         1, static_cast<int>(self_ps.coins) + static_cast<int>(self_ps.seals)))
                ? 1.0f
                : 0.0f;
    // Layer 2 unified in_budget_plan
    f[64] = self_plan.space_selected[at(kSpaceWell)] ? 1.0f : 0.0f;
  }

  // ---- 7. PersonalDomainRow Tokens (3 * N) ----
  const auto& pd_rows = personal_domain_rows();
  for (int rp = 0; rp < n; ++rp) {
    const int ap = rel_to_abs(rp);
    const auto& ps = st.players[at(ap)];
    for (int row = 0; row < kNumColors; ++row) {
      const int anchor = (rp == 0) ? (kAnchorSelfDomainBase + row) : 0;
      float* f = push_token(0, anchor, kTypePersonalDomainRow,
                            kRelClanBase + row,
                            kRelDieColorBase + row,
                            kRelPlayerBase + rp,
                            0, 0);
      f[rp] = 1.0f;
      f[4 + row] = 1.0f;
      f[7] = 1.0f;  // printed base val 6/6
      const int sup = (row == 0) ? ps.courtiers_supply
                                 : (row == 1 ? ps.gardeners_supply : ps.warriors_supply);
      const int deployed = kMaxClanSupply - sup;
      f[8] = static_cast<float>(deployed) / 5.0f;
      const std::int8_t enc_d = ps.domain_dice[at(row)];
      f[9] = (enc_d != kEmptyDie) ? 1.0f : 0.0f;
      f[10] = (enc_d != kEmptyDie) ? (static_cast<float>(decode_die_val(enc_d)) / 6.0f) : 0.0f;
      f[11] = static_cast<float>(ps.domain_row_used_die[at(row)]);
      f[12] = static_cast<float>(ps.domain_row_used_bonus[at(row)]);
      f[13] = (rp == 0 && self_plan.space_selected[at(kSpaceDomainRed + row)]) ? 1.0f : 0.0f;

      const auto& rd = pd_rows[at(row)];
      add_effect_atom(f + 14, rd.permanent_output);
      for (int c = 0; c < deployed; ++c) {
        add_effect_atom(f + 14, rd.slot_outputs[at(c)]);
      }
      if (deployed < kMaxClanSupply) {
        add_effect_atom(f + 33, rd.slot_outputs[at(deployed)]);
      }
      f[52] = (rp == 0) ? 1.0f : 0.0f;
      // Layer 1 independent facts: can place a die on this domain row (empty row + affordable bridge die)
      bool dom_coin_ok = false;
      bool dom_liq_ok = false;
      if (enc_d == kEmptyDie && ps.domain_row_used_die[at(row)] == 0) {
        const int b_cnt = st.bridge_count[at(row)];
        const bool single_right = ((st.bridge_single_right_mask >> row) & 1u) != 0;
        for (int er = 0; er < 2; ++er) {
          if (b_cnt <= 0 || (b_cnt == 1 && ((er != 0) != single_right))) continue;
          const int idx = (er == 0) ? 0 : (b_cnt - 1);
          const int val = static_cast<int>(st.bridge_dice[at(row)][at(idx)]);
          if (static_cast<int>(ps.coins) + val - 6 >= 0) dom_coin_ok = true;
          if (static_cast<int>(ps.coins) + static_cast<int>(ps.seals) + val - 6 >= 0) {
            dom_liq_ok = true;
          }
        }
      }
      f[53] = dom_coin_ok ? 1.0f : 0.0f;
      f[54] = dom_liq_ok ? 1.0f : 0.0f;
    }
  }

  // ---- 8. PersonalActionAndDraftPair Tokens ----
  for (int rp = 0; rp < n; ++rp) {
    const int ap = rel_to_abs(rp);
    const auto& ps = st.players[at(ap)];
    int c_rel = 0;
    if (ps.action_card_kind == ActionCardKind::kStartingAction &&
        ps.action_card_id >= 1 && ps.action_card_id <= 3) {
      c_rel = clan_rel_id(starting_action_card(ps.action_card_id).clan);
    } else if (ps.action_card_kind == ActionCardKind::kSteward &&
               ps.action_card_id >= 1 && ps.action_card_id <= kNumStewardCards) {
      c_rel = clan_rel_id(steward_card(ps.action_card_id).dark_clan);
    } else if (ps.action_card_kind == ActionCardKind::kDiplomat &&
               ps.action_card_id >= 1 && ps.action_card_id <= kNumDiplomatCards) {
      c_rel = clan_rel_id(diplomat_card(ps.action_card_id).dark_clan);
    }

    float* f = push_token(0, 0, kTypePersonalActionAndDraftPair,
                          0, kRelPlayerBase + rp, c_rel, 0, 0);
    f[0] = 1.0f;
    f[4 + rp] = 1.0f;
    const int kind_i = static_cast<int>(ps.action_card_kind);
    if (kind_i >= 0 && kind_i < 4) f[8 + kind_i] = 1.0f;

    if (ps.action_card_kind == ActionCardKind::kStartingAction &&
        ps.action_card_id >= 1 && ps.action_card_id <= 3) {
      const auto& sac = starting_action_card(ps.action_card_id);
      f[12 + static_cast<int>(sac.back_lantern)] = 1.0f;
      add_effect_atom(f + 19 + 2, sac.front_action);
    } else if (ps.action_card_kind == ActionCardKind::kSteward &&
               ps.action_card_id >= 1 && ps.action_card_id <= kNumStewardCards) {
      const auto& sc = steward_card(ps.action_card_id);
      f[12 + static_cast<int>(sc.back_lantern)] = 1.0f;
      for (int b = 0; b < 3; ++b) {
        encode_action_block(f + 19 + b * kBlockVecDim, sc.rows[at(b)]);
      }
    } else if (ps.action_card_kind == ActionCardKind::kDiplomat &&
               ps.action_card_id >= 1 && ps.action_card_id <= kNumDiplomatCards) {
      const auto& dc = diplomat_card(ps.action_card_id);
      f[12 + static_cast<int>(dc.back_lantern)] = 1.0f;
      for (int b = 0; b < 2; ++b) {
        encode_action_block(f + 19 + b * kBlockVecDim, dc.blocks[at(b)]);
      }
      for (int r = 0; r < kNumColors; ++r) {
        f[61 + r] = static_cast<float>(dc.domain_row_to_block[at(r)]);
      }
    }
  }

  if (st.phase == Phase::kPhaseDraft) {
    const int n_pairs = draft_pair_count(n);
    bool self_already_drafted = false;
    int best_draft_k = -1;
    float best_draft_score = -1.0f;
    int best_draft_res_id = -1;
    int best_draft_act_id = -1;
    for (int k = 0; k < n_pairs; ++k) {
      if (st.draft_pairs[at(k)].taken_by == obs) {
        self_already_drafted = true;
        break;
      }
    }
    if (!self_already_drafted && self_plan.t_rem > 0) {
      for (int k = 0; k < n_pairs; ++k) {
        const auto& dp = st.draft_pairs[at(k)];
        if (dp.taken_by != -1) continue;
        const float sc = draft_pair_heuristic(dp);
        const int rid = static_cast<int>(dp.res_card_id);
        const int aid = static_cast<int>(dp.act_card_id);
        const bool better =
            (sc > best_draft_score + 1e-5f) ||
            (std::abs(sc - best_draft_score) <= 1e-5f &&
             (rid > best_draft_res_id || (rid == best_draft_res_id && aid > best_draft_act_id)));
        if (better) {
          best_draft_score = sc;
          best_draft_k = k;
          best_draft_res_id = rid;
          best_draft_act_id = aid;
        }
      }
    }

    for (int k = 0; k < n_pairs; ++k) {
      const auto& dp = st.draft_pairs[at(k)];
      int c_rel = 0;
      if (dp.act_card_id >= 1 && dp.act_card_id <= 3) {
        c_rel = clan_rel_id(starting_action_card(dp.act_card_id).clan);
      }
      int l0 = kRelPlayerBase + 0;
      if (dp.taken_by >= 0 && dp.taken_by < n) {
        l0 = kRelPlayerBase + abs_to_rel(dp.taken_by);
      }
      float* f = push_token(0, kAnchorDraftPairBase + k,
                            kTypePersonalActionAndDraftPair,
                            0, l0, c_rel, 0, 0);
      f[1] = 1.0f;
      f[2] = (dp.taken_by != -1) ? 1.0f : 0.0f;
      f[3] = static_cast<float>(k) / 5.0f;
      if (dp.taken_by >= 0 && dp.taken_by < n) {
        f[4 + abs_to_rel(dp.taken_by)] = 1.0f;
      }
      if (dp.act_card_id >= 1 && dp.act_card_id <= 3) {
        const auto& sac = starting_action_card(dp.act_card_id);
        f[8 + 1] = 1.0f;
        f[12 + static_cast<int>(sac.back_lantern)] = 1.0f;
        add_effect_atom(f + 19 + 2, sac.front_action);
      }
      if (dp.res_card_id >= 1 && dp.res_card_id <= kNumStartingResourceCards) {
        const auto& src = starting_resource_card(dp.res_card_id);
        for (const auto& ga : src.front_gains) {
          add_effect_atom(f + 40, ga);
        }
        f[59 + static_cast<int>(src.back_lantern)] = 1.0f;
        if (src.decree_id >= 1 && src.decree_id <= 3) {
          f[66 + (src.decree_id - 1)] = 1.0f;
          f[69] = 1.0f;
        }
      }
      // Layer 1 independent facts
      f[70] = (dp.taken_by == -1) ? 1.0f : 0.0f;
      f[83] = (dp.taken_by == -1) ? (draft_pair_heuristic(dp) / 6.0f) : 0.0f;
      // Layer 2 in_budget_plan & Layer 3 planned yield
      f[82] = (k == best_draft_k) ? 1.0f : 0.0f;
      f[71] = (k == best_draft_k) ? (best_draft_score / 6.0f) : 0.0f;
    }
  }
}

}  // namespace board_ai::thewhitecastle
