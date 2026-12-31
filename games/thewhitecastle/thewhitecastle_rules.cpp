#include "thewhitecastle_rules.h"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../../engine/core/rng_salt.h"

namespace board_ai::thewhitecastle {

int matching_room_row_mask(const TheWhiteCastleState& st,
                           CastleRoomId room,
                           DieColor die_color) noexcept {
  if (die_color < kColorRed || die_color > kColorWhite) return 0;
  const auto& slots = die_tile_slots();
  int mask = 0;
  for (int s = 0; s < kNumCastleDieSlots; ++s) {
    const auto& sd = slots[static_cast<std::size_t>(s)];
    if (sd.room != room || sd.card_row < 0) continue;
    const int tid = st.die_tile_ids[static_cast<std::size_t>(s)];
    if (tid >= 1 && tid <= kNumDieTiles &&
        die_tile(tid).front_color == die_color) {
      mask |= (1 << sd.card_row);
    }
  }
  return mask;
}

bool can_place_die_on_space(const TheWhiteCastleState& st,
                            int player,
                            int bridge,
                            bool from_right,
                            int space,
                            int* out_coin_delta) noexcept {
  if (player < 0 || player >= st.num_players()) return false;
  if (bridge < 0 || bridge >= kNumBridges) return false;
  if (space < 0 || space >= kNumActionSpaces) return false;

  const auto bu = static_cast<std::size_t>(bridge);
  const int b_cnt = st.bridge_count[bu];
  if (b_cnt <= 0) return false;
  if (b_cnt == 1) {
    const bool single_is_right = ((st.bridge_single_right_mask >> bridge) & 1u) != 0;
    if (from_right != single_is_right) return false;
  }

  const int die_val = from_right
                          ? st.bridge_dice[bu][static_cast<std::size_t>(b_cnt - 1)]
                          : st.bridge_dice[bu][0];
  const auto die_color = static_cast<DieColor>(bridge);
  const auto& ps = st.players[static_cast<std::size_t>(player)];

  if (space < kNumMainBoardRegularSpaces) {
    const int cap = regular_space_die_cap(st.num_players());
    if (st.action_space_count[static_cast<std::size_t>(space)] >= cap) {
      return false;
    }
    if (space <= kSpaceSteward2) {
      const auto room = static_cast<CastleRoomId>(kRoomSteward0 + space);
      if (matching_room_row_mask(st, room, die_color) == 0) return false;
    } else if (space <= kSpaceDiplomat1) {
      const auto room =
          static_cast<CastleRoomId>(kRoomDiplomat0 + (space - kSpaceDiplomat0));
      if (matching_room_row_mask(st, room, die_color) == 0) return false;
    }
  } else if (space == kSpaceWell) {
    if (st.well_dice_count >= kMaxWellDice) return false;
  } else {
    const int row = space - kSpaceDomainRed;
    if (row < 0 || row >= kNumColors) return false;
    if (static_cast<int>(die_color) != row) return false;
    const auto ru = static_cast<std::size_t>(row);
    if (ps.domain_dice[ru] != kEmptyDie) return false;
    if (ps.domain_row_used_die[ru] != 0) return false;
  }

  const int base_val = kActionSpaceBaseValues[static_cast<std::size_t>(space)];
  const int coin_delta = die_val - base_val;
  if (static_cast<int>(ps.coins) + coin_delta < 0) return false;
  if (out_coin_delta != nullptr) *out_coin_delta = coin_delta;
  return true;
}

namespace {

// Courtier mode_flags bits: bit0 = Audience used, bit1 = Climbing used
constexpr int kCourtierFlagAudienceDone = 1;
constexpr int kCourtierFlagClimbDone = 2;

void grant_food(PlayerState& ps, int amt) noexcept {
  ps.food = static_cast<std::int8_t>(
      std::clamp(static_cast<int>(ps.food) + amt, 0, kMaxBasicResource));
}
void grant_iron(PlayerState& ps, int amt) noexcept {
  ps.iron = static_cast<std::int8_t>(
      std::clamp(static_cast<int>(ps.iron) + amt, 0, kMaxBasicResource));
}
void grant_pearl(PlayerState& ps, int amt) noexcept {
  ps.pearl = static_cast<std::int8_t>(
      std::clamp(static_cast<int>(ps.pearl) + amt, 0, kMaxBasicResource));
}
void grant_seals(PlayerState& ps, int amt) noexcept {
  ps.seals = static_cast<std::int8_t>(
      std::clamp(static_cast<int>(ps.seals) + amt, 0, kMaxSeals));
}
void grant_coins(PlayerState& ps, int amt) noexcept {
  ps.coins = static_cast<std::int16_t>(
      std::max(0, static_cast<int>(ps.coins) + amt));
}

bool can_gain_any_basic_resource(const PlayerState& ps) noexcept {
  return ps.food < kMaxBasicResource || ps.iron < kMaxBasicResource ||
         ps.pearl < kMaxBasicResource;
}

bool can_do_seal_exchange(const PlayerState& ps, int act) noexcept {
  switch (act) {
    case kActSealToCoin:
      return ps.seals >= 1;
    case kActSealsToFood:
      return ps.seals >= 2 && ps.food < kMaxBasicResource;
    case kActSealsToIron:
      return ps.seals >= 2 && ps.iron < kMaxBasicResource;
    case kActSealsToPearl:
      return ps.seals >= 2 && ps.pearl < kMaxBasicResource;
    default:
      return false;
  }
}

bool has_any_seal_exchange(const PlayerState& ps) noexcept {
  return can_do_seal_exchange(ps, kActSealToCoin) ||
         can_do_seal_exchange(ps, kActSealsToFood) ||
         can_do_seal_exchange(ps, kActSealsToIron) ||
         can_do_seal_exchange(ps, kActSealsToPearl);
}

void append_seal_exchange_actions(const PlayerState& ps,
                                  std::vector<ActionId>& acts) {
  for (int act = kActSealToCoin; act <= kActSealsToPearl; ++act) {
    if (can_do_seal_exchange(ps, act)) acts.push_back(act);
  }
}

constexpr bool is_inline_seal_exchange_frame(PendingKind pk) noexcept {
  switch (pk) {
    case PendingKind::kPendMainPlaceDie:
    case PendingKind::kPendChooseMatchingRow:
    case PendingKind::kPendChooseClanAction:
    case PendingKind::kPendActCourtier:
    case PendingKind::kPendChooseLightBlock:
    case PendingKind::kPendChooseDaimyoSlot:
    case PendingKind::kPendActWarrior:
    case PendingKind::kPendChooseYardTileOrder:
    case PendingKind::kPendActGardener:
    case PendingKind::kPendOptPlantGarden:
    case PendingKind::kPendBonusPersonalDomain:
    case PendingKind::kPendChooseCastleDieTile:
    case PendingKind::kPendChooseAnyLightBlock:
    case PendingKind::kPendEorChooseGarden:
      return true;
    default:
      return false;
  }
}

constexpr int popcount6(int mask) noexcept {
  int cnt = 0;
  for (int i = 0; i < kNumGardenSlots; ++i) {
    if ((mask & (1 << i)) != 0) ++cnt;
  }
  return cnt;
}

bool any_light_block_slot_valid(const TheWhiteCastleState& st, int c) noexcept {
  if (c < 0 || c >= kActChooseAnyLightBlockCount) return false;
  if (c < 6) {
    const int cid = st.steward_slots[static_cast<std::size_t>(c / 2)];
    return cid >= 1 && cid <= kNumStewardCards;
  }
  const int cid = st.diplomat_slots[static_cast<std::size_t>(c - 6)];
  return cid >= 1 && cid <= kNumDiplomatCards;
}

bool castle_die_tile_slot_target(const TheWhiteCastleState& st, int slot_idx,
                                 DieColor filt, ActionCardKind& out_kind,
                                 int& out_cid, int& out_row) noexcept {
  if (slot_idx < 0 || slot_idx >= kNumCastleDieSlots) return false;
  const int tid = st.die_tile_ids[static_cast<std::size_t>(slot_idx)];
  if (tid < 1 || tid > kNumDieTiles ||
      (filt != kColorAny && die_tile(tid).front_color != filt)) {
    return false;
  }
  const auto& slot = die_tile_slots()[static_cast<std::size_t>(slot_idx)];
  if (slot.room >= kRoomSteward0 && slot.room <= kRoomSteward2) {
    const int cid = st.steward_slots[static_cast<std::size_t>(slot.room - kRoomSteward0)];
    if (cid < 1 || cid > kNumStewardCards || slot.card_row < 0 || slot.card_row >= 3) return false;
    out_kind = ActionCardKind::kSteward;
    out_cid = cid;
    out_row = slot.card_row;
    return true;
  }
  if (slot.room == kRoomDiplomat0 || slot.room == kRoomDiplomat1) {
    const int cid = st.diplomat_slots[static_cast<std::size_t>(slot.room - kRoomDiplomat0)];
    if (cid < 1 || cid > kNumDiplomatCards || slot.card_row < 0 || slot.card_row >= 2) return false;
    out_kind = ActionCardKind::kDiplomat;
    out_cid = cid;
    out_row = slot.card_row;
    return true;
  }
  return false;
}

bool is_courtier_move_legal(const TheWhiteCastleState& st, int player,
                            int move_idx, int mode_flags) noexcept {
  if (move_idx < 0 || move_idx >= kNumCourtierMoves) return false;
  const auto pu = static_cast<std::size_t>(player);
  const auto& ps = st.players[pu];
  const auto& mv = courtier_moves()[static_cast<std::size_t>(move_idx)];
  if (move_idx == 0) {
    if ((mode_flags & kCourtierFlagAudienceDone) != 0) return false;
    return ps.courtiers_supply > 0 && ps.coins >= mv.coin_cost;
  }
  if ((mode_flags & kCourtierFlagClimbDone) != 0) return false;
  const int from_r = static_cast<int>(mv.from_room);
  if (from_r < 0 || from_r >= kNumCastleRooms) return false;
  return st.courtiers_in_room[static_cast<std::size_t>(from_r)][pu] > 0 &&
         ps.pearl >= mv.pearl_cost;
}

bool is_warrior_yard_legal(const TheWhiteCastleState& st, int player,
                           int yard_idx) noexcept {
  if (yard_idx < 0 || yard_idx >= kNumTrainingYards) return false;
  const auto& ps = st.players[static_cast<std::size_t>(player)];
  if (ps.warriors_supply <= 0) return false;
  return ps.iron >= training_yards()[static_cast<std::size_t>(yard_idx)].iron_cost;
}

bool is_gardener_slot_legal(const TheWhiteCastleState& st, int player,
                            int g_slot) noexcept {
  if (g_slot < 0 || g_slot >= kNumGardenSlots) return false;
  const auto& ps = st.players[static_cast<std::size_t>(player)];
  if (ps.gardeners_supply <= 0) return false;
  const auto gu = static_cast<std::size_t>(g_slot);
  if ((st.garden_occupants[gu] & static_cast<std::uint8_t>(1u << player)) != 0) {
    return false;
  }
  const int cid = st.garden_card_ids[gu];
  if (cid < 1 || cid > kNumGardenCards) return false;
  return ps.food >= garden_card(cid).food_cost;
}

bool has_legal_clan_move(const TheWhiteCastleState& st, int player,
                         ClanKind clan) noexcept {
  if (clan == kClanCourtier) {
    for (int m = 0; m < kNumCourtierMoves; ++m) {
      if (is_courtier_move_legal(st, player, m, 0)) return true;
    }
    return false;
  }
  if (clan == kClanWarrior) {
    for (int y = 0; y < kNumTrainingYards; ++y) {
      if (is_warrior_yard_legal(st, player, y)) return true;
    }
    return false;
  }
  if (clan == kClanGardener) {
    for (int g = 0; g < kNumGardenSlots; ++g) {
      if (is_gardener_slot_legal(st, player, g)) return true;
    }
    return false;
  }
  return false;
}
int diplomat_block_for_domain_row(const DiplomatCardDef& dc,
                                  int domain_row) noexcept {
  if (domain_row < 0 || domain_row >= kNumColors) return 0;
  return dc.domain_row_to_block[static_cast<std::size_t>(domain_row)];
}

bool seals_can_unlock_option(const TheWhiteCastleState& st,
                             const PendingFrame& pf) noexcept {
  const int p = pf.player;
  const auto pu = static_cast<std::size_t>(p);
  const auto& ps = st.players[pu];
  if (!has_any_seal_exchange(ps)) return false;
  const int bonus_res = ps.seals / 2;
  const int bonus_coins = ps.seals;

  switch (static_cast<PendingKind>(pf.kind)) {
    case PendingKind::kPendActCourtier: {
      const int flags = pf.params[0];
      if ((flags & kCourtierFlagAudienceDone) == 0 && ps.courtiers_supply > 0 &&
          ps.coins < 2 && ps.coins + bonus_coins >= 2) {
        return true;
      }
      if ((flags & kCourtierFlagClimbDone) == 0 && bonus_res > 0 &&
          ps.pearl < kMaxBasicResource) {
        const int max_p = std::min(kMaxBasicResource, ps.pearl + bonus_res);
        for (int m = 1; m < kNumCourtierMoves; ++m) {
          const auto& mv = courtier_moves()[static_cast<std::size_t>(m)];
          if (st.courtiers_in_room[static_cast<std::size_t>(mv.from_room)][pu] > 0 &&
              ps.pearl < mv.pearl_cost && max_p >= mv.pearl_cost) {
            return true;
          }
        }
      }
      return false;
    }
    case PendingKind::kPendActWarrior: {
      if (ps.warriors_supply <= 0 || bonus_res <= 0 || ps.iron >= kMaxBasicResource) {
        return false;
      }
      const int max_i = std::min(kMaxBasicResource, ps.iron + bonus_res);
      for (const auto& yd : training_yards()) {
        if (ps.iron < yd.iron_cost && max_i >= yd.iron_cost) return true;
      }
      return false;
    }
    case PendingKind::kPendActGardener: {
      if (ps.gardeners_supply <= 0 || bonus_res <= 0 || ps.food >= kMaxBasicResource) {
        return false;
      }
      const int max_f = std::min(kMaxBasicResource, ps.food + bonus_res);
      for (int g = 0; g < kNumGardenSlots; ++g) {
        const auto gu = static_cast<std::size_t>(g);
        if ((st.garden_occupants[gu] & static_cast<std::uint8_t>(1u << p)) != 0) continue;
        const int cost = garden_card(st.garden_card_ids[gu]).food_cost;
        if (ps.food < cost && max_f >= cost) return true;
      }
      return false;
    }
    case PendingKind::kPendOptPlantGarden: {
      const int g = pf.params[0];
      if (g < 0 || g >= kNumGardenSlots) return false;
      const int cost = garden_card(st.garden_card_ids[static_cast<std::size_t>(g)])
                           .trigger_coin_cost;
      return ps.coins < cost && ps.coins + bonus_coins >= cost;
    }
    default:
      return false;
  }
}

void step_passage_of_time(TheWhiteCastleState& st, int player, int steps) {
  if (steps <= 0 || player < 0 || player >= st.num_players()) return;
  auto& ps = st.players[static_cast<std::size_t>(player)];
  int cur = ps.passage_pos;
  int rem = steps;
  while (rem > 0 && cur < kMaxPassagePos) {
    const int next_p = cur + 1;
    const int cost = passage_track()[static_cast<std::size_t>(next_p)].entry_seal_cost;
    if (cost > 0) {
      if (cur != ps.passage_pos) st.advance_passage_of_time(player, cur);
      if (ps.seals < cost) return;
      st.push_pending(PendingKind::kPendPassageCheckpoint, player, rem, next_p, cost);
      return;
    }
    cur = next_p;
    --rem;
  }
  if (cur != ps.passage_pos) st.advance_passage_of_time(player, cur);
}

bool is_immediate_scalar_effect(EffectKind k) noexcept {
  return k == EffectKind::kNone || k == EffectKind::kFood ||
         k == EffectKind::kIron || k == EffectKind::kPearl ||
         k == EffectKind::kCoin || k == EffectKind::kSeal ||
         k == EffectKind::kVp;
}

void apply_immediate_scalar_effect(PlayerState& ps, EffectAtom atom) noexcept {
  if (atom.amount <= 0) return;
  switch (atom.kind) {
    case EffectKind::kFood:  grant_food(ps, atom.amount); break;
    case EffectKind::kIron:  grant_iron(ps, atom.amount); break;
    case EffectKind::kPearl: grant_pearl(ps, atom.amount); break;
    case EffectKind::kCoin:  grant_coins(ps, atom.amount); break;
    case EffectKind::kSeal:  grant_seals(ps, atom.amount); break;
    case EffectKind::kVp:
      ps.vp_during_game = static_cast<std::int16_t>(ps.vp_during_game + atom.amount);
      break;
    default:
      break;
  }
}

void push_effect_atom(TheWhiteCastleState& st, int player, EffectAtom atom) {
  if (atom.kind == EffectKind::kNone || atom.amount <= 0) return;
  auto& ps = st.players[static_cast<std::size_t>(player)];
  if (is_immediate_scalar_effect(atom.kind)) {
    apply_immediate_scalar_effect(ps, atom);
    return;
  }
  switch (atom.kind) {
    case EffectKind::kTime:
      st.push_pending(PendingKind::kPendPassageCheckpoint, player, atom.amount, 0, 0);
      return;
    case EffectKind::kAnyResource:
      if (can_gain_any_basic_resource(ps)) {
        st.push_pending(PendingKind::kPendGainAnyResource, player, atom.amount);
      }
      return;
    case EffectKind::kLantern:
      for (int i = 0; i < atom.amount; ++i) {
        st.push_pending(PendingKind::kPendTriggerLanterns, player);
      }
      return;
    case EffectKind::kWell:
      for (int i = 0; i < atom.amount; ++i) {
        st.push_pending(PendingKind::kPendResolveWellTile, player, 14, 0);
        st.push_pending(PendingKind::kPendResolveWellTile, player, 13, 1);
      }
      return;
    case EffectKind::kCourtier:
      st.push_pending(PendingKind::kPendActCourtier, player, 0);
      return;
    case EffectKind::kGardener:
      st.push_pending(PendingKind::kPendActGardener, player);
      return;
    case EffectKind::kWarrior:
      st.push_pending(PendingKind::kPendActWarrior, player);
      return;
    case EffectKind::kPersonalDomain:
      st.push_pending(PendingKind::kPendBonusPersonalDomain, player);
      return;
    case EffectKind::kCastleDieTileRed:
      st.push_pending(PendingKind::kPendChooseCastleDieTile, player, kColorRed);
      return;
    case EffectKind::kCastleDieTileBlack:
      st.push_pending(PendingKind::kPendChooseCastleDieTile, player, kColorBlack);
      return;
    case EffectKind::kCastleDieTileWhite:
      st.push_pending(PendingKind::kPendChooseCastleDieTile, player, kColorWhite);
      return;
    case EffectKind::kCastleDieTileAny:
      st.push_pending(PendingKind::kPendChooseCastleDieTile, player, kColorAny);
      return;
    case EffectKind::kAnyLightBlock:
      st.push_pending(PendingKind::kPendChooseAnyLightBlock, player);
      return;
    default:
      return;
  }
}

void execute_card_block(TheWhiteCastleState& st, int player,
                        const CardActionBlock& blk) {
  auto& ps = st.players[static_cast<std::size_t>(player)];
  if (blk.is_dark && blk.seal_cost > 0) {
    if (ps.seals < blk.seal_cost) return;
    st.push_pending(PendingKind::kPendConfirmSealAction, player,
                    static_cast<int>(blk.effects[0].kind),
                    blk.effects[0].amount, blk.seal_cost);
    return;
  }
  for (const auto& ef : blk.effects) {
    if (is_immediate_scalar_effect(ef.kind)) apply_immediate_scalar_effect(ps, ef);
  }
  for (int i = static_cast<int>(blk.effects.size()) - 1; i >= 0; --i) {
    const auto& ef = blk.effects[static_cast<std::size_t>(i)];
    if (!is_immediate_scalar_effect(ef.kind)) push_effect_atom(st, player, ef);
  }
}

void activate_personal_domain_row(TheWhiteCastleState& st, int player, int row) {
  if (row < 0 || row >= kNumColors) return;
  auto& ps = st.players[static_cast<std::size_t>(player)];
  const auto& rdef = personal_domain_rows()[static_cast<std::size_t>(row)];
  const int supply = (row == 0) ? ps.courtiers_supply
                                : ((row == 1) ? ps.gardeners_supply : ps.warriors_supply);
  const int deployed = std::clamp(kMaxClanSupply - supply, 0, kMaxClanSupply);

  apply_immediate_scalar_effect(ps, rdef.permanent_output);
  int lantern_cnt = 0;
  for (int i = 0; i < deployed; ++i) {
    const EffectAtom ef = rdef.slot_outputs[static_cast<std::size_t>(i)];
    if (ef.kind == EffectKind::kLantern) {
      lantern_cnt += ef.amount;
    } else if (is_immediate_scalar_effect(ef.kind)) {
      apply_immediate_scalar_effect(ps, ef);
    }
  }

  // LIFO: push Action Card end-of-row block first, then exposed Lantern(s) on top.
  if (ps.action_card_kind != ActionCardKind::kNone && ps.action_card_id > 0) {
    int blk_idx = 0;
    if (ps.action_card_kind == ActionCardKind::kSteward) {
      blk_idx = row;
    } else if (ps.action_card_kind == ActionCardKind::kDiplomat) {
      blk_idx = diplomat_block_for_domain_row(diplomat_card(ps.action_card_id), row);
    }
    st.push_pending(PendingKind::kPendResolveCardBlock, player,
                    static_cast<int>(ps.action_card_kind), ps.action_card_id, blk_idx);
  }
  for (int i = 0; i < lantern_cnt; ++i) {
    st.push_pending(PendingKind::kPendTriggerLanterns, player);
  }
}

bool clan_playable_or_unlockable(const TheWhiteCastleState& st, int player,
                                 ClanKind clan) noexcept {
  if (has_legal_clan_move(st, player, clan)) return true;
  PendingFrame dummy{};
  dummy.player = static_cast<std::int8_t>(player);
  if (clan == kClanCourtier) dummy.kind = static_cast<std::int8_t>(PendingKind::kPendActCourtier);
  else if (clan == kClanWarrior) dummy.kind = static_cast<std::int8_t>(PendingKind::kPendActWarrior);
  else if (clan == kClanGardener) dummy.kind = static_cast<std::int8_t>(PendingKind::kPendActGardener);
  else return false;
  return seals_can_unlock_option(st, dummy);
}

void trigger_garden_card(TheWhiteCastleState& st, int player, int g_slot) {
  if (g_slot < 0 || g_slot >= kNumGardenSlots) return;
  const int cid = st.garden_card_ids[static_cast<std::size_t>(g_slot)];
  if (cid < 1 || cid > kNumGardenCards) return;
  const auto& gc = garden_card(cid);
  if (gc.kind == GardenKind::kRock) {
    push_effect_atom(st, player, gc.effect);
  } else {
    st.push_pending(PendingKind::kPendOptPlantGarden, player, g_slot, 0, 0);
  }
}

void enter_castle_room(TheWhiteCastleState& st, int player,
                       CastleRoomId to_room) {
  auto& ps = st.players[static_cast<std::size_t>(player)];
  if (to_room >= kRoomSteward0 && to_room <= kRoomSteward2) {
    const auto su = static_cast<std::size_t>(to_room - kRoomSteward0);
    const int room_cid = st.steward_slots[su];
    if (room_cid < 1 || room_cid > kNumStewardCards) return;
    const auto& sc = steward_card(room_cid);
    int light_mask = 0;
    for (int r = 0; r < 3; ++r) {
      if (!sc.rows[static_cast<std::size_t>(r)].is_dark) light_mask |= (1 << r);
    }
    // Official rule & BGA: only claim & replace the room card if deck is non-empty;
    // defer revealing the replacement card until after the light block (and its chain) resolves.
    if (st.steward_deck_len > 0) {
      if (ps.action_card_kind != ActionCardKind::kNone && ps.action_card_id > 0) {
        st.add_known_lantern_card(player, ps.action_card_kind, ps.action_card_id);
      }
      ps.action_card_kind = ActionCardKind::kSteward;
      ps.action_card_id = static_cast<std::int8_t>(room_cid);
      st.steward_slots[su] = 0;
      st.push_pending(PendingKind::kPendRefillCastleRoom, player, static_cast<int>(to_room));
    }
    st.push_pending(PendingKind::kPendChooseLightBlock, player,
                    static_cast<int>(ActionCardKind::kSteward), room_cid, light_mask);
    return;
  }
  if (to_room == kRoomDiplomat0 || to_room == kRoomDiplomat1) {
    const auto du = static_cast<std::size_t>(to_room - kRoomDiplomat0);
    const int room_cid = st.diplomat_slots[du];
    if (room_cid < 1 || room_cid > kNumDiplomatCards) return;
    const auto& dc = diplomat_card(room_cid);
    const int light_blk = (dc.dark_row == 0) ? 1 : 0;
    if (st.diplomat_deck_len > 0) {
      if (ps.action_card_kind != ActionCardKind::kNone && ps.action_card_id > 0) {
        st.add_known_lantern_card(player, ps.action_card_kind, ps.action_card_id);
      }
      ps.action_card_kind = ActionCardKind::kDiplomat;
      ps.action_card_id = static_cast<std::int8_t>(room_cid);
      st.diplomat_slots[du] = 0;
      st.push_pending(PendingKind::kPendRefillCastleRoom, player, static_cast<int>(to_room));
    }
    st.push_pending(PendingKind::kPendResolveCardBlock, player,
                    static_cast<int>(ActionCardKind::kDiplomat), room_cid, light_blk);
    return;
  }
  if (to_room == kRoomDaimyo) {
    bool has_empty = false;
    for (int s = 0; s < 3; ++s) {
      if (st.daimyo_slot_owner[static_cast<std::size_t>(s)] < 0) has_empty = true;
    }
    if (has_empty) st.push_pending(PendingKind::kPendChooseDaimyoSlot, player);
    st.push_pending(PendingKind::kPendTriggerLanterns, player);
  }
}

void clear_placed_dice_for_new_round(TheWhiteCastleState& st) noexcept {
  for (auto& sp : st.action_space_dice) sp.fill(kEmptyDie);
  st.action_space_count.fill(0);
  st.well_dice.fill(kEmptyDie);
  st.well_dice_count = 0;
  for (int p = 0; p < st.num_players(); ++p) {
    st.players[static_cast<std::size_t>(p)].domain_dice.fill(kEmptyDie);
  }
}

bool enqueue_next_eor_player(TheWhiteCastleState& st) {
  const int n = st.num_players();
  while (st.eor_turn_idx < n) {
    const int p = st.turn_order[static_cast<std::size_t>(st.eor_turn_idx++)];
    if (p < 0 || p >= n) continue;
    const auto p_bit = static_cast<std::uint8_t>(1u << p);
    int mask = 0;
    int cnt = 0;
    int single_slot = -1;
    for (int g_slot = 0; g_slot < kNumGardenSlots; ++g_slot) {
      const int b = g_slot / 2;
      if (st.bridge_count[static_cast<std::size_t>(b)] <= 0) continue;
      if ((st.garden_occupants[static_cast<std::size_t>(g_slot)] & p_bit) != 0) {
        mask |= (1 << g_slot);
        single_slot = g_slot;
        ++cnt;
      }
    }
    if (cnt == 1) {
      const int cid = st.garden_card_ids[static_cast<std::size_t>(single_slot)];
      const auto& ps = st.players[static_cast<std::size_t>(p)];
      st.push_pending(PendingKind::kPendEndRoundGarden, p, single_slot, p);
      if (cid >= 1 && cid <= kNumGardenCards &&
          garden_card(cid).effect.kind == EffectKind::kSeal &&
          ps.seals >= 4) {
        st.push_pending(PendingKind::kPendTurnPreSeal, p, 0);
      }
      return true;
    }
    if (cnt >= 2) {
      st.push_pending(PendingKind::kPendEorChooseGarden, p, mask, 0, 0);
      return true;
    }
  }
  return false;
}
void begin_player_main_turn(TheWhiteCastleState& st, int player) {
  st.current_player_ = player;
  st.reset_turn_locks(player);
  st.push_pending(PendingKind::kPendMainPlaceDie, player);
}

void resolve_auto_pending(TheWhiteCastleState& st, std::mt19937_64* rng) {
  while (!st.terminal_) {
    if (st.has_pending()) {
      const PendingFrame pf = st.top_pending();
      const int p = pf.player;
      auto& ps = st.players[static_cast<std::size_t>(p)];
      st.current_player_ = p;

      switch (static_cast<PendingKind>(pf.kind)) {
        case PendingKind::kPendNone:
          st.pop_pending();
          continue;
        case PendingKind::kPendDraftPickPair:
        case PendingKind::kPendMainPlaceDie:
        case PendingKind::kPendChooseYardTileOrder:
          return;
        case PendingKind::kPendChooseAnyLightBlock: {
          bool any_valid = false;
          for (int c = 0; c < kActChooseAnyLightBlockCount; ++c) {
            if (any_light_block_slot_valid(st, c)) {
              any_valid = true;
              break;
            }
          }
          if (!any_valid) {
            st.pop_pending();
            continue;
          }
          return;
        }
        case PendingKind::kPendGainAnyResource:
          if (pf.params[0] <= 0 || !can_gain_any_basic_resource(ps)) {
            st.pop_pending();
            continue;
          }
          return;
        case PendingKind::kPendTurnPreSeal:
          if (!has_any_seal_exchange(ps)) {
            const bool is_pre_die = (pf.params[0] == 1);
            st.pop_pending();
            if (is_pre_die) {
              ps.seal_exchange_flags = static_cast<std::uint8_t>(
                  ps.seal_exchange_flags | kSealFlagDonePreDie);
              st.push_pending(PendingKind::kPendMainPlaceDie, p);
            }
            continue;
          }
          return;
        case PendingKind::kPendTriggerLanterns: {
          st.pop_pending();
          const auto& lc = ps.lantern_counts;
          grant_food(ps, lc[kLanternFood]);
          grant_iron(ps, lc[kLanternIron]);
          grant_pearl(ps, lc[kLanternPearl]);
          grant_coins(ps, lc[kLanternCoin]);
          grant_seals(ps, lc[kLanternSeal]);
          ps.vp_during_game = static_cast<std::int16_t>(
              ps.vp_during_game + lc[kLanternVp]);
          if (lc[kLanternTime] > 0) step_passage_of_time(st, p, lc[kLanternTime]);
          continue;
        }
        case PendingKind::kPendChooseMatchingRow: {
          const int mask = pf.params[1];
          if (mask == 0) {
            st.pop_pending();
            continue;
          }
          if ((mask & (mask - 1)) == 0) {
            st.pop_pending();
            int row = 0;
            while (((mask >> row) & 1) == 0) ++row;
            const auto room = static_cast<CastleRoomId>(pf.params[0]);
            if (room >= kRoomSteward0 && room <= kRoomSteward2) {
              const int cid = pf.params[2] > 0
                                  ? static_cast<int>(pf.params[2])
                                  : st.steward_slots[static_cast<std::size_t>(room - kRoomSteward0)];
              st.push_pending(PendingKind::kPendResolveCardBlock, p,
                              static_cast<int>(ActionCardKind::kSteward), cid, row);
            } else if (room == kRoomDiplomat0 || room == kRoomDiplomat1) {
              const int cid = pf.params[2] > 0
                                  ? static_cast<int>(pf.params[2])
                                  : st.diplomat_slots[static_cast<std::size_t>(room - kRoomDiplomat0)];
              st.push_pending(PendingKind::kPendResolveCardBlock, p,
                              static_cast<int>(ActionCardKind::kDiplomat), cid, row);
            }
            continue;
          }
          return;
        }
        case PendingKind::kPendResolveCardBlock: {
          st.pop_pending();
          const auto kind = static_cast<ActionCardKind>(pf.params[0]);
          const int cid = pf.params[1];
          const int blk = pf.params[2];
          if (kind == ActionCardKind::kStartingAction && cid >= 1 && cid <= kNumStartingActionKinds) {
            push_effect_atom(st, p, starting_action_card(cid).front_action);
          } else if (kind == ActionCardKind::kSteward && cid >= 1 && cid <= kNumStewardCards &&
                     blk >= 0 && blk < 3) {
            execute_card_block(st, p, steward_card(cid).rows[static_cast<std::size_t>(blk)]);
          } else if (kind == ActionCardKind::kDiplomat && cid >= 1 && cid <= kNumDiplomatCards &&
                     blk >= 0 && blk < 2) {
            execute_card_block(st, p, diplomat_card(cid).blocks[static_cast<std::size_t>(blk)]);
          }
          continue;
        }
        case PendingKind::kPendConfirmSealAction:
          if (ps.seals < pf.params[2]) {
            st.pop_pending();
            continue;
          }
          return;
        case PendingKind::kPendChooseClanAction: {
          const int mask = pf.params[0];
          bool any_ok = false;
          if ((mask & 1) != 0 && clan_playable_or_unlockable(st, p, kClanCourtier)) any_ok = true;
          if ((mask & 2) != 0 && clan_playable_or_unlockable(st, p, kClanGardener)) any_ok = true;
          if ((mask & 4) != 0 && clan_playable_or_unlockable(st, p, kClanWarrior)) any_ok = true;
          if (!any_ok) {
            st.pop_pending();
            continue;
          }
          return;
        }
        case PendingKind::kPendResolveWellTile: {
          st.pop_pending();
          if (pf.params[1] != 0) grant_seals(ps, 1);
          const int s_idx = pf.params[0];
          if (s_idx >= 0 && s_idx < kNumDieTiles) {
            const int tid = st.die_tile_ids[static_cast<std::size_t>(s_idx)];
            if (tid >= 1 && tid <= kNumDieTiles) {
              push_effect_atom(st, p, die_tile(tid).back_reward);
            }
          }
          continue;
        }
        case PendingKind::kPendActCourtier:
        case PendingKind::kPendActWarrior:
        case PendingKind::kPendActGardener:
        case PendingKind::kPendOptPlantGarden: {
          bool has_opt = false;
          const auto pk = static_cast<PendingKind>(pf.kind);
          if (pk == PendingKind::kPendActCourtier) {
            for (int m = 0; m < kNumCourtierMoves; ++m) {
              if (is_courtier_move_legal(st, p, m, pf.params[0])) { has_opt = true; break; }
            }
          } else if (pk == PendingKind::kPendActWarrior) {
            for (int y = 0; y < kNumTrainingYards; ++y) {
              if (is_warrior_yard_legal(st, p, y)) { has_opt = true; break; }
            }
          } else if (pk == PendingKind::kPendActGardener) {
            for (int g = 0; g < kNumGardenSlots; ++g) {
              if (is_gardener_slot_legal(st, p, g)) { has_opt = true; break; }
            }
          } else {
            const int g = pf.params[0];
            if (g >= 0 && g < kNumGardenSlots) {
              const int cid = st.garden_card_ids[static_cast<std::size_t>(g)];
              if (cid >= 1 && cid <= kNumGardenCards &&
                  ps.coins >= garden_card(cid).trigger_coin_cost) {
                has_opt = true;
              }
            }
          }
          if (!has_opt && !seals_can_unlock_option(st, pf)) {
            st.pop_pending();
            continue;
          }
          return;
        }
        case PendingKind::kPendChooseLightBlock:
          if (pf.params[2] == 0) {
            st.pop_pending();
            continue;
          }
          return;
        case PendingKind::kPendChooseDaimyoSlot: {
          bool any_empty = false;
          for (int s = 0; s < 3; ++s) {
            if (st.daimyo_slot_owner[static_cast<std::size_t>(s)] < 0) any_empty = true;
          }
          if (!any_empty) {
            st.pop_pending();
            continue;
          }
          return;
        }
        case PendingKind::kPendResolveYardTile: {
          st.pop_pending();
          const int ys = pf.params[0];
          if (ys >= 0 && ys < kNumYardTileSlots) {
            const auto ysu = static_cast<std::size_t>(ys);
            const int tid = st.yard_tile_ids[ysu];
            if (tid >= 1 && tid <= kNumYardTiles) {
              const EffectAtom ef = (st.yard_tile_sides[ysu] == 0)
                                        ? yard_tile(tid).blue_front
                                        : yard_tile(tid).yellow_back;
              push_effect_atom(st, p, ef);
            }
          }
          continue;
        }
        case PendingKind::kPendBonusPersonalDomain: {
          if (pf.params[0] == 1) {
            const int row = pf.params[1];
            st.pop_pending();
            activate_personal_domain_row(st, p, row);
            continue;
          }
          bool any_unused = false;
          for (int r = 0; r < kNumColors; ++r) {
            if (ps.domain_row_used_bonus[static_cast<std::size_t>(r)] == 0) {
              any_unused = true;
              break;
            }
          }
          if (!any_unused) {
            st.pop_pending();
            continue;
          }
          return;
        }
        case PendingKind::kPendChooseCastleDieTile: {
          const auto filt = static_cast<DieColor>(pf.params[0]);
          bool any_match = false;
          ActionCardKind dummy_kind = ActionCardKind::kSteward;
          int dummy_cid = 0;
          int dummy_row = 0;
          for (int s = 0; s < kNumCastleDieSlots; ++s) {
            if (castle_die_tile_slot_target(st, s, filt, dummy_kind, dummy_cid, dummy_row)) {
              any_match = true;
              break;
            }
          }
          if (!any_match) {
            st.pop_pending();
            continue;
          }
          return;
        }
        case PendingKind::kPendPassageCheckpoint: {
          if (pf.params[1] == 0) {
            const int steps = pf.params[0];
            st.pop_pending();
            step_passage_of_time(st, p, steps);
            continue;
          }
          if (ps.seals < pf.params[2]) {
            st.pop_pending();
            continue;
          }
          return;
        }
        case PendingKind::kPendTurnEndSeal:
          if (!has_any_seal_exchange(ps)) {
            st.pop_pending();
            continue;
          }
          return;
        case PendingKind::kPendEndRoundGarden: {
          st.pop_pending();
          trigger_garden_card(st, pf.params[1], pf.params[0]);
          continue;
        }
        case PendingKind::kPendEorChooseGarden: {
          const int mask = pf.params[0];
          const int cnt = popcount6(mask);
          if (cnt <= 0) {
            st.pop_pending();
            continue;
          }
          if (cnt == 1) {
            st.pop_pending();
            int single_slot = 0;
            while (((mask >> single_slot) & 1) == 0) ++single_slot;
            const int cid = st.garden_card_ids[static_cast<std::size_t>(single_slot)];
            st.push_pending(PendingKind::kPendEndRoundGarden, p, single_slot, p);
            if (cid >= 1 && cid <= kNumGardenCards &&
                garden_card(cid).effect.kind == EffectKind::kSeal &&
                ps.seals >= 4) {
              st.push_pending(PendingKind::kPendTurnPreSeal, p, 0);
            }
            continue;
          }
          return;
        }
        case PendingKind::kPendRefillCastleRoom: {
          st.pop_pending();
          const int room = pf.params[0];
          if (room >= kRoomSteward0 && room <= kRoomSteward2) {
            const auto su = static_cast<std::size_t>(room - kRoomSteward0);
            if (st.steward_slots[su] == 0 && st.steward_deck_len > 0) {
              st.steward_slots[su] = static_cast<std::int8_t>(st.draw_steward_card());
            }
          } else if (room == kRoomDiplomat0 || room == kRoomDiplomat1) {
            const auto du = static_cast<std::size_t>(room - kRoomDiplomat0);
            if (st.diplomat_slots[du] == 0 && st.diplomat_deck_len > 0) {
              st.diplomat_slots[du] = static_cast<std::int8_t>(st.draw_diplomat_card());
            }
          }
          continue;
        }
      }
    }

    // Pending stack is empty: advance phase / turn / round.
    if (st.phase == Phase::kPhaseDraft) {
      ++st.draft_step;
      if (st.draft_step < st.num_players()) {
        const int next_p =
            st.turn_order[static_cast<std::size_t>(st.num_players() - 1 - st.draft_step)];
        st.current_player_ = next_p;
        st.push_pending(PendingKind::kPendDraftPickPair, next_p);
        continue;
      }
      const int n_pairs = draft_pair_count(st.num_players());
      for (int k = 0; k < n_pairs; ++k) {
        auto& dp = st.draft_pairs[static_cast<std::size_t>(k)];
        if (dp.taken_by == -1) {
          dp.taken_by = -2;
          const int c_res = card_to_belief_class(ActionCardKind::kStartingResource, dp.res_card_id);
          if (c_res >= 0 && st.unused_box_belief_len < kMaxUnusedBoxBeliefCards) {
            st.unused_box_belief_cards[static_cast<std::size_t>(st.unused_box_belief_len++)] =
                static_cast<std::int8_t>(c_res);
          }
          const int c_act = card_to_belief_class(ActionCardKind::kStartingAction, dp.act_card_id);
          if (c_act >= 0 && st.unused_box_belief_len < kMaxUnusedBoxBeliefCards) {
            st.unused_box_belief_cards[static_cast<std::size_t>(st.unused_box_belief_len++)] =
                static_cast<std::int8_t>(c_act);
          }
        }
      }
      st.phase = Phase::kPhaseMainTurn;
      st.turns_taken_in_round = 0;
      begin_player_main_turn(st, st.turn_order[0]);
      continue;
    }

    if (st.phase == Phase::kPhaseMainTurn) {
      const int turn_owner =
          st.turn_order[static_cast<std::size_t>(st.turns_taken_in_round % st.num_players())];
      auto& owner_ps = st.players[static_cast<std::size_t>(turn_owner)];
      if ((owner_ps.seal_exchange_flags & kSealFlagInEndPhase) == 0) {
        owner_ps.seal_exchange_flags = static_cast<std::uint8_t>(
            owner_ps.seal_exchange_flags | kSealFlagInEndPhase);
        if (has_any_seal_exchange(owner_ps)) {
          st.push_pending(PendingKind::kPendTurnEndSeal, turn_owner);
          continue;
        }
      }
      ++st.turns_taken_in_round;
      if (st.turns_taken_in_round < kTurnsPerRound * st.num_players()) {
        const int next_p =
            st.turn_order[static_cast<std::size_t>(st.turns_taken_in_round % st.num_players())];
        begin_player_main_turn(st, next_p);
        continue;
      }
      st.phase = Phase::kPhaseEndOfRound;
      st.reorder_turn_order_from_passage();
      st.eor_bridge_idx = 0;
      st.eor_turn_idx = 0;
      st.eor_garden_sub = 0;
      for (int i = 0; i < st.num_players(); ++i) st.reset_turn_locks(i);
      continue;
    }

    if (st.phase == Phase::kPhaseEndOfRound) {
      if (st.round < kNumRounds && enqueue_next_eor_player(st)) {
        continue;
      }
      if (st.round < kNumRounds) {
        clear_placed_dice_for_new_round(st);
        ++st.round;
        st.turns_taken_in_round = 0;
        st.eor_bridge_idx = 0;
        st.eor_turn_idx = 0;
        st.eor_garden_sub = 0;
        if (rng != nullptr) {
          st.roll_round_bridges(*rng);
        } else {
          std::mt19937_64 det_rng(board_ai::rng::derive_subseed(
              st.state_hash(), "thewhitecastle.eor_roll", static_cast<std::uint64_t>(st.round)));
          st.roll_round_bridges(det_rng);
        }
        st.phase = Phase::kPhaseMainTurn;
        begin_player_main_turn(st, st.turn_order[0]);
        continue;
      }
      st.phase = Phase::kPhaseGameOver;
      st.terminal_ = true;
      st.finalize_endgame_scores();
      return;
    }

    st.terminal_ = true;
    st.finalize_endgame_scores();
    return;
  }
}

std::vector<ActionId> legal_actions_impl(const TheWhiteCastleState& st) {
  std::vector<ActionId> acts;
  if (st.terminal_ || !st.has_pending()) return acts;

  const PendingFrame& pf = st.top_pending();
  const int p = pf.player;
  if (p < 0 || p >= st.num_players()) return acts;
  const auto pu = static_cast<std::size_t>(p);
  const auto& ps = st.players[pu];

  switch (static_cast<PendingKind>(pf.kind)) {
    case PendingKind::kPendDraftPickPair: {
      const int n_pairs = draft_pair_count(st.num_players());
      for (int k = 0; k < n_pairs; ++k) {
        if (st.draft_pairs[static_cast<std::size_t>(k)].taken_by == -1) {
          acts.push_back(kActDraftPickBase + k);
        }
      }
      break;
    }
    case PendingKind::kPendGainAnyResource: {
      if (pf.params[0] > 0) {
        if (ps.food < kMaxBasicResource) acts.push_back(kActGainFood);
        if (ps.iron < kMaxBasicResource) acts.push_back(kActGainIron);
        if (ps.pearl < kMaxBasicResource) acts.push_back(kActGainPearl);
      }
      break;
    }
    case PendingKind::kPendTurnPreSeal:
    case PendingKind::kPendTurnEndSeal: {
      for (int act = kActSealToCoin; act <= kActSealsToPearl; ++act) {
        if (can_do_seal_exchange(ps, act)) acts.push_back(act);
      }
      acts.push_back(kActConfirmEndSealPhase);
      break;
    }
    case PendingKind::kPendMainPlaceDie: {
      for (int b = 0; b < kNumBridges; ++b) {
        for (int end_r = 0; end_r < 2; ++end_r) {
          for (int sp = 0; sp < kNumActionSpaces; ++sp) {
            if (can_place_die_on_space(st, p, b, end_r != 0, sp)) {
              acts.push_back(encode_place_die_action(b, end_r, sp));
            }
          }
        }
      }
      break;
    }
    case PendingKind::kPendChooseMatchingRow: {
      const int mask = pf.params[1];
      for (int r = 0; r < 3; ++r) {
        if ((mask & (1 << r)) != 0) {
          acts.push_back(kActChooseMatchingRowBase + r);
        }
      }
      break;
    }
    case PendingKind::kPendConfirmSealAction: {
      acts.push_back(kActSkipSealAction);
      if (ps.seals >= pf.params[2]) acts.push_back(kActPaySealAction);
      break;
    }
    case PendingKind::kPendChooseClanAction: {
      const int mask = pf.params[0];
      if ((mask & 1) != 0 && clan_playable_or_unlockable(st, p, kClanCourtier)) {
        acts.push_back(kActChooseCourtier);
      }
      if ((mask & 4) != 0 && clan_playable_or_unlockable(st, p, kClanWarrior)) {
        acts.push_back(kActChooseWarrior);
      }
      if ((mask & 2) != 0 && clan_playable_or_unlockable(st, p, kClanGardener)) {
        acts.push_back(kActChooseGardener);
      }
      break;
    }
    case PendingKind::kPendActCourtier: {
      for (int m = 0; m < kNumCourtierMoves; ++m) {
        if (is_courtier_move_legal(st, p, m, pf.params[0])) {
          acts.push_back(kActCourtierMoveBase + m);
        }
      }
      acts.push_back(kActConfirmEndSealPhase);
      break;
    }
    case PendingKind::kPendChooseLightBlock: {
      const int mask = pf.params[2];
      for (int r = 0; r < 3; ++r) {
        if ((mask & (1 << r)) != 0) {
          acts.push_back(kActChooseLightBlockBase + r);
        }
      }
      break;
    }
    case PendingKind::kPendChooseDaimyoSlot: {
      for (int s = 0; s < 3; ++s) {
        if (st.daimyo_slot_owner[static_cast<std::size_t>(s)] < 0) {
          acts.push_back(kActChooseDaimyoSlotBase + s);
        }
      }
      break;
    }
    case PendingKind::kPendActWarrior: {
      for (int y = 0; y < kNumTrainingYards; ++y) {
        if (is_warrior_yard_legal(st, p, y)) {
          acts.push_back(kActAssignWarriorBase + y);
        }
      }
      acts.push_back(kActConfirmEndSealPhase);
      break;
    }
    case PendingKind::kPendChooseYardTileOrder: {
      acts.push_back(kActYardOrderLeftFirst);
      acts.push_back(kActYardOrderRightFirst);
      break;
    }
    case PendingKind::kPendActGardener: {
      for (int g = 0; g < kNumGardenSlots; ++g) {
        if (is_gardener_slot_legal(st, p, g)) {
          acts.push_back(kActAssignGardenerBase + g);
        }
      }
      acts.push_back(kActConfirmEndSealPhase);
      break;
    }
    case PendingKind::kPendOptPlantGarden: {
      const int g = pf.params[0];
      if (g >= 0 && g < kNumGardenSlots) {
        const int cid = st.garden_card_ids[static_cast<std::size_t>(g)];
        if (cid >= 1 && cid <= kNumGardenCards &&
            ps.coins >= garden_card(cid).trigger_coin_cost) {
          acts.push_back(kActPlantGardenPay);
        }
      }
      acts.push_back(kActPlantGardenSkip);
      break;
    }
    case PendingKind::kPendBonusPersonalDomain: {
      for (int r = 0; r < kNumColors; ++r) {
        if (ps.domain_row_used_bonus[static_cast<std::size_t>(r)] == 0) {
          acts.push_back(kActBonusPersonalDomainBase + r);
        }
      }
      break;
    }
    case PendingKind::kPendChooseCastleDieTile: {
      const auto filt = static_cast<DieColor>(pf.params[0]);
      ActionCardKind dummy_kind = ActionCardKind::kSteward;
      int dummy_cid = 0;
      int dummy_row = 0;
      for (int s = 0; s < kNumCastleDieSlots; ++s) {
        if (castle_die_tile_slot_target(st, s, filt, dummy_kind, dummy_cid, dummy_row)) {
          acts.push_back(kActChooseCastleDieTileBase + s);
        }
      }
      break;
    }
    case PendingKind::kPendChooseAnyLightBlock: {
      for (int c = 0; c < kActChooseAnyLightBlockCount; ++c) {
        if (any_light_block_slot_valid(st, c)) {
          acts.push_back(kActChooseAnyLightBlockBase + c);
        }
      }
      break;
    }
    case PendingKind::kPendEorChooseGarden: {
      const int mask = pf.params[0];
      for (int g = 0; g < kNumGardenSlots; ++g) {
        if ((mask & (1 << g)) != 0) {
          acts.push_back(kActAssignGardenerBase + g);
        }
      }
      break;
    }
    case PendingKind::kPendPassageCheckpoint: {
      acts.push_back(kActPassageStop);
      const int cost = pf.params[2];
      if (cost >= 1 && cost <= 3 && ps.seals >= cost) {
        acts.push_back(kActPassageStop + cost);
      }
      break;
    }
    default:
      break;
  }
  if (is_inline_seal_exchange_frame(static_cast<PendingKind>(pf.kind))) {
    append_seal_exchange_actions(ps, acts);
  }
  return acts;
}

void execute_seal_exchange(PlayerState& ps, int action) {
  switch (action) {
    case kActSealToCoin:
      grant_seals(ps, -1);
      grant_coins(ps, 1);
      return;
    case kActSealsToFood:
      grant_seals(ps, -2);
      grant_food(ps, 1);
      return;
    case kActSealsToIron:
      grant_seals(ps, -2);
      grant_iron(ps, 1);
      return;
    case kActSealsToPearl:
      grant_seals(ps, -2);
      grant_pearl(ps, 1);
      return;
    default:
      throw std::invalid_argument("thewhitecastle::execute_seal_exchange: invalid action");
  }
}

void apply_action_impl(TheWhiteCastleState& st, ActionId action, std::mt19937_64* rng) {
  if (st.terminal_) {
    throw std::runtime_error("thewhitecastle::apply_action: game is over");
  }
  if (!st.has_pending()) {
    throw std::runtime_error("thewhitecastle::apply_action: no pending frame");
  }

  const PendingFrame pf = st.top_pending();
  const int p = pf.player;
  if (p < 0 || p >= st.num_players()) {
    throw std::runtime_error("thewhitecastle::apply_action: invalid pending player");
  }
  const auto pu = static_cast<std::size_t>(p);
  auto& ps = st.players[pu];
  const auto pk = static_cast<PendingKind>(pf.kind);

  if (is_inline_seal_exchange_frame(pk) &&
      action >= kActSealExchangeBase && action <= kActSealsToPearl) {
    if (!can_do_seal_exchange(ps, action)) {
      throw std::invalid_argument("thewhitecastle::apply_action: illegal seal exchange");
    }
    execute_seal_exchange(ps, action);
    ++ps.seals_exchanged_this_turn;
    if (pk == PendingKind::kPendMainPlaceDie) {
      ps.seal_exchange_flags = static_cast<std::uint8_t>(
          ps.seal_exchange_flags | kSealFlagUsedPreDie);
    }
    resolve_auto_pending(st, rng);
    return;
  }

  switch (pk) {
    case PendingKind::kPendDraftPickPair: {
      const int k = action - kActDraftPickBase;
      const int n_pairs = draft_pair_count(st.num_players());
      if (k < 0 || k >= n_pairs) {
        throw std::invalid_argument("thewhitecastle::apply_action: invalid draft index");
      }
      auto& dp = st.draft_pairs[static_cast<std::size_t>(k)];
      if (dp.taken_by != -1) {
        throw std::invalid_argument("thewhitecastle::apply_action: draft pair already taken");
      }
      st.pop_pending();
      dp.taken_by = static_cast<std::int8_t>(p);
      if (dp.res_card_id >= 1 && dp.res_card_id <= kNumStartingResourceCards) {
        const auto& rc = starting_resource_card(dp.res_card_id);
        for (const auto& ef : rc.front_gains) {
          if (is_immediate_scalar_effect(ef.kind)) apply_immediate_scalar_effect(ps, ef);
        }
        for (int i = static_cast<int>(rc.front_gains.size()) - 1; i >= 0; --i) {
          const auto& ef = rc.front_gains[static_cast<std::size_t>(i)];
          if (!is_immediate_scalar_effect(ef.kind)) push_effect_atom(st, p, ef);
        }
        if (rc.decree_id != kDecreeNone) {
          st.add_decree_to_lantern(p, rc.decree_id);
        }
        st.add_known_lantern_card(p, ActionCardKind::kStartingResource, dp.res_card_id);
      }
      if (dp.act_card_id >= 1 && dp.act_card_id <= kNumStartingActionKinds) {
        ps.action_card_kind = ActionCardKind::kStartingAction;
        ps.action_card_id = dp.act_card_id;
      }
      break;
    }

    case PendingKind::kPendGainAnyResource: {
      if (action == kActGainFood && ps.food < kMaxBasicResource) {
        grant_food(ps, 1);
      } else if (action == kActGainIron && ps.iron < kMaxBasicResource) {
        grant_iron(ps, 1);
      } else if (action == kActGainPearl && ps.pearl < kMaxBasicResource) {
        grant_pearl(ps, 1);
      } else {
        throw std::invalid_argument("thewhitecastle::apply_action: illegal gain resource");
      }
      auto& top = st.pending[static_cast<std::size_t>(st.pending_len - 1)];
      if (--top.params[0] <= 0) {
        st.pop_pending();
      }
      break;
    }

    case PendingKind::kPendTurnPreSeal:
    case PendingKind::kPendTurnEndSeal: {
      if (action == kActConfirmEndSealPhase) {
        const bool is_pre_die =
            (static_cast<PendingKind>(pf.kind) == PendingKind::kPendTurnPreSeal &&
             pf.params[0] == 1);
        st.pop_pending();
        if (is_pre_die) {
          ps.seal_exchange_flags = static_cast<std::uint8_t>(
              ps.seal_exchange_flags | kSealFlagDonePreDie);
          st.push_pending(PendingKind::kPendMainPlaceDie, p);
        }
      } else {
        if (!can_do_seal_exchange(ps, action)) {
          throw std::invalid_argument("thewhitecastle::apply_action: illegal seal exchange");
        }
        execute_seal_exchange(ps, action);
        ++ps.seals_exchanged_this_turn;
        if (static_cast<PendingKind>(pf.kind) == PendingKind::kPendTurnPreSeal &&
            pf.params[0] == 1) {
          ps.seal_exchange_flags = static_cast<std::uint8_t>(
              ps.seal_exchange_flags | kSealFlagUsedPreDie);
        }
      }
      break;
    }

    case PendingKind::kPendMainPlaceDie: {
      if (action < kActPlaceDieBase || action >= kActPlaceDieBase + kActPlaceDieCount) {
        throw std::invalid_argument("thewhitecastle::apply_action: invalid die action id");
      }
      int b = 0;
      int end_r = 0;
      int sp = 0;
      decode_place_die_action(action, b, end_r, sp);
      const bool from_right = (end_r != 0);
      int coin_delta = 0;
      if (!can_place_die_on_space(st, p, b, from_right, sp, &coin_delta)) {
        throw std::invalid_argument("thewhitecastle::apply_action: illegal die placement");
      }
      st.pop_pending();
      ps.seal_exchange_flags = static_cast<std::uint8_t>(
          ps.seal_exchange_flags | kSealFlagPlacedDie);
      grant_coins(ps, coin_delta);
      const std::int8_t die_enc = st.take_bridge_die(b, from_right);
      const DieColor die_col = decode_die_color(die_enc);

      if (sp < kNumMainBoardRegularSpaces) {
        const auto spu = static_cast<std::size_t>(sp);
        const auto cnt = static_cast<std::size_t>(st.action_space_count[spu]++);
        st.action_space_dice[spu][cnt] = die_enc;
        if (sp <= kSpaceSteward2) {
          const auto room = static_cast<CastleRoomId>(kRoomSteward0 + sp);
          const int mask = matching_room_row_mask(st, room, die_col);
          const int cid = st.steward_slots[static_cast<std::size_t>(room - kRoomSteward0)];
          st.push_pending(PendingKind::kPendChooseMatchingRow, p,
                          static_cast<int>(room), mask, cid);
        } else if (sp <= kSpaceDiplomat1) {
          const auto room = static_cast<CastleRoomId>(kRoomDiplomat0 + (sp - kSpaceDiplomat0));
          const int mask = matching_room_row_mask(st, room, die_col);
          const int cid = st.diplomat_slots[static_cast<std::size_t>(room - kRoomDiplomat0)];
          st.push_pending(PendingKind::kPendChooseMatchingRow, p,
                          static_cast<int>(room), mask, cid);
        } else if (sp == kSpaceOutside0) {
          st.push_pending(PendingKind::kPendChooseClanAction, p, 1 | 2);
        } else {
          st.push_pending(PendingKind::kPendChooseClanAction, p, 1 | 4);
        }
      } else if (sp == kSpaceWell) {
        st.well_dice[static_cast<std::size_t>(st.well_dice_count++)] = die_enc;
        push_effect_atom(st, p, EffectAtom{EffectKind::kWell, 1});
      } else {
        const int row = sp - kSpaceDomainRed;
        const auto ru = static_cast<std::size_t>(row);
        ps.domain_dice[ru] = die_enc;
        ps.domain_row_used_die[ru] = 1;
        if (!from_right) {
          st.push_pending(PendingKind::kPendBonusPersonalDomain, p, 1, row);
        } else {
          activate_personal_domain_row(st, p, row);
        }
      }

      if (!from_right) {
        st.push_pending(PendingKind::kPendTriggerLanterns, p);
      }
      break;
    }

    case PendingKind::kPendChooseMatchingRow: {
      const int row = action - kActChooseMatchingRowBase;
      if (row < 0 || row >= 3 || (pf.params[1] & (1 << row)) == 0) {
        throw std::invalid_argument("thewhitecastle::apply_action: illegal matching row");
      }
      const int rem_mask = pf.params[1] & ~(1 << row);
      const int saved_cid = pf.params[2];
      st.pop_pending();
      const auto room = static_cast<CastleRoomId>(pf.params[0]);
      if (rem_mask != 0) {
        st.push_pending(PendingKind::kPendChooseMatchingRow, p,
                        static_cast<int>(room), rem_mask, saved_cid);
      }
      if (room >= kRoomSteward0 && room <= kRoomSteward2) {
        const int cid = saved_cid > 0
                            ? saved_cid
                            : st.steward_slots[static_cast<std::size_t>(room - kRoomSteward0)];
        st.push_pending(PendingKind::kPendResolveCardBlock, p,
                        static_cast<int>(ActionCardKind::kSteward), cid, row);
      } else if (room == kRoomDiplomat0 || room == kRoomDiplomat1) {
        const int cid = saved_cid > 0
                            ? saved_cid
                            : st.diplomat_slots[static_cast<std::size_t>(room - kRoomDiplomat0)];
        st.push_pending(PendingKind::kPendResolveCardBlock, p,
                        static_cast<int>(ActionCardKind::kDiplomat), cid, row);
      }
      break;
    }

    case PendingKind::kPendConfirmSealAction: {
      if (action == kActSkipSealAction) {
        st.pop_pending();
      } else if (action == kActPaySealAction && ps.seals >= pf.params[2]) {
        st.pop_pending();
        grant_seals(ps, -pf.params[2]);
        push_effect_atom(st, p,
                         EffectAtom{static_cast<EffectKind>(pf.params[0]), pf.params[1]});
      } else {
        throw std::invalid_argument("thewhitecastle::apply_action: illegal seal action confirm");
      }
      break;
    }

    case PendingKind::kPendChooseClanAction: {
      const ClanKind clan = decode_choose_clan_action(action);
      const int bit = (clan == kClanCourtier) ? 1
                      : ((clan == kClanGardener) ? 2
                         : ((clan == kClanWarrior) ? 4 : 0));
      if (bit == 0 || (pf.params[0] & bit) == 0 ||
          !clan_playable_or_unlockable(st, p, clan)) {
        throw std::invalid_argument("thewhitecastle::apply_action: illegal clan choice");
      }
      st.pop_pending();
      if (clan == kClanCourtier) {
        st.push_pending(PendingKind::kPendActCourtier, p, 0);
      } else if (clan == kClanWarrior) {
        st.push_pending(PendingKind::kPendActWarrior, p);
      } else {
        st.push_pending(PendingKind::kPendActGardener, p);
      }
      break;
    }

    case PendingKind::kPendActCourtier: {
      if (action == kActConfirmEndSealPhase) {
        st.pop_pending();
        break;
      }
      const int m = action - kActCourtierMoveBase;
      if (!is_courtier_move_legal(st, p, m, pf.params[0])) {
        throw std::invalid_argument("thewhitecastle::apply_action: illegal courtier move");
      }
      const auto& mv = courtier_moves()[static_cast<std::size_t>(m)];
      auto& top = st.pending[static_cast<std::size_t>(st.pending_len - 1)];
      if (m == 0) {
        grant_coins(ps, -mv.coin_cost);
        --ps.courtiers_supply;
        ++st.courtiers_in_room[static_cast<std::size_t>(kRoomGate)][pu];
        top.params[0] = static_cast<std::int8_t>(top.params[0] | kCourtierFlagAudienceDone);
        top.params[2] = 0;
      } else {
        grant_pearl(ps, -mv.pearl_cost);
        --st.courtiers_in_room[static_cast<std::size_t>(mv.from_room)][pu];
        ++st.courtiers_in_room[static_cast<std::size_t>(mv.to_room)][pu];
        top.params[0] = static_cast<std::int8_t>(top.params[0] | kCourtierFlagClimbDone);
        top.params[2] = 0;
        enter_castle_room(st, p, mv.to_room);
      }
      break;
    }

    case PendingKind::kPendChooseLightBlock: {
      const int blk = action - kActChooseLightBlockBase;
      if (blk < 0 || blk >= 3 || (pf.params[2] & (1 << blk)) == 0) {
        throw std::invalid_argument("thewhitecastle::apply_action: illegal light block");
      }
      st.pop_pending();
      st.push_pending(PendingKind::kPendResolveCardBlock, p, pf.params[0], pf.params[1], blk);
      break;
    }

    case PendingKind::kPendChooseDaimyoSlot: {
      const int s = action - kActChooseDaimyoSlotBase;
      if (s < 0 || s >= 3 || st.daimyo_slot_owner[static_cast<std::size_t>(s)] >= 0) {
        throw std::invalid_argument("thewhitecastle::apply_action: illegal daimyo slot");
      }
      st.pop_pending();
      st.daimyo_slot_owner[static_cast<std::size_t>(s)] = static_cast<std::int8_t>(p);
      if (st.daimyo_card_id >= 1 && st.daimyo_card_id <= kNumDaimyoCards) {
        push_effect_atom(st, p,
                         daimyo_card(st.daimyo_card_id).slots[static_cast<std::size_t>(s)]);
      }
      break;
    }

    case PendingKind::kPendActWarrior: {
      if (action == kActConfirmEndSealPhase) {
        st.pop_pending();
        break;
      }
      const int y = action - kActAssignWarriorBase;
      if (!is_warrior_yard_legal(st, p, y)) {
        throw std::invalid_argument("thewhitecastle::apply_action: illegal warrior yard");
      }
      st.pop_pending();
      const auto& yd = training_yards()[static_cast<std::size_t>(y)];
      grant_iron(ps, -yd.iron_cost);
      --ps.warriors_supply;
      ++st.yard_warriors[static_cast<std::size_t>(y)][pu];
      if (yd.num_tile_slots == 2) {
        st.push_pending(PendingKind::kPendChooseYardTileOrder, p, y);
      } else if (yd.num_tile_slots == 1) {
        st.push_pending(PendingKind::kPendResolveYardTile, p, yd.tile_slots[0]);
      }
      break;
    }

    case PendingKind::kPendChooseYardTileOrder: {
      const int y = pf.params[0];
      if (y < 0 || y >= kNumTrainingYards ||
          (action != kActYardOrderLeftFirst && action != kActYardOrderRightFirst)) {
        throw std::invalid_argument("thewhitecastle::apply_action: illegal yard tile order");
      }
      const auto& yd = training_yards()[static_cast<std::size_t>(y)];
      st.pop_pending();
      if (action == kActYardOrderLeftFirst) {
        st.push_pending(PendingKind::kPendResolveYardTile, p, yd.tile_slots[1]);
        st.push_pending(PendingKind::kPendResolveYardTile, p, yd.tile_slots[0]);
      } else {
        st.push_pending(PendingKind::kPendResolveYardTile, p, yd.tile_slots[0]);
        st.push_pending(PendingKind::kPendResolveYardTile, p, yd.tile_slots[1]);
      }
      break;
    }

    case PendingKind::kPendActGardener: {
      if (action == kActConfirmEndSealPhase) {
        st.pop_pending();
        break;
      }
      const int g = action - kActAssignGardenerBase;
      if (!is_gardener_slot_legal(st, p, g)) {
        throw std::invalid_argument("thewhitecastle::apply_action: illegal gardener slot");
      }
      st.pop_pending();
      const auto gu = static_cast<std::size_t>(g);
      grant_food(ps, -garden_card(st.garden_card_ids[gu]).food_cost);
      --ps.gardeners_supply;
      st.garden_occupants[gu] = static_cast<std::uint8_t>(st.garden_occupants[gu] | (1u << p));
      trigger_garden_card(st, p, g);
      break;
    }

    case PendingKind::kPendOptPlantGarden: {
      const int g = pf.params[0];
      if (g < 0 || g >= kNumGardenSlots) {
        throw std::invalid_argument("thewhitecastle::apply_action: bad plant garden slot");
      }
      const int cid = st.garden_card_ids[static_cast<std::size_t>(g)];
      const auto& gc = garden_card(cid);
      if (action == kActPlantGardenSkip) {
        st.pop_pending();
      } else if (action == kActPlantGardenPay && ps.coins >= gc.trigger_coin_cost) {
        st.pop_pending();
        grant_coins(ps, -gc.trigger_coin_cost);
        push_effect_atom(st, p, gc.effect);
      } else {
        throw std::invalid_argument("thewhitecastle::apply_action: illegal plant garden option");
      }
      break;
    }

    case PendingKind::kPendBonusPersonalDomain: {
      const int r = action - kActBonusPersonalDomainBase;
      if (r < 0 || r >= kNumColors ||
          ps.domain_row_used_bonus[static_cast<std::size_t>(r)] != 0) {
        throw std::invalid_argument("thewhitecastle::apply_action: illegal domain row bonus");
      }
      st.pop_pending();
      ps.domain_row_used_bonus[static_cast<std::size_t>(r)] = 1;
      activate_personal_domain_row(st, p, r);
      break;
    }

    case PendingKind::kPendChooseCastleDieTile: {
      const int s = action - kActChooseCastleDieTileBase;
      const auto filt = static_cast<DieColor>(pf.params[0]);
      ActionCardKind kind = ActionCardKind::kSteward;
      int cid = 0;
      int row = 0;
      if (!castle_die_tile_slot_target(st, s, filt, kind, cid, row)) {
        throw std::invalid_argument("thewhitecastle::apply_action: illegal or mismatched castle die tile slot");
      }
      st.pop_pending();
      st.push_pending(PendingKind::kPendResolveCardBlock, p,
                      static_cast<int>(kind), cid, row);
      break;
    }

    case PendingKind::kPendChooseAnyLightBlock: {
      const int c = action - kActChooseAnyLightBlockBase;
      if (!any_light_block_slot_valid(st, c)) {
        throw std::invalid_argument("thewhitecastle::apply_action: illegal any light block");
      }
      st.pop_pending();
      CastleRoomId room = kRoomGate;
      int blk = 0;
      decode_any_light_block_slot(c, st.steward_slots, st.diplomat_slots, room, blk);
      if (room >= kRoomSteward0 && room <= kRoomSteward2) {
        const int cid = st.steward_slots[static_cast<std::size_t>(room - kRoomSteward0)];
        st.push_pending(PendingKind::kPendResolveCardBlock, p,
                        static_cast<int>(ActionCardKind::kSteward), cid, blk);
      } else if (room == kRoomDiplomat0 || room == kRoomDiplomat1) {
        const int cid = st.diplomat_slots[static_cast<std::size_t>(room - kRoomDiplomat0)];
        st.push_pending(PendingKind::kPendResolveCardBlock, p,
                        static_cast<int>(ActionCardKind::kDiplomat), cid, blk);
      }
      break;
    }

    case PendingKind::kPendEorChooseGarden: {
      const int g = action - kActAssignGardenerBase;
      if (g < 0 || g >= kNumGardenSlots || (pf.params[0] & (1 << g)) == 0) {
        throw std::invalid_argument("thewhitecastle::apply_action: illegal EOR garden choice");
      }
      const int rem_mask = pf.params[0] & ~(1 << g);
      if (rem_mask != 0) {
        st.pending[static_cast<std::size_t>(st.pending_len - 1)].params[0] =
            static_cast<std::int8_t>(rem_mask);
      } else {
        st.pop_pending();
      }
      trigger_garden_card(st, p, g);
      break;
    }

    case PendingKind::kPendPassageCheckpoint: {
      const int rem = pf.params[0];
      const int gate_pos = pf.params[1];
      const int cost = pf.params[2];
      if (action == kActPassageStop) {
        st.pop_pending();
      } else if (cost >= 1 && cost <= 3 && action == kActPassageStop + cost && ps.seals >= cost) {
        st.pop_pending();
        grant_seals(ps, -cost);
        st.advance_passage_of_time(p, gate_pos);
        if (rem - 1 > 0) step_passage_of_time(st, p, rem - 1);
      } else {
        throw std::invalid_argument("thewhitecastle::apply_action: illegal passage checkpoint");
      }
      break;
    }

    default:
      throw std::runtime_error("thewhitecastle::apply_action: unexpected pending kind");
  }

  resolve_auto_pending(st, rng);
}

}  // namespace

std::vector<ActionId> TheWhiteCastleState::legal_actions() const {
  return legal_actions_impl(*this);
}

void TheWhiteCastleState::apply_action(ActionId action, std::mt19937_64& rng) {
  apply_action_impl(*this, action, &rng);
}

void TheWhiteCastleState::apply_action(ActionId action) {
  const std::uint64_t subseed = board_ai::rng::derive_subseed(
      state_hash(), "thewhitecastle.apply_action",
      (static_cast<std::uint64_t>(step_count()) << 8) ^
          static_cast<std::uint64_t>(action));
  std::mt19937_64 step_rng(subseed);
  apply_action_impl(*this, action, &step_rng);
}

std::vector<PublicEvent> extract_events_thewhitecastle(
    const IGameState& before,
    ActionId action,
    const IGameState& after,
    int actor) {
  (void)before;
  (void)action;
  (void)after;
  (void)actor;
  return {};
}

bool TheWhiteCastleRules::validate_action(const IGameState& state,
                                          ActionId action) const {
  const auto& st = checked_cast<TheWhiteCastleState>(state);
  const auto leg = legal_actions_impl(st);
  return std::find(leg.begin(), leg.end(), action) != leg.end();
}

std::vector<ActionId> TheWhiteCastleRules::legal_actions(
    const IGameState& state) const {
  return legal_actions_impl(checked_cast<TheWhiteCastleState>(state));
}

void TheWhiteCastleRules::apply_action(IGameState& state, ActionId action) const {
  checked_cast<TheWhiteCastleState>(state).apply_action(action);
}

void TheWhiteCastleRules::do_action_fast_impl(IGameState& state, ActionId action,
                                              std::mt19937_64& rng) const {
  checked_cast<TheWhiteCastleState>(state).apply_action(action, rng);
}

UndoToken TheWhiteCastleRules::do_action_deterministic_impl(
    IGameState& state, ActionId action) const {
  auto& st = checked_cast<TheWhiteCastleState>(state);
  undo_stack_.push_back(st);
  UndoToken tok{};
  tok.undo_depth = static_cast<std::uint32_t>(undo_stack_.size());
  apply_action_impl(st, action, nullptr);
  return tok;
}

void TheWhiteCastleRules::undo_action_impl(IGameState& state,
                                           const UndoToken& token) const {
  if (undo_stack_.empty() || token.undo_depth != undo_stack_.size()) {
    throw std::logic_error("TheWhiteCastleRules::undo_action_impl: undo stack mismatch");
  }
  checked_cast<TheWhiteCastleState>(state) = undo_stack_.back();
  undo_stack_.pop_back();
}

}  // namespace board_ai::thewhitecastle
