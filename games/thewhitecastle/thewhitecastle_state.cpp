#include "thewhitecastle_state.h"

#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <string>

#include "../../engine/core/masked_state.h"
#include "../../engine/core/schema_hash.h"
#include "../../engine/core/viz_runtime.h"

namespace board_ai::thewhitecastle {

namespace {

enum : viz::FieldId {
  kFidRestrictRes4 = 0,
  kFidPhase,
  kFidRound,
  kFidTurnsTakenInRound,
  kFidCurrentPlayer,
  kFidGameFirstPlayer,
  kFidTerminal,
  kFidWinner,
  kFidWinnerMask,
  kFidNextPassagePrio,
  kFidDraftStep,
  kFidWellDiceCount,
  kFidStewardDeckLen,
  kFidDiplomatDeckLen,
  kFidDaimyoCardId,
  kFidUnusedBoxBeliefLen,
  kFidPendingLen,
  kFidEorBridgeIdx,
  kFidEorGardenSub,
  kFidEorTurnIdx,

  kFidTurnOrder,
  kFidDraftResCard,
  kFidDraftActCard,
  kFidDraftTakenBy,
  kFidBridgeDice,
  kFidBridgeCount,
  kFidBridgeSingleRightMask,
  kFidActionSpaceDice,
  kFidActionSpaceCount,
  kFidWellDice,
  kFidStewardSlots,
  kFidDiplomatSlots,
  kFidDaimyoSlotOwner,
  kFidCourtiersInRoom,
  kFidDieTileIds,
  kFidYardTileIds,
  kFidYardTileSides,
  kFidYardWarriors,
  kFidGardenCardIds,
  kFidGardenOccupants,
  kFidPendingKind,
  kFidPendingPlayer,
  kFidPendingParams,

  kFidPlayerFood,
  kFidPlayerIron,
  kFidPlayerPearl,
  kFidPlayerSeals,
  kFidPlayerCoins,
  kFidPlayerVpDuringGame,
  kFidPlayerFinalVp,
  kFidPlayerCourtiersSupply,
  kFidPlayerGardenersSupply,
  kFidPlayerWarriorsSupply,
  kFidPlayerActionCardKind,
  kFidPlayerActionCardId,
  kFidPlayerDecreeMask,
  kFidPlayerLanternCounts,
  kFidPlayerLanternCardCount,
  kFidPlayerUnknownLanternByGroup,
  kFidPlayerLanternPublicCards,
  kFidPlayerDomainDice,
  kFidPlayerDomainRowUsedDie,
  kFidPlayerDomainRowUsedBonus,
  kFidPlayerPassagePos,
  kFidPlayerPassagePrio,
  kFidPlayerSealExchangeFlags,
  kFidPlayerSealsExchangedThisTurn,

  kFidStewardDeck,
  kFidDiplomatDeck,
  kFidUnusedDaimyoCards,
  kFidUnusedBoxBeliefCards,
  kFidUnusedPlantGardens,
  kFidUnusedRockGardens,
  kFidUnusedYardTiles,
  kFidPlayerLanternHiddenTrueCards,
  kFidCount
};

static_assert(kFidCount == TheWhiteCastleState::kNumSchemaFields,
              "FieldId enum must match TheWhiteCastleState::kNumSchemaFields");

viz::VisibilitySchema build_schema(int n_players) {
  viz::VisibilitySchema schema;
  schema.n_players = n_players;

  viz::declare_field(schema, "restrict_res4",        viz::all_public({}, n_players));
  viz::declare_field(schema, "phase",                viz::all_public({}, n_players));
  viz::declare_field(schema, "round",                viz::all_public({}, n_players));
  viz::declare_field(schema, "turns_taken_in_round", viz::all_public({}, n_players));
  viz::declare_field(schema, "current_player",       viz::all_public({}, n_players));
  viz::declare_field(schema, "game_first_player",    viz::all_public({}, n_players));
  viz::declare_field(schema, "terminal",             viz::all_public({}, n_players));
  viz::declare_field(schema, "winner",               viz::all_public({}, n_players));
  viz::declare_field(schema, "winner_mask",          viz::all_public({}, n_players));
  viz::declare_field(schema, "next_passage_prio",    viz::all_public({}, n_players));
  viz::declare_field(schema, "draft_step",           viz::all_public({}, n_players));
  viz::declare_field(schema, "well_dice_count",      viz::all_public({}, n_players));
  viz::declare_field(schema, "steward_deck_len",     viz::all_public({}, n_players));
  viz::declare_field(schema, "diplomat_deck_len",    viz::all_public({}, n_players));
  viz::declare_field(schema, "daimyo_card_id",       viz::all_public({}, n_players));
  viz::declare_field(schema, "unused_box_belief_len",viz::all_public({}, n_players));
  viz::declare_field(schema, "pending_len",          viz::all_public({}, n_players));
  viz::declare_field(schema, "eor_bridge_idx",       viz::all_public({}, n_players));
  viz::declare_field(schema, "eor_garden_sub",       viz::all_public({}, n_players));
  viz::declare_field(schema, "eor_turn_idx",         viz::all_public({}, n_players));

  viz::declare_field(schema, "turn_order",         viz::all_public({n_players}, n_players));
  viz::declare_field(schema, "draft_res_card",     viz::all_public({kMaxDraftPairs}, n_players));
  viz::declare_field(schema, "draft_act_card",     viz::all_public({kMaxDraftPairs}, n_players));
  viz::declare_field(schema, "draft_taken_by",     viz::all_public({kMaxDraftPairs}, n_players));
  viz::declare_field(schema, "bridge_dice",        viz::all_public({kNumBridges, kMaxDicePerBridge}, n_players));
  viz::declare_field(schema, "bridge_count",       viz::all_public({kNumBridges}, n_players));
  viz::declare_field(schema, "bridge_single_right_mask", viz::all_public({}, n_players));
  viz::declare_field(schema, "action_space_dice",  viz::all_public({kNumMainBoardRegularSpaces, kMaxActionSpaceStack}, n_players));
  viz::declare_field(schema, "action_space_count", viz::all_public({kNumMainBoardRegularSpaces}, n_players));
  viz::declare_field(schema, "well_dice",          viz::all_public({kMaxWellDice}, n_players));
  viz::declare_field(schema, "steward_slots",      viz::all_public({3}, n_players));
  viz::declare_field(schema, "diplomat_slots",     viz::all_public({2}, n_players));
  viz::declare_field(schema, "daimyo_slot_owner",  viz::all_public({3}, n_players));
  viz::declare_field(schema, "courtiers_in_room",  viz::all_public({kNumCastleRooms, n_players}, n_players));
  viz::declare_field(schema, "die_tile_ids",       viz::all_public({kNumDieTiles}, n_players));
  viz::declare_field(schema, "yard_tile_ids",      viz::all_public({kNumYardTileSlots}, n_players));
  viz::declare_field(schema, "yard_tile_sides",    viz::all_public({kNumYardTileSlots}, n_players));
  viz::declare_field(schema, "yard_warriors",      viz::all_public({kNumTrainingYards, n_players}, n_players));
  viz::declare_field(schema, "garden_card_ids",    viz::all_public({kNumGardenSlots}, n_players));
  viz::declare_field(schema, "garden_occupants",   viz::all_public({kNumGardenSlots}, n_players));
  viz::declare_field(schema, "pending_kind",       viz::all_public({kMaxPendingFrames}, n_players));
  viz::declare_field(schema, "pending_player",     viz::all_public({kMaxPendingFrames}, n_players));
  viz::declare_field(schema, "pending_params",     viz::all_public({kMaxPendingFrames, 3}, n_players));

  viz::declare_field(schema, "player_food",                      viz::all_public({n_players}, n_players));
  viz::declare_field(schema, "player_iron",                      viz::all_public({n_players}, n_players));
  viz::declare_field(schema, "player_pearl",                     viz::all_public({n_players}, n_players));
  viz::declare_field(schema, "player_seals",                     viz::all_public({n_players}, n_players));
  viz::declare_field(schema, "player_coins",                     viz::all_public({n_players}, n_players));
  viz::declare_field(schema, "player_vp_during_game",            viz::all_public({n_players}, n_players));
  viz::declare_field(schema, "player_final_vp",                  viz::all_public({n_players}, n_players));
  viz::declare_field(schema, "player_courtiers_supply",          viz::all_public({n_players}, n_players));
  viz::declare_field(schema, "player_gardeners_supply",          viz::all_public({n_players}, n_players));
  viz::declare_field(schema, "player_warriors_supply",           viz::all_public({n_players}, n_players));
  viz::declare_field(schema, "player_action_card_kind",          viz::all_public({n_players}, n_players));
  viz::declare_field(schema, "player_action_card_id",            viz::all_public({n_players}, n_players));
  viz::declare_field(schema, "player_decree_mask",               viz::all_public({n_players}, n_players));
  viz::declare_field(schema, "player_lantern_counts",            viz::all_public({n_players, kNumLanternTypes}, n_players));
  viz::declare_field(schema, "player_lantern_card_count",        viz::all_public({n_players}, n_players));
  viz::declare_field(schema, "player_unknown_lantern_by_group",  viz::all_public({n_players, kNumBeliefCardGroups}, n_players));
  viz::declare_field(schema, "player_lantern_public_cards",      viz::all_public({n_players, kMaxLanternCards}, n_players));
  viz::declare_field(schema, "player_domain_dice",               viz::all_public({n_players, kNumColors}, n_players));
  viz::declare_field(schema, "player_domain_row_used_die",       viz::all_public({n_players, kNumColors}, n_players));
  viz::declare_field(schema, "player_domain_row_used_bonus",     viz::all_public({n_players, kNumColors}, n_players));
  viz::declare_field(schema, "player_passage_pos",               viz::all_public({n_players}, n_players));
  viz::declare_field(schema, "player_passage_prio",              viz::all_public({n_players}, n_players));
  viz::declare_field(schema, "player_seal_exchange_flags",       viz::all_public({n_players}, n_players));
  viz::declare_field(schema, "player_seals_exchanged_this_turn", viz::all_public({n_players}, n_players));

  viz::declare_field(schema, "steward_deck",                     viz::all_hidden({kMaxStewardDeck}, n_players));
  viz::declare_field(schema, "diplomat_deck",                    viz::all_hidden({kMaxDiplomatDeck}, n_players));
  viz::declare_field(schema, "unused_daimyo_cards",              viz::all_hidden({kMaxUnusedDaimyo}, n_players));
  viz::declare_field(schema, "unused_box_belief_cards",          viz::all_hidden({kMaxUnusedBoxBeliefCards}, n_players));
  viz::declare_field(schema, "unused_plant_gardens",             viz::all_hidden({kMaxUnusedGardensPerKind}, n_players));
  viz::declare_field(schema, "unused_rock_gardens",              viz::all_hidden({kMaxUnusedGardensPerKind}, n_players));
  viz::declare_field(schema, "unused_yard_tiles",                viz::all_hidden({kMaxUnusedYardTiles}, n_players));
  viz::declare_field(schema, "player_lantern_hidden_true_cards", viz::all_hidden({n_players, kMaxLanternCards}, n_players));

  if (static_cast<int>(schema.fields.size()) != TheWhiteCastleState::kNumSchemaFields) {
    throw std::logic_error("TheWhiteCastleState::build_schema: field count mismatch");
  }
  return schema;
}

template <typename T>
void fisher_yates_shuffle_ptr(T* ptr, int count, std::mt19937_64& rng) {
  for (int i = count - 1; i > 0; --i) {
    const int j = static_cast<int>(rng() % static_cast<std::uint64_t>(i + 1));
    std::swap(ptr[i], ptr[j]);
  }
}

template <typename Seq>
void fisher_yates_shuffle(Seq& seq, int count, std::mt19937_64& rng) {
  fisher_yates_shuffle_ptr(seq.data(), count, rng);
}

}  // namespace

const viz::VisibilitySchema& TheWhiteCastleState::schema_for_players(int num_players) {
  static const std::array<viz::VisibilitySchema, 3> kSchemas = {
      build_schema(2),
      build_schema(3),
      build_schema(4),
  };
  if (num_players < kMinPlayers || num_players > kMaxPlayers) {
    throw std::invalid_argument(
        "TheWhiteCastleState::schema_for_players: num_players out of [2, 4]: " +
        std::to_string(num_players));
  }
  return kSchemas[static_cast<std::size_t>(num_players - kMinPlayers)];
}

TheWhiteCastleState::TheWhiteCastleState(int num_players, bool restrict_res4_cfg)
    : restrict_res4(restrict_res4_cfg ? 1 : 0), num_players_(num_players) {
  if (num_players_ < kMinPlayers || num_players_ > kMaxPlayers) {
    throw std::invalid_argument(
        "TheWhiteCastleState: num_players must be in [2, 4], got " +
        std::to_string(num_players_));
  }
  reset_with_seed(0xC0FFEEu);
}

void TheWhiteCastleState::clear_all_pods() noexcept {
  phase = Phase::kPhaseDraft;
  round = 1;
  turns_taken_in_round = 0;
  current_player_ = 0;
  game_first_player_ = 0;
  terminal_ = false;
  winner_ = -1;
  winner_mask = 0;
  next_passage_prio = 0;
  draft_step = 0;
  well_dice_count = 0;
  steward_deck_len = 0;
  diplomat_deck_len = 0;
  daimyo_card_id = 0;
  unused_box_belief_len = 0;
  pending_len = 0;
  eor_bridge_idx = 0;
  eor_garden_sub = 0;
  eor_turn_idx = 0;

  turn_order.fill(-1);
  for (auto& dp : draft_pairs) dp = DraftPair{};
  for (auto& bd : bridge_dice) bd.fill(0);
  bridge_count.fill(0);
  bridge_single_right_mask = 0;
  for (auto& sp : action_space_dice) sp.fill(kEmptyDie);
  action_space_count.fill(0);
  well_dice.fill(kEmptyDie);

  steward_slots.fill(0);
  diplomat_slots.fill(0);
  daimyo_slot_owner.fill(-1);
  for (auto& r : courtiers_in_room) r.fill(0);
  die_tile_ids.fill(0);
  yard_tile_ids.fill(0);
  yard_tile_sides = {0, 1, 0, 1};
  for (auto& yw : yard_warriors) yw.fill(0);
  garden_card_ids.fill(0);
  garden_occupants.fill(0);
  for (auto& pf : pending) pf = PendingFrame{};

  for (auto& ps : players) {
    ps = PlayerState{};
    ps.lantern_public_cards.fill(kLanternSlotEmpty);
    ps.lantern_hidden_true_cards.fill(kLanternSlotEmpty);
  }
  final_vp.fill(0);

  steward_deck.fill(0);
  diplomat_deck.fill(0);
  unused_daimyo_cards.fill(0);
  unused_box_belief_cards.fill(kLanternSlotEmpty);
  unused_plant_gardens.fill(0);
  unused_rock_gardens.fill(0);
  unused_yard_tiles.fill(0);
}

void TheWhiteCastleState::reset_with_seed(std::uint64_t seed) {
  IGameState::reset_step_count_base();
  const std::int8_t keep_restrict = restrict_res4;
  clear_all_pods();
  restrict_res4 = keep_restrict;

  std::mt19937_64 rng(seed);

  // 1 & 2. 1F Steward & 2F Diplomat cards (remove ♦ in 2P; reshuffle only if all 5 castle dark clans match)
  std::vector<int> s_pool;
  s_pool.reserve(kNumStewardCards);
  for (const auto& sc : steward_cards()) {
    if (num_players_ == 2 && sc.remove_in_2p) continue;
    s_pool.push_back(sc.id);
  }
  std::vector<int> d_pool;
  d_pool.reserve(kNumDiplomatCards);
  for (const auto& dc : diplomat_cards()) {
    if (num_players_ == 2 && dc.remove_in_2p) continue;
    d_pool.push_back(dc.id);
  }
  do {
    fisher_yates_shuffle(s_pool, static_cast<int>(s_pool.size()), rng);
    fisher_yates_shuffle(d_pool, static_cast<int>(d_pool.size()), rng);
  } while (steward_card(s_pool[0]).dark_clan == steward_card(s_pool[1]).dark_clan &&
           steward_card(s_pool[1]).dark_clan == steward_card(s_pool[2]).dark_clan &&
           steward_card(s_pool[0]).dark_clan == diplomat_card(d_pool[0]).dark_clan &&
           diplomat_card(d_pool[0]).dark_clan == diplomat_card(d_pool[1]).dark_clan);
  for (std::size_t i = 0; i < 3; ++i) steward_slots[i] = static_cast<std::int8_t>(s_pool[i]);
  steward_deck_len = static_cast<std::int8_t>(
      std::min<int>(static_cast<int>(s_pool.size()) - 3, kMaxStewardDeck));
  for (int i = 0; i < steward_deck_len && i < kMaxStewardDeck; ++i) {
    steward_deck[static_cast<std::size_t>(i)] =
        static_cast<std::int8_t>(s_pool[static_cast<std::size_t>(3 + i)]);
  }
  for (std::size_t i = 0; i < 2; ++i) diplomat_slots[i] = static_cast<std::int8_t>(d_pool[i]);
  diplomat_deck_len = static_cast<std::int8_t>(
      std::min<int>(static_cast<int>(d_pool.size()) - 2, kMaxDiplomatDeck));
  for (int i = 0; i < diplomat_deck_len && i < kMaxDiplomatDeck; ++i) {
    diplomat_deck[static_cast<std::size_t>(i)] =
        static_cast<std::int8_t>(d_pool[static_cast<std::size_t>(2 + i)]);
  }

  // 3. 3F Daimyo card (1 active, 8 unused in hidden pool)
  std::array<int, kNumDaimyoCards> dm_pool{{1, 2, 3, 4, 5, 6, 7, 8, 9}};
  fisher_yates_shuffle(dm_pool, kNumDaimyoCards, rng);
  daimyo_card_id = static_cast<std::int8_t>(dm_pool[0]);
  for (std::size_t i = 0; i < kMaxUnusedDaimyo; ++i) {
    unused_daimyo_cards[i] = static_cast<std::int8_t>(dm_pool[i + 1]);
  }

  // 4. 15 Die Tiles: slots 0..2 get 1R+1B+1W; slots 3..12 avoid monochrome rooms; 13..14 in Well
  const int top_r = 1 + static_cast<int>(rng() % 5ULL);
  const int top_b = 6 + static_cast<int>(rng() % 5ULL);
  const int top_w = 11 + static_cast<int>(rng() % 5ULL);
  std::array<int, 3> top_three{{top_r, top_b, top_w}};
  fisher_yates_shuffle(top_three, 3, rng);
  for (std::size_t i = 0; i < 3; ++i) die_tile_ids[i] = static_cast<std::int8_t>(top_three[i]);

  std::vector<int> rem_tiles;
  rem_tiles.reserve(12);
  for (int tid = 1; tid <= kNumDieTiles; ++tid) {
    if (tid != top_r && tid != top_b && tid != top_w) rem_tiles.push_back(tid);
  }
  const auto& slot_defs = die_tile_slots();
  auto would_be_monochrome = [&](int s_idx, DieColor cand_color) noexcept {
    const CastleRoomId room = slot_defs[static_cast<std::size_t>(s_idx)].room;
    for (int o = 0; o < kNumCastleDieSlots; ++o) {
      if (o == s_idx || slot_defs[static_cast<std::size_t>(o)].room != room) continue;
      const int otid = die_tile_ids[static_cast<std::size_t>(o)];
      if (otid <= 0 || die_tile(otid).front_color != cand_color) return false;
    }
    return true;
  };
  for (;;) {
    for (std::size_t s = 3; s < kNumDieTiles; ++s) die_tile_ids[s] = 0;
    fisher_yates_shuffle(rem_tiles, static_cast<int>(rem_tiles.size()), rng);
    std::array<int, 2> well_left{{0, 0}};
    int well_n = 0;
    int placed_rooms = 0;
    bool ok = true;
    for (int tid : rem_tiles) {
      if (placed_rooms == 10) {
        well_left[static_cast<std::size_t>(well_n++)] = tid;
        continue;
      }
      const DieColor col = die_tile(tid).front_color;
      int chosen = -1;
      for (int s = 3; s < kNumCastleDieSlots; ++s) {
        if (die_tile_ids[static_cast<std::size_t>(s)] == 0 && !would_be_monochrome(s, col)) {
          chosen = s;
          break;
        }
      }
      if (chosen < 0) {
        ok = false;
        break;
      }
      die_tile_ids[static_cast<std::size_t>(chosen)] = static_cast<std::int8_t>(tid);
      ++placed_rooms;
    }
    if (ok && placed_rooms == 10 && well_n == 2) {
      die_tile_ids[13] = static_cast<std::int8_t>(well_left[0]);
      die_tile_ids[14] = static_cast<std::int8_t>(well_left[1]);
      break;
    }
  }

  // 5. 8 Yard Tiles -> draw 4 (slots 0,2 Blue/Front; slots 1,3 Yellow/Back)
  std::array<int, kNumYardTiles> yt_pool{{1, 2, 3, 4, 5, 6, 7, 8}};
  fisher_yates_shuffle(yt_pool, kNumYardTiles, rng);
  for (std::size_t i = 0; i < kNumYardTileSlots; ++i) {
    yard_tile_ids[i] = static_cast<std::int8_t>(yt_pool[i]);
  }
  yard_tile_sides = {0, 1, 0, 1};
  for (std::size_t i = 0; i < kMaxUnusedYardTiles; ++i) {
    unused_yard_tiles[i] = static_cast<std::int8_t>(yt_pool[kNumYardTileSlots + i]);
  }

  // 6. 5 Plant Gardens (#1..#5) & 5 Rock Gardens (#6..#10) -> 3 of each under Red/Black/White
  std::array<int, 5> plant_pool{{1, 2, 3, 4, 5}};
  std::array<int, 5> rock_pool{{6, 7, 8, 9, 10}};
  fisher_yates_shuffle(plant_pool, 5, rng);
  fisher_yates_shuffle(rock_pool, 5, rng);
  for (int b = 0; b < kNumBridges; ++b) {
    garden_card_ids[static_cast<std::size_t>(b * 2)] =
        static_cast<std::int8_t>(rock_pool[static_cast<std::size_t>(b)]);
    garden_card_ids[static_cast<std::size_t>(b * 2 + 1)] =
        static_cast<std::int8_t>(plant_pool[static_cast<std::size_t>(b)]);
  }
  for (std::size_t i = 0; i < kMaxUnusedGardensPerKind; ++i) {
    unused_plant_gardens[i] = static_cast<std::int8_t>(plant_pool[3 + i]);
    unused_rock_gardens[i] = static_cast<std::int8_t>(rock_pool[3 + i]);
  }

  // 7. N + 1 Draft Pairs (Starting Resource + Starting Action); leftover in hidden box pool
  std::vector<int> res_pool;
  res_pool.reserve(kNumStartingResourceCards);
  for (const auto& rc : starting_resource_cards()) {
    if (restrict_res4 != 0 && rc.restricted_removed) continue;
    res_pool.push_back(rc.id);
  }
  std::array<int, kNumStartingActionCardsTotal> act_pool{{1, 1, 2, 2, 3, 3}};
  fisher_yates_shuffle(res_pool, static_cast<int>(res_pool.size()), rng);
  fisher_yates_shuffle(act_pool, kNumStartingActionCardsTotal, rng);

  const int num_pairs = draft_pair_count(num_players_);
  for (int k = 0; k < num_pairs; ++k) {
    const auto ku = static_cast<std::size_t>(k);
    draft_pairs[ku] = DraftPair{
        static_cast<std::int8_t>(res_pool[ku]),
        static_cast<std::int8_t>(act_pool[ku]),
        -1,
    };
  }
  int box_n = 0;
  for (std::size_t k = static_cast<std::size_t>(num_pairs); k < res_pool.size(); ++k) {
    const int cls = card_to_belief_class(ActionCardKind::kStartingResource, res_pool[k]);
    if (cls >= 0 && box_n < kMaxUnusedBoxBeliefCards) {
      unused_box_belief_cards[static_cast<std::size_t>(box_n++)] =
          static_cast<std::int8_t>(cls);
    }
  }
  for (int k = num_pairs; k < kNumStartingActionCardsTotal; ++k) {
    const int cls = card_to_belief_class(
        ActionCardKind::kStartingAction, act_pool[static_cast<std::size_t>(k)]);
    if (cls >= 0 && box_n < kMaxUnusedBoxBeliefCards) {
      unused_box_belief_cards[static_cast<std::size_t>(box_n++)] =
          static_cast<std::int8_t>(cls);
    }
  }
  unused_box_belief_len = static_cast<std::int8_t>(box_n);

  // 8. Random Round 1 turn_order & reverse-stacked passage_prio at space 0
  const int n_players_clamped = std::clamp(num_players_, 0, kMaxPlayers);
  for (int i = 0; i < n_players_clamped; ++i) {
    turn_order[static_cast<std::size_t>(i)] = static_cast<std::int8_t>(i);
  }
  fisher_yates_shuffle(turn_order, n_players_clamped, rng);
  game_first_player_ = turn_order[0];
  next_passage_prio = 0;
  for (int i = n_players_clamped - 1; i >= 0; --i) {
    const int p = turn_order[static_cast<std::size_t>(i)];
    players[static_cast<std::size_t>(p)].passage_pos = 0;
    players[static_cast<std::size_t>(p)].passage_prio = ++next_passage_prio;
  }

  // 9. Roll Round 1 bridge dice (3 * (N + 1) sorted ascending) & start PHASE_DRAFT
  round = 1;
  turns_taken_in_round = 0;
  roll_round_bridges(rng);

  phase = Phase::kPhaseDraft;
  draft_step = 0;
  current_player_ = turn_order[static_cast<std::size_t>(num_players_ - 1)];
  push_pending(PendingKind::kPendDraftPickPair, current_player_);

  viz::init_viz(*this, schema_ref());
}

void TheWhiteCastleState::push_pending(PendingKind kind, int player,
                                       int p0, int p1, int p2) {
  if (pending_len >= kMaxPendingFrames) {
    throw std::overflow_error("TheWhiteCastleState::push_pending: pending stack overflow");
  }
  pending[static_cast<std::size_t>(pending_len++)] = PendingFrame{
      static_cast<std::int8_t>(kind),
      static_cast<std::int8_t>(player),
      {{static_cast<std::int8_t>(p0), static_cast<std::int8_t>(p1),
        static_cast<std::int8_t>(p2)}},
  };
}

PendingFrame TheWhiteCastleState::pop_pending() {
  if (pending_len <= 0) {
    throw std::underflow_error("TheWhiteCastleState::pop_pending: empty pending stack");
  }
  const auto idx = static_cast<std::size_t>(--pending_len);
  const PendingFrame out = pending[idx];
  pending[idx] = PendingFrame{};
  return out;
}

const PendingFrame& TheWhiteCastleState::top_pending() const {
  if (pending_len <= 0) {
    throw std::underflow_error("TheWhiteCastleState::top_pending: empty pending stack");
  }
  return pending[static_cast<std::size_t>(pending_len - 1)];
}

void TheWhiteCastleState::reset_turn_locks(int player) noexcept {
  if (player < 0 || player >= num_players_) return;
  auto& ps = players[static_cast<std::size_t>(player)];
  ps.domain_row_used_die.fill(0);
  ps.domain_row_used_bonus.fill(0);
  ps.seal_exchange_flags = 0;
  ps.seals_exchanged_this_turn = 0;
}

void TheWhiteCastleState::advance_passage_of_time(int player, int new_pos) noexcept {
  if (player < 0 || player >= num_players_) return;
  const int clamped = std::clamp(new_pos, 0, kMaxPassagePos);
  auto& ps = players[static_cast<std::size_t>(player)];
  if (clamped != ps.passage_pos) {
    ps.passage_pos = static_cast<std::int8_t>(clamped);
    ps.passage_prio = ++next_passage_prio;
  }
}

void TheWhiteCastleState::reorder_turn_order_from_passage() noexcept {
  std::array<int, kMaxPlayers> order{{0, 1, 2, 3}};
  const int n = std::clamp(num_players_, 0, kMaxPlayers);
  auto comes_before = [&](int a, int b) noexcept {
    const auto& pa = players[static_cast<std::size_t>(a)];
    const auto& pb = players[static_cast<std::size_t>(b)];
    if (pa.passage_pos != pb.passage_pos) return pa.passage_pos > pb.passage_pos;
    if (pa.passage_prio != pb.passage_prio) return pa.passage_prio > pb.passage_prio;
    return a < b;
  };
  for (int i = 1; i < n; ++i) {
    const int key = order[static_cast<std::size_t>(i)];
    int j = i - 1;
    while (j >= 0 && comes_before(key, order[static_cast<std::size_t>(j)])) {
      order[static_cast<std::size_t>(j + 1)] = order[static_cast<std::size_t>(j)];
      --j;
    }
    order[static_cast<std::size_t>(j + 1)] = key;
  }
  turn_order.fill(-1);
  for (int i = 0; i < n; ++i) {
    turn_order[static_cast<std::size_t>(i)] =
        static_cast<std::int8_t>(order[static_cast<std::size_t>(i)]);
  }
}

void TheWhiteCastleState::roll_round_bridges(std::mt19937_64& rng) noexcept {
  bridge_single_right_mask = 0;
  const int cnt = std::clamp(dice_per_bridge(num_players_), 0, kMaxDicePerBridge);
  for (int b = 0; b < kNumBridges; ++b) {
    const auto bu = static_cast<std::size_t>(b);
    bridge_dice[bu].fill(0);
    bridge_count[bu] = static_cast<std::int8_t>(cnt);
    for (int i = 0; i < cnt; ++i) {
      const auto val = static_cast<std::int8_t>(1 + (rng() % 6ULL));
      int j = i - 1;
      while (j >= 0 && bridge_dice[bu][static_cast<std::size_t>(j)] > val) {
        bridge_dice[bu][static_cast<std::size_t>(j + 1)] =
            bridge_dice[bu][static_cast<std::size_t>(j)];
        --j;
      }
      bridge_dice[bu][static_cast<std::size_t>(j + 1)] = val;
    }
  }
}

std::int8_t TheWhiteCastleState::take_bridge_die(int bridge, bool from_right) {
  if (bridge < 0 || bridge >= kNumBridges) {
    throw std::out_of_range("TheWhiteCastleState::take_bridge_die: invalid bridge");
  }
  const auto bu = static_cast<std::size_t>(bridge);
  const int cnt = bridge_count[bu];
  if (cnt <= 0) {
    throw std::underflow_error("TheWhiteCastleState::take_bridge_die: empty bridge");
  }
  int val = 0;
  if (from_right) {
    val = bridge_dice[bu][static_cast<std::size_t>(cnt - 1)];
    bridge_dice[bu][static_cast<std::size_t>(cnt - 1)] = 0;
  } else {
    val = bridge_dice[bu][0];
    for (int i = 0; i + 1 < cnt; ++i) {
      bridge_dice[bu][static_cast<std::size_t>(i)] =
          bridge_dice[bu][static_cast<std::size_t>(i + 1)];
    }
    bridge_dice[bu][static_cast<std::size_t>(cnt - 1)] = 0;
  }
  if (cnt == 2) {
    if (!from_right) {
      bridge_single_right_mask |= static_cast<std::uint8_t>(1u << bridge);
    } else {
      bridge_single_right_mask &= static_cast<std::uint8_t>(~(1u << bridge));
    }
  } else if (cnt == 1) {
    bridge_single_right_mask &= static_cast<std::uint8_t>(~(1u << bridge));
  }
  --bridge_count[bu];
  return encode_die(static_cast<DieColor>(bridge), val);
}

int TheWhiteCastleState::draw_steward_card() noexcept {
  if (steward_deck_len <= 0) return 0;
  const int cid = steward_deck[0];
  for (int i = 0; i + 1 < steward_deck_len; ++i) {
    steward_deck[static_cast<std::size_t>(i)] =
        steward_deck[static_cast<std::size_t>(i + 1)];
  }
  steward_deck[static_cast<std::size_t>(--steward_deck_len)] = 0;
  return cid;
}

int TheWhiteCastleState::draw_diplomat_card() noexcept {
  if (diplomat_deck_len <= 0) return 0;
  const int cid = diplomat_deck[0];
  for (int i = 0; i + 1 < diplomat_deck_len; ++i) {
    diplomat_deck[static_cast<std::size_t>(i)] =
        diplomat_deck[static_cast<std::size_t>(i + 1)];
  }
  diplomat_deck[static_cast<std::size_t>(--diplomat_deck_len)] = 0;
  return cid;
}

void TheWhiteCastleState::add_decree_to_lantern(int player, int decree_id) {
  if (player < 0 || player >= num_players_ || decree_id <= 0 || decree_id > kNumDecreeCards) {
    return;
  }
  auto& ps = players[static_cast<std::size_t>(player)];
  const auto bit = static_cast<std::uint8_t>(1u << (decree_id - 1));
  if ((ps.decree_mask & bit) == 0) {
    ps.decree_mask = static_cast<std::uint8_t>(ps.decree_mask | bit);
    const LanternRewardIdx r_idx = decree_card(decree_id).lantern_reward;
    ++ps.lantern_counts[static_cast<std::size_t>(r_idx)];
  }
}

void TheWhiteCastleState::add_known_lantern_card(int player, ActionCardKind kind, int card_id) {
  if (player < 0 || player >= num_players_) {
    throw std::out_of_range("TheWhiteCastleState::add_known_lantern_card: bad player");
  }
  if (kind == ActionCardKind::kDecree) {
    add_decree_to_lantern(player, card_id);
    return;
  }
  auto& ps = players[static_cast<std::size_t>(player)];
  LanternRewardIdx back_rew = kLanternCoin;
  switch (kind) {
    case ActionCardKind::kStartingResource:
      back_rew = starting_resource_card(card_id).back_lantern;
      break;
    case ActionCardKind::kStartingAction:
      back_rew = starting_action_card(card_id).back_lantern;
      break;
    case ActionCardKind::kSteward:
      back_rew = steward_card(card_id).back_lantern;
      break;
    case ActionCardKind::kDiplomat:
      back_rew = diplomat_card(card_id).back_lantern;
      break;
    default:
      return;
  }
  ++ps.lantern_counts[static_cast<std::size_t>(back_rew)];
  const int cls = card_to_belief_class(kind, card_id);
  if (cls >= 0 && ps.lantern_card_count < kMaxLanternCards) {
    const auto slot = static_cast<std::size_t>(ps.lantern_card_count++);
    ps.lantern_public_cards[slot] = static_cast<std::int8_t>(cls);
    ps.lantern_hidden_true_cards[slot] = static_cast<std::int8_t>(cls);
  }
}

void TheWhiteCastleState::add_unknown_lantern_card(int player, BeliefCardGroup group,
                                                   bool also_add_lantern_count) {
  if (player < 0 || player >= num_players_) {
    throw std::out_of_range("TheWhiteCastleState::add_unknown_lantern_card: bad player");
  }
  auto& ps = players[static_cast<std::size_t>(player)];
  if (ps.lantern_card_count >= kMaxLanternCards) {
    throw std::overflow_error("TheWhiteCastleState::add_unknown_lantern_card: lantern full");
  }
  const auto slot = static_cast<std::size_t>(ps.lantern_card_count++);
  ps.lantern_public_cards[slot] = encode_unknown_lantern_group(group);
  ps.lantern_hidden_true_cards[slot] = kLanternSlotEmpty;
  ++ps.unknown_lantern_by_group[static_cast<std::size_t>(group)];
  if (also_add_lantern_count) {
    const LanternRewardIdx r_idx = belief_group_lantern_reward(group);
    ++ps.lantern_counts[static_cast<std::size_t>(r_idx)];
  }
}

void TheWhiteCastleState::randomize_unseen(int /*observer*/, std::mt19937_64& rng) {
  std::array<int, kNumBeliefCardClasses> pool{};
  for (int cls = 0; cls < kNumBeliefCardClasses; ++cls) {
    pool[static_cast<std::size_t>(cls)] = belief_class_pool_copies(cls, num_players_);
  }
  auto consume_cls = [&](int cls) noexcept {
    if (cls >= 0 && cls < kNumBeliefCardClasses && pool[static_cast<std::size_t>(cls)] > 0) {
      --pool[static_cast<std::size_t>(cls)];
    }
  };

  for (int cid : steward_slots) {
    if (cid > 0) consume_cls(card_to_belief_class(ActionCardKind::kSteward, cid));
  }
  for (int cid : diplomat_slots) {
    if (cid > 0) consume_cls(card_to_belief_class(ActionCardKind::kDiplomat, cid));
  }
  for (const auto& dp : draft_pairs) {
    if (dp.taken_by < 0) {
      if (dp.res_card_id > 0) {
        consume_cls(card_to_belief_class(ActionCardKind::kStartingResource, dp.res_card_id));
      }
      if (dp.act_card_id > 0) {
        consume_cls(card_to_belief_class(ActionCardKind::kStartingAction, dp.act_card_id));
      }
    }
  }
  for (int p = 0; p < num_players_; ++p) {
    auto& ps = players[static_cast<std::size_t>(p)];
    if (ps.action_card_kind != ActionCardKind::kNone && ps.action_card_id > 0) {
      consume_cls(card_to_belief_class(ps.action_card_kind, ps.action_card_id));
    }
    ps.lantern_hidden_true_cards.fill(kLanternSlotEmpty);
    for (int k = 0; k < ps.lantern_card_count && k < kMaxLanternCards; ++k) {
      const std::int8_t pub = ps.lantern_public_cards[static_cast<std::size_t>(k)];
      if (pub >= 0 && pub < kNumBeliefCardClasses) {
        consume_cls(pub);
        ps.lantern_hidden_true_cards[static_cast<std::size_t>(k)] = pub;
      }
    }
  }

  std::array<std::vector<int>, kNumBeliefCardGroups> unseen_grp;
  std::array<std::size_t, kNumBeliefCardGroups> cursor{};
  for (int cls = 0; cls < kNumBeliefCardClasses; ++cls) {
    const auto g = static_cast<std::size_t>(belief_class_group(cls));
    for (int c = 0; c < pool[static_cast<std::size_t>(cls)]; ++c) {
      unseen_grp[g].push_back(cls);
    }
  }
  for (auto& vec : unseen_grp) {
    fisher_yates_shuffle(vec, static_cast<int>(vec.size()), rng);
  }

  steward_deck.fill(0);
  for (int i = 0; i < steward_deck_len && cursor[0] < unseen_grp[0].size(); ++i) {
    ActionCardKind kind = ActionCardKind::kNone;
    int cid = 0;
    belief_class_to_card(unseen_grp[0][cursor[0]++], kind, cid);
    steward_deck[static_cast<std::size_t>(i)] = static_cast<std::int8_t>(cid);
  }

  diplomat_deck.fill(0);
  for (int i = 0; i < diplomat_deck_len && cursor[1] < unseen_grp[1].size(); ++i) {
    ActionCardKind kind = ActionCardKind::kNone;
    int cid = 0;
    belief_class_to_card(unseen_grp[1][cursor[1]++], kind, cid);
    diplomat_deck[static_cast<std::size_t>(i)] = static_cast<std::int8_t>(cid);
  }

  for (int p = 0; p < num_players_; ++p) {
    auto& ps = players[static_cast<std::size_t>(p)];
    for (int k = 0; k < ps.lantern_card_count && k < kMaxLanternCards; ++k) {
      const std::int8_t pub = ps.lantern_public_cards[static_cast<std::size_t>(k)];
      if (is_unknown_lantern_group(pub)) {
        const auto g = static_cast<std::size_t>(decode_unknown_lantern_group(pub));
        if (cursor[g] < unseen_grp[g].size()) {
          ps.lantern_hidden_true_cards[static_cast<std::size_t>(k)] =
              static_cast<std::int8_t>(unseen_grp[g][cursor[g]++]);
        }
      }
    }
  }

  std::vector<int> box_left;
  for (std::size_t g = 0; g < kNumBeliefCardGroups; ++g) {
    while (cursor[g] < unseen_grp[g].size()) box_left.push_back(unseen_grp[g][cursor[g]++]);
  }
  fisher_yates_shuffle(box_left, static_cast<int>(box_left.size()), rng);
  unused_box_belief_cards.fill(kLanternSlotEmpty);
  const int n_box = std::min<int>(static_cast<int>(box_left.size()), kMaxUnusedBoxBeliefCards);
  for (int i = 0; i < n_box; ++i) {
    unused_box_belief_cards[static_cast<std::size_t>(i)] =
        static_cast<std::int8_t>(box_left[static_cast<std::size_t>(i)]);
  }

  std::vector<int> rem_dm;
  for (int id = 1; id <= kNumDaimyoCards; ++id) {
    if (id != daimyo_card_id) rem_dm.push_back(id);
  }
  fisher_yates_shuffle(rem_dm, static_cast<int>(rem_dm.size()), rng);
  unused_daimyo_cards.fill(0);
  for (std::size_t i = 0; i < rem_dm.size() && i < kMaxUnusedDaimyo; ++i) {
    unused_daimyo_cards[i] = static_cast<std::int8_t>(rem_dm[i]);
  }

  std::vector<int> rem_plant;
  std::vector<int> rem_rock;
  for (int id = 1; id <= 5; ++id) {
    if (std::find(garden_card_ids.begin(), garden_card_ids.end(), id) == garden_card_ids.end()) {
      rem_plant.push_back(id);
    }
  }
  for (int id = 6; id <= 10; ++id) {
    if (std::find(garden_card_ids.begin(), garden_card_ids.end(), id) == garden_card_ids.end()) {
      rem_rock.push_back(id);
    }
  }
  fisher_yates_shuffle(rem_plant, static_cast<int>(rem_plant.size()), rng);
  fisher_yates_shuffle(rem_rock, static_cast<int>(rem_rock.size()), rng);
  unused_plant_gardens.fill(0);
  unused_rock_gardens.fill(0);
  for (std::size_t i = 0; i < rem_plant.size() && i < kMaxUnusedGardensPerKind; ++i) {
    unused_plant_gardens[i] = static_cast<std::int8_t>(rem_plant[i]);
  }
  for (std::size_t i = 0; i < rem_rock.size() && i < kMaxUnusedGardensPerKind; ++i) {
    unused_rock_gardens[i] = static_cast<std::int8_t>(rem_rock[i]);
  }

  std::vector<int> rem_yt;
  for (int id = 1; id <= kNumYardTiles; ++id) {
    if (std::find(yard_tile_ids.begin(), yard_tile_ids.end(), id) == yard_tile_ids.end()) {
      rem_yt.push_back(id);
    }
  }
  fisher_yates_shuffle(rem_yt, static_cast<int>(rem_yt.size()), rng);
  unused_yard_tiles.fill(0);
  for (std::size_t i = 0; i < rem_yt.size() && i < kMaxUnusedYardTiles; ++i) {
    unused_yard_tiles[i] = static_cast<std::int8_t>(rem_yt[i]);
  }
}

void TheWhiteCastleState::randomize_unseen(int observer, std::uint64_t seed) {
  std::mt19937_64 rng(seed);
  randomize_unseen(observer, rng);
}

void TheWhiteCastleState::apply_snapshot(const TheWhiteCastleSnapshot& snap,
                                         std::uint64_t hidden_fill_seed) {
  if (snap.num_players < kMinPlayers || snap.num_players > kMaxPlayers) {
    throw std::invalid_argument("TheWhiteCastleState::apply_snapshot: invalid num_players");
  }
  IGameState::reset_step_count_base();
  num_players_ = snap.num_players;
  clear_all_pods();

  restrict_res4 = snap.restrict_res4 ? 1 : 0;
  phase = snap.phase;
  round = static_cast<std::int8_t>(std::clamp(snap.round, 1, kNumRounds));
  turns_taken_in_round = static_cast<std::int8_t>(snap.turns_taken_in_round);
  current_player_ = snap.current_player;
  game_first_player_ = snap.game_first_player;
  terminal_ = snap.terminal || (phase == Phase::kPhaseGameOver);

  for (int i = 0; i < num_players_; ++i) {
    turn_order[static_cast<std::size_t>(i)] = snap.turn_order[static_cast<std::size_t>(i)];
  }
  draft_pairs = snap.draft_pairs;
  draft_step = static_cast<std::int8_t>(snap.draft_step);

  for (int b = 0; b < kNumBridges; ++b) {
    const auto bu = static_cast<std::size_t>(b);
    const int n = std::min<int>(static_cast<int>(snap.bridge_dice[bu].size()), kMaxDicePerBridge);
    bridge_count[bu] = static_cast<std::int8_t>(n);
    for (int i = 0; i < n; ++i) {
      const auto val = static_cast<std::int8_t>(snap.bridge_dice[bu][static_cast<std::size_t>(i)]);
      int j = i - 1;
      while (j >= 0 && bridge_dice[bu][static_cast<std::size_t>(j)] > val) {
        bridge_dice[bu][static_cast<std::size_t>(j + 1)] =
            bridge_dice[bu][static_cast<std::size_t>(j)];
        --j;
      }
      bridge_dice[bu][static_cast<std::size_t>(j + 1)] = val;
    }
  }
  bridge_single_right_mask = snap.bridge_single_right_mask;
  for (int s = 0; s < kNumMainBoardRegularSpaces; ++s) {
    const auto su = static_cast<std::size_t>(s);
    const int n = std::min<int>(static_cast<int>(snap.action_space_dice[su].size()),
                                kMaxActionSpaceStack);
    action_space_count[su] = static_cast<std::int8_t>(n);
    for (int i = 0; i < n; ++i) {
      action_space_dice[su][static_cast<std::size_t>(i)] =
          static_cast<std::int8_t>(snap.action_space_dice[su][static_cast<std::size_t>(i)]);
    }
  }
  well_dice_count = static_cast<std::int8_t>(
      std::min<int>(static_cast<int>(snap.well_dice.size()), kMaxWellDice));
  for (int i = 0; i < well_dice_count; ++i) {
    well_dice[static_cast<std::size_t>(i)] =
        static_cast<std::int8_t>(snap.well_dice[static_cast<std::size_t>(i)]);
  }

  steward_slots = snap.steward_slots;
  diplomat_slots = snap.diplomat_slots;
  daimyo_card_id = static_cast<std::int8_t>(snap.daimyo_card_id);
  daimyo_slot_owner = snap.daimyo_slot_owner;
  courtiers_in_room = snap.courtiers_in_room;
  die_tile_ids = snap.die_tile_ids;
  yard_tile_ids = snap.yard_tile_ids;
  yard_tile_sides = snap.yard_tile_sides;
  yard_warriors = snap.yard_warriors;
  garden_card_ids = snap.garden_card_ids;
  garden_occupants = snap.garden_occupants;
  eor_bridge_idx = static_cast<std::int8_t>(snap.eor_bridge_idx);
  eor_garden_sub = static_cast<std::int8_t>(snap.eor_garden_sub);
  eor_turn_idx = static_cast<std::int8_t>(snap.eor_turn_idx);

  bool any_prio = false;
  std::int16_t max_prio = 0;
  std::array<int, kNumBeliefCardGroups> total_unk_grp{};
  for (int p = 0; p < num_players_; ++p) {
    const auto pu = static_cast<std::size_t>(p);
    players[pu] = snap.players[pu];
    auto& ps = players[pu];
    if (ps.lantern_card_count == 0) {
      ps.lantern_public_cards.fill(kLanternSlotEmpty);
      ps.lantern_hidden_true_cards.fill(kLanternSlotEmpty);
      for (int g = 0; g < kNumBeliefCardGroups; ++g) {
        const int cnt = ps.unknown_lantern_by_group[static_cast<std::size_t>(g)];
        for (int c = 0; c < cnt && ps.lantern_card_count < kMaxLanternCards; ++c) {
          ps.lantern_public_cards[static_cast<std::size_t>(ps.lantern_card_count++)] =
              encode_unknown_lantern_group(static_cast<BeliefCardGroup>(g));
        }
      }
    } else {
      for (std::size_t k = ps.lantern_card_count; k < kMaxLanternCards; ++k) {
        ps.lantern_public_cards[k] = kLanternSlotEmpty;
      }
      ps.unknown_lantern_by_group.fill(0);
      for (int k = 0; k < ps.lantern_card_count && k < kMaxLanternCards; ++k) {
        const std::int8_t v = ps.lantern_public_cards[static_cast<std::size_t>(k)];
        if (is_unknown_lantern_group(v)) {
          ++ps.unknown_lantern_by_group[static_cast<std::size_t>(decode_unknown_lantern_group(v))];
        }
      }
    }
    for (int g = 0; g < kNumBeliefCardGroups; ++g) {
      total_unk_grp[static_cast<std::size_t>(g)] +=
          ps.unknown_lantern_by_group[static_cast<std::size_t>(g)];
    }
    if (ps.passage_prio > 0) {
      any_prio = true;
      max_prio = std::max(max_prio, ps.passage_prio);
    }
  }
  if (!any_prio) {
    next_passage_prio = 0;
    for (int i = num_players_ - 1; i >= 0; --i) {
      const int p = turn_order[static_cast<std::size_t>(i)];
      if (p >= 0 && p < num_players_) {
        players[static_cast<std::size_t>(p)].passage_prio = ++next_passage_prio;
      }
    }
  } else {
    next_passage_prio = max_prio;
  }

  for (const auto& pf : snap.pending) {
    if (pending_len < kMaxPendingFrames) {
      pending[static_cast<std::size_t>(pending_len++)] = pf;
    }
  }

  std::array<int, kNumBeliefCardClasses> pool{};
  for (int cls = 0; cls < kNumBeliefCardClasses; ++cls) {
    pool[static_cast<std::size_t>(cls)] = belief_class_pool_copies(cls, num_players_);
  }
  auto sub_cls = [&](int cls) noexcept {
    if (cls >= 0 && cls < kNumBeliefCardClasses && pool[static_cast<std::size_t>(cls)] > 0) {
      --pool[static_cast<std::size_t>(cls)];
    }
  };
  for (int cid : steward_slots) if (cid > 0) sub_cls(card_to_belief_class(ActionCardKind::kSteward, cid));
  for (int cid : diplomat_slots) if (cid > 0) sub_cls(card_to_belief_class(ActionCardKind::kDiplomat, cid));
  int discarded_draft_cards = 0;
  for (const auto& dp : draft_pairs) {
    if (dp.taken_by < 0) {
      const int c_res = (dp.res_card_id > 0)
                            ? card_to_belief_class(ActionCardKind::kStartingResource, dp.res_card_id)
                            : -1;
      const int c_act = (dp.act_card_id > 0)
                            ? card_to_belief_class(ActionCardKind::kStartingAction, dp.act_card_id)
                            : -1;
      sub_cls(c_res);
      sub_cls(c_act);
      if (dp.taken_by == -2) {
        if (c_res >= 0) ++discarded_draft_cards;
        if (c_act >= 0) ++discarded_draft_cards;
      }
    }
  }
  for (int p = 0; p < num_players_; ++p) {
    const auto& ps = players[static_cast<std::size_t>(p)];
    if (ps.action_card_kind != ActionCardKind::kNone && ps.action_card_id > 0) {
      sub_cls(card_to_belief_class(ps.action_card_kind, ps.action_card_id));
    }
    for (int k = 0; k < ps.lantern_card_count && k < kMaxLanternCards; ++k) {
      const int v = ps.lantern_public_cards[static_cast<std::size_t>(k)];
      if (v >= 0) sub_cls(v);
    }
  }
  int rem_g0 = 0, rem_g1 = 0, rem_total = 0;
  for (int cls = 0; cls < kNumBeliefCardClasses; ++cls) {
    const int c = pool[static_cast<std::size_t>(cls)];
    rem_total += c;
    if (cls < 15) rem_g0 += c;
    else if (cls < 27) rem_g1 += c;
  }

  if (!snap.steward_deck.empty()) {
    steward_deck_len = static_cast<std::int8_t>(
        std::min<int>(static_cast<int>(snap.steward_deck.size()), kMaxStewardDeck));
  } else if (snap.steward_deck_len >= 0) {
    steward_deck_len = static_cast<std::int8_t>(std::min(snap.steward_deck_len, kMaxStewardDeck));
  } else {
    steward_deck_len = static_cast<std::int8_t>(std::clamp(rem_g0 - total_unk_grp[0], 0, kMaxStewardDeck));
  }

  if (!snap.diplomat_deck.empty()) {
    diplomat_deck_len = static_cast<std::int8_t>(
        std::min<int>(static_cast<int>(snap.diplomat_deck.size()), kMaxDiplomatDeck));
  } else if (snap.diplomat_deck_len >= 0) {
    diplomat_deck_len = static_cast<std::int8_t>(std::min(snap.diplomat_deck_len, kMaxDiplomatDeck));
  } else {
    diplomat_deck_len = static_cast<std::int8_t>(std::clamp(rem_g1 - total_unk_grp[1], 0, kMaxDiplomatDeck));
  }

  int total_unk = 0;
  for (int u : total_unk_grp) total_unk += u;
  unused_box_belief_len = static_cast<std::int8_t>(std::clamp(
      rem_total + discarded_draft_cards - steward_deck_len - diplomat_deck_len - total_unk,
      0, kMaxUnusedBoxBeliefCards));

  randomize_unseen(0, hidden_fill_seed);

  if (!snap.steward_deck.empty()) {
    steward_deck.fill(0);
    for (int i = 0; i < steward_deck_len; ++i) {
      steward_deck[static_cast<std::size_t>(i)] =
          static_cast<std::int8_t>(snap.steward_deck[static_cast<std::size_t>(i)]);
    }
  }
  if (!snap.diplomat_deck.empty()) {
    diplomat_deck.fill(0);
    for (int i = 0; i < diplomat_deck_len; ++i) {
      diplomat_deck[static_cast<std::size_t>(i)] =
          static_cast<std::int8_t>(snap.diplomat_deck[static_cast<std::size_t>(i)]);
    }
  }

  if (terminal_) finalize_endgame_scores();
  viz::init_viz(*this, schema_ref());
}

TheWhiteCastleSnapshot TheWhiteCastleState::export_snapshot() const {
  TheWhiteCastleSnapshot snap;
  snap.num_players = num_players_;
  snap.restrict_res4 = restrict_res4 != 0;
  snap.phase = phase;
  snap.round = round;
  snap.turns_taken_in_round = turns_taken_in_round;
  snap.current_player = current_player_;
  snap.game_first_player = game_first_player_;
  snap.terminal = terminal_;
  snap.turn_order = turn_order;
  snap.draft_pairs = draft_pairs;
  snap.draft_step = draft_step;
  for (int b = 0; b < kNumBridges; ++b) {
    const auto bu = static_cast<std::size_t>(b);
    for (int i = 0; i < bridge_count[bu]; ++i) {
      snap.bridge_dice[bu].push_back(bridge_dice[bu][static_cast<std::size_t>(i)]);
    }
  }
  snap.bridge_single_right_mask = bridge_single_right_mask;
  for (int s = 0; s < kNumMainBoardRegularSpaces; ++s) {
    const auto su = static_cast<std::size_t>(s);
    for (int i = 0; i < action_space_count[su]; ++i) {
      snap.action_space_dice[su].push_back(action_space_dice[su][static_cast<std::size_t>(i)]);
    }
  }
  for (int i = 0; i < well_dice_count; ++i) {
    snap.well_dice.push_back(well_dice[static_cast<std::size_t>(i)]);
  }
  snap.steward_slots = steward_slots;
  snap.steward_deck_len = steward_deck_len;
  snap.diplomat_slots = diplomat_slots;
  snap.diplomat_deck_len = diplomat_deck_len;
  snap.daimyo_card_id = daimyo_card_id;
  snap.daimyo_slot_owner = daimyo_slot_owner;
  snap.courtiers_in_room = courtiers_in_room;
  snap.die_tile_ids = die_tile_ids;
  snap.yard_tile_ids = yard_tile_ids;
  snap.yard_tile_sides = yard_tile_sides;
  snap.yard_warriors = yard_warriors;
  snap.garden_card_ids = garden_card_ids;
  snap.garden_occupants = garden_occupants;
  snap.players = players;
  for (auto& ps : snap.players) ps.lantern_hidden_true_cards.fill(kLanternSlotEmpty);
  for (int i = 0; i < pending_len; ++i) snap.pending.push_back(pending[static_cast<std::size_t>(i)]);
  snap.eor_bridge_idx = eor_bridge_idx;
  snap.eor_garden_sub = eor_garden_sub;
  snap.eor_turn_idx = eor_turn_idx;
  return snap;
}

AnyMap TheWhiteCastleState::pack_init_payload() const {
  AnyMap out;
  out["snapshot"] = export_snapshot();
  out["num_players"] = num_players_;
  out["restrict_res4"] = static_cast<int>(restrict_res4);
  return out;
}

void TheWhiteCastleState::init_from_payload(const AnyMap& payload) {
  auto it = payload.find("snapshot");
  if (it != payload.end() && it->second.type() == typeid(TheWhiteCastleSnapshot)) {
    std::uint64_t seed = 0x5EED1234ULL;
    auto sit = payload.find("hidden_fill_seed");
    if (sit != payload.end() && sit->second.type() == typeid(std::uint64_t)) {
      seed = std::any_cast<std::uint64_t>(sit->second);
    }
    apply_snapshot(std::any_cast<const TheWhiteCastleSnapshot&>(it->second), seed);
  }
}

int TheWhiteCastleState::inner_castle_courtiers(int player) const noexcept {
  if (player < 0 || player >= num_players_) return 0;
  const auto pu = static_cast<std::size_t>(player);
  int sum = 0;
  for (int r = kRoomSteward0; r <= kRoomDaimyo; ++r) {
    sum += courtiers_in_room[static_cast<std::size_t>(r)][pu];
  }
  return sum;
}

int TheWhiteCastleState::weighted_training_warriors(int player) const noexcept {
  if (player < 0 || player >= num_players_) return 0;
  const auto pu = static_cast<std::size_t>(player);
  return 2 * yard_warriors[0][pu] + yard_warriors[1][pu] + yard_warriors[2][pu];
}

ScoreBreakdown TheWhiteCastleState::compute_score_breakdown(int player) const noexcept {
  ScoreBreakdown sb{};
  if (player < 0 || player >= num_players_) return sb;
  const auto pu = static_cast<std::size_t>(player);
  const auto& ps = players[pu];

  sb[kScoreInstantAndLantern] = ps.vp_during_game;

  int courtier_vp = 0;
  for (int r = 0; r < kNumCastleRooms; ++r) {
    courtier_vp += courtiers_in_room[static_cast<std::size_t>(r)][pu] *
                   kCastleRoomEndgameVp[static_cast<std::size_t>(r)];
  }
  sb[kScoreCourtiers] = courtier_vp;

  int gardener_vp = 0;
  const auto p_bit = static_cast<std::uint8_t>(1u << player);
  for (int g = 0; g < kNumGardenSlots; ++g) {
    const auto gu = static_cast<std::size_t>(g);
    if ((garden_occupants[gu] & p_bit) != 0 &&
        garden_card_ids[gu] >= 1 && garden_card_ids[gu] <= kNumGardenCards) {
      gardener_vp += garden_card(garden_card_ids[gu]).endgame_vp;
    }
  }
  sb[kScoreGardeners] = gardener_vp;

  sb[kScoreWarriorsMult] = inner_castle_courtiers(player) * weighted_training_warriors(player);
  sb[kScoreTimeTrack] = passage_endgame_vp(ps.passage_pos);
  sb[kScoreLeftoverResources] =
      std::max(0, static_cast<int>(ps.coins) + static_cast<int>(ps.seals)) / 5 +
      resource_endgame_vp(ps.food) + resource_endgame_vp(ps.iron) + resource_endgame_vp(ps.pearl);
  return sb;
}

int TheWhiteCastleState::compute_total_score(int player) const noexcept {
  const ScoreBreakdown sb = compute_score_breakdown(player);
  int total = 0;
  for (int v : sb) total += v;
  return total;
}

std::array<int, kMaxPlayers> TheWhiteCastleState::compute_final_scores() const noexcept {
  std::array<int, kMaxPlayers> out{};
  for (int p = 0; p < num_players_; ++p) {
    out[static_cast<std::size_t>(p)] = compute_total_score(p);
  }
  return out;
}

void TheWhiteCastleState::finalize_endgame_scores() noexcept {
  final_vp = compute_final_scores();
  int best_vp = final_vp[0];
  int best_pos = players[0].passage_pos;
  int best_prio = players[0].passage_prio;
  for (int p = 1; p < num_players_; ++p) {
    const auto pu = static_cast<std::size_t>(p);
    const int vp = final_vp[pu];
    const int pos = players[pu].passage_pos;
    const int prio = players[pu].passage_prio;
    if (vp > best_vp ||
        (vp == best_vp && pos > best_pos) ||
        (vp == best_vp && pos == best_pos && prio > best_prio)) {
      best_vp = vp;
      best_pos = pos;
      best_prio = prio;
    }
  }
  winner_mask = 0;
  int unique_w = -1;
  int w_cnt = 0;
  for (int p = 0; p < num_players_; ++p) {
    const auto pu = static_cast<std::size_t>(p);
    if (final_vp[pu] == best_vp &&
        players[pu].passage_pos == best_pos &&
        players[pu].passage_prio == best_prio) {
      winner_mask = static_cast<std::uint8_t>(winner_mask | (1u << p));
      unique_w = p;
      ++w_cnt;
    }
  }
  winner_ = (w_cnt == 1) ? unique_w : -1;
}

std::vector<int> TheWhiteCastleState::first_place() const {
  if (!terminal_) return {};
  int best_vp = final_vp[0];
  int best_pos = players[0].passage_pos;
  int best_prio = players[0].passage_prio;
  for (int p = 1; p < num_players_; ++p) {
    const auto pu = static_cast<std::size_t>(p);
    const int vp = final_vp[pu];
    const int pos = players[pu].passage_pos;
    const int prio = players[pu].passage_prio;
    if (vp > best_vp ||
        (vp == best_vp && pos > best_pos) ||
        (vp == best_vp && pos == best_pos && prio > best_prio)) {
      best_vp = vp;
      best_pos = pos;
      best_prio = prio;
    }
  }
  std::vector<int> out;
  for (int p = 0; p < num_players_; ++p) {
    const auto pu = static_cast<std::size_t>(p);
    if (final_vp[pu] == best_vp &&
        players[pu].passage_pos == best_pos &&
        players[pu].passage_prio == best_prio) {
      out.push_back(p);
    }
  }
  return out;
}

std::vector<int> TheWhiteCastleState::winners() const {
  return terminal_ ? first_place() : std::vector<int>{};
}

std::vector<int> TheWhiteCastleState::losers() const {
  if (!terminal_) return {};
  const std::vector<int> w = first_place();
  if (static_cast<int>(w.size()) == num_players_) return {};
  std::vector<int> out;
  for (int p = 0; p < num_players_; ++p) {
    if (std::find(w.begin(), w.end(), p) == w.end()) out.push_back(p);
  }
  return out;
}

bool TheWhiteCastleState::is_turn_start() const {
  if (terminal_) return false;
  if (phase == Phase::kPhaseDraft) {
    return pending_len == 1 &&
           pending[0].kind == static_cast<std::int8_t>(PendingKind::kPendDraftPickPair);
  }
  if (phase == Phase::kPhaseMainTurn) {
    const auto& ps = players[static_cast<std::size_t>(current_player_)];
    if (ps.seal_exchange_flags != 0 || ps.seals_exchanged_this_turn != 0) return false;
    if (pending_len != 1) return false;
    const auto k = static_cast<PendingKind>(pending[0].kind);
    return k == PendingKind::kPendMainPlaceDie || k == PendingKind::kPendTurnPreSeal;
  }
  return false;
}

StateHash64 TheWhiteCastleState::state_hash() const {
  Hasher h;
  h.add(num_players_);
  h.add(static_cast<int>(restrict_res4));
  h.add(static_cast<int>(phase));
  h.add(static_cast<int>(round));
  h.add(static_cast<int>(turns_taken_in_round));
  h.add(current_player_);
  h.add(game_first_player_);
  h.add(terminal_ ? 1 : 0);
  h.add(winner_);
  h.add(static_cast<int>(winner_mask));
  h.add(static_cast<int>(next_passage_prio));
  h.add(static_cast<int>(draft_step));
  h.add(static_cast<int>(well_dice_count));
  h.add(static_cast<int>(steward_deck_len));
  h.add(static_cast<int>(diplomat_deck_len));
  h.add(static_cast<int>(daimyo_card_id));
  h.add(static_cast<int>(unused_box_belief_len));
  h.add(static_cast<int>(pending_len));
  h.add(static_cast<int>(eor_bridge_idx));
  h.add(static_cast<int>(eor_garden_sub));
  h.add(static_cast<int>(eor_turn_idx));

  h.add_pod_array(turn_order.data(), static_cast<std::size_t>(num_players_));
  h.add_pod_array(draft_pairs.data(), draft_pairs.size());
  for (const auto& bd : bridge_dice) h.add_pod_array(bd.data(), bd.size());
  h.add_pod_array(bridge_count.data(), bridge_count.size());
  h.add(static_cast<int>(bridge_single_right_mask));
  for (const auto& sp : action_space_dice) h.add_pod_array(sp.data(), sp.size());
  h.add_pod_array(action_space_count.data(), action_space_count.size());
  h.add_pod_array(well_dice.data(), well_dice.size());
  h.add_pod_array(steward_slots.data(), steward_slots.size());
  h.add_pod_array(diplomat_slots.data(), diplomat_slots.size());
  h.add_pod_array(daimyo_slot_owner.data(), daimyo_slot_owner.size());
  for (const auto& cr : courtiers_in_room) {
    h.add_pod_array(cr.data(), static_cast<std::size_t>(num_players_));
  }
  h.add_pod_array(die_tile_ids.data(), die_tile_ids.size());
  h.add_pod_array(yard_tile_ids.data(), yard_tile_ids.size());
  h.add_pod_array(yard_tile_sides.data(), yard_tile_sides.size());
  for (const auto& yw : yard_warriors) {
    h.add_pod_array(yw.data(), static_cast<std::size_t>(num_players_));
  }
  h.add_pod_array(garden_card_ids.data(), garden_card_ids.size());
  h.add_pod_array(garden_occupants.data(), garden_occupants.size());
  h.add_pod_array(pending.data(), pending.size());

  for (int p = 0; p < num_players_; ++p) {
    const auto pu = static_cast<std::size_t>(p);
    const auto& ps = players[pu];
    h.add(static_cast<int>(ps.food));
    h.add(static_cast<int>(ps.iron));
    h.add(static_cast<int>(ps.pearl));
    h.add(static_cast<int>(ps.seals));
    h.add(static_cast<int>(ps.coins));
    h.add(static_cast<int>(ps.vp_during_game));
    h.add(static_cast<int>(ps.courtiers_supply));
    h.add(static_cast<int>(ps.gardeners_supply));
    h.add(static_cast<int>(ps.warriors_supply));
    h.add(static_cast<int>(ps.action_card_kind));
    h.add(static_cast<int>(ps.action_card_id));
    h.add(static_cast<int>(ps.decree_mask));
    h.add_pod_array(ps.lantern_counts.data(), ps.lantern_counts.size());
    h.add(static_cast<int>(ps.lantern_card_count));
    h.add_pod_array(ps.unknown_lantern_by_group.data(), ps.unknown_lantern_by_group.size());
    h.add_pod_array(ps.lantern_public_cards.data(), ps.lantern_public_cards.size());
    h.add_pod_array(ps.lantern_hidden_true_cards.data(), ps.lantern_hidden_true_cards.size());
    h.add_pod_array(ps.domain_dice.data(), ps.domain_dice.size());
    h.add_pod_array(ps.domain_row_used_die.data(), ps.domain_row_used_die.size());
    h.add_pod_array(ps.domain_row_used_bonus.data(), ps.domain_row_used_bonus.size());
    h.add(static_cast<int>(ps.passage_pos));
    h.add(static_cast<int>(ps.passage_prio));
    h.add(static_cast<int>(ps.seal_exchange_flags));
    h.add(static_cast<int>(ps.seals_exchanged_this_turn));
    h.add(final_vp[pu]);
  }
  h.add_pod_array(steward_deck.data(), steward_deck.size());
  h.add_pod_array(diplomat_deck.data(), diplomat_deck.size());
  h.add_pod_array(unused_daimyo_cards.data(), unused_daimyo_cards.size());
  h.add_pod_array(unused_box_belief_cards.data(), unused_box_belief_cards.size());
  h.add_pod_array(unused_plant_gardens.data(), unused_plant_gardens.size());
  h.add_pod_array(unused_rock_gardens.data(), unused_rock_gardens.size());
  h.add_pod_array(unused_yard_tiles.data(), unused_yard_tiles.size());
  return h.finalize();
}

void TheWhiteCastleState::hash_field_slot(
    Hasher& h, viz::FieldId fid, const std::vector<int>& idx) const {
  const auto i0 = idx.empty() ? 0u : static_cast<std::size_t>(idx[0]);
  const auto i1 = idx.size() < 2 ? 0u : static_cast<std::size_t>(idx[1]);
  switch (fid) {
    case kFidRestrictRes4:        h.add(static_cast<int>(restrict_res4)); return;
    case kFidPhase:               h.add(static_cast<int>(phase)); return;
    case kFidRound:               h.add(static_cast<int>(round)); return;
    case kFidTurnsTakenInRound:   h.add(static_cast<int>(turns_taken_in_round)); return;
    case kFidCurrentPlayer:       h.add(current_player_); return;
    case kFidGameFirstPlayer:     h.add(game_first_player_); return;
    case kFidTerminal:            h.add(terminal_ ? 1 : 0); return;
    case kFidWinner:              h.add(winner_); return;
    case kFidWinnerMask:          h.add(static_cast<int>(winner_mask)); return;
    case kFidNextPassagePrio:     h.add(static_cast<int>(next_passage_prio)); return;
    case kFidDraftStep:           h.add(static_cast<int>(draft_step)); return;
    case kFidWellDiceCount:       h.add(static_cast<int>(well_dice_count)); return;
    case kFidStewardDeckLen:      h.add(static_cast<int>(steward_deck_len)); return;
    case kFidDiplomatDeckLen:     h.add(static_cast<int>(diplomat_deck_len)); return;
    case kFidDaimyoCardId:        h.add(static_cast<int>(daimyo_card_id)); return;
    case kFidUnusedBoxBeliefLen:  h.add(static_cast<int>(unused_box_belief_len)); return;
    case kFidPendingLen:          h.add(static_cast<int>(pending_len)); return;
    case kFidEorBridgeIdx:        h.add(static_cast<int>(eor_bridge_idx)); return;
    case kFidEorGardenSub:        h.add(static_cast<int>(eor_garden_sub)); return;
    case kFidEorTurnIdx:          h.add(static_cast<int>(eor_turn_idx)); return;

    case kFidTurnOrder:           h.add(static_cast<int>(turn_order[i0])); return;
    case kFidDraftResCard:        h.add(static_cast<int>(draft_pairs[i0].res_card_id)); return;
    case kFidDraftActCard:        h.add(static_cast<int>(draft_pairs[i0].act_card_id)); return;
    case kFidDraftTakenBy:        h.add(static_cast<int>(draft_pairs[i0].taken_by)); return;
    case kFidBridgeDice:          h.add(static_cast<int>(bridge_dice[i0][i1])); return;
    case kFidBridgeCount:         h.add(static_cast<int>(bridge_count[i0])); return;
    case kFidBridgeSingleRightMask: h.add(static_cast<int>(bridge_single_right_mask)); return;
    case kFidActionSpaceDice:     h.add(static_cast<int>(action_space_dice[i0][i1])); return;
    case kFidActionSpaceCount:    h.add(static_cast<int>(action_space_count[i0])); return;
    case kFidWellDice:            h.add(static_cast<int>(well_dice[i0])); return;
    case kFidStewardSlots:        h.add(static_cast<int>(steward_slots[i0])); return;
    case kFidDiplomatSlots:       h.add(static_cast<int>(diplomat_slots[i0])); return;
    case kFidDaimyoSlotOwner:     h.add(static_cast<int>(daimyo_slot_owner[i0])); return;
    case kFidCourtiersInRoom:     h.add(static_cast<int>(courtiers_in_room[i0][i1])); return;
    case kFidDieTileIds:          h.add(static_cast<int>(die_tile_ids[i0])); return;
    case kFidYardTileIds:         h.add(static_cast<int>(yard_tile_ids[i0])); return;
    case kFidYardTileSides:       h.add(static_cast<int>(yard_tile_sides[i0])); return;
    case kFidYardWarriors:        h.add(static_cast<int>(yard_warriors[i0][i1])); return;
    case kFidGardenCardIds:       h.add(static_cast<int>(garden_card_ids[i0])); return;
    case kFidGardenOccupants:     h.add(static_cast<int>(garden_occupants[i0])); return;
    case kFidPendingKind:         h.add(static_cast<int>(pending[i0].kind)); return;
    case kFidPendingPlayer:       h.add(static_cast<int>(pending[i0].player)); return;
    case kFidPendingParams:       h.add(static_cast<int>(pending[i0].params[i1])); return;

    case kFidPlayerFood:                   h.add(static_cast<int>(players[i0].food)); return;
    case kFidPlayerIron:                   h.add(static_cast<int>(players[i0].iron)); return;
    case kFidPlayerPearl:                  h.add(static_cast<int>(players[i0].pearl)); return;
    case kFidPlayerSeals:                  h.add(static_cast<int>(players[i0].seals)); return;
    case kFidPlayerCoins:                  h.add(static_cast<int>(players[i0].coins)); return;
    case kFidPlayerVpDuringGame:           h.add(static_cast<int>(players[i0].vp_during_game)); return;
    case kFidPlayerFinalVp:                h.add(final_vp[i0]); return;
    case kFidPlayerCourtiersSupply:        h.add(static_cast<int>(players[i0].courtiers_supply)); return;
    case kFidPlayerGardenersSupply:        h.add(static_cast<int>(players[i0].gardeners_supply)); return;
    case kFidPlayerWarriorsSupply:         h.add(static_cast<int>(players[i0].warriors_supply)); return;
    case kFidPlayerActionCardKind:         h.add(static_cast<int>(players[i0].action_card_kind)); return;
    case kFidPlayerActionCardId:           h.add(static_cast<int>(players[i0].action_card_id)); return;
    case kFidPlayerDecreeMask:             h.add(static_cast<int>(players[i0].decree_mask)); return;
    case kFidPlayerLanternCounts:          h.add(static_cast<int>(players[i0].lantern_counts[i1])); return;
    case kFidPlayerLanternCardCount:       h.add(static_cast<int>(players[i0].lantern_card_count)); return;
    case kFidPlayerUnknownLanternByGroup:  h.add(static_cast<int>(players[i0].unknown_lantern_by_group[i1])); return;
    case kFidPlayerLanternPublicCards:     h.add(static_cast<int>(players[i0].lantern_public_cards[i1])); return;
    case kFidPlayerDomainDice:             h.add(static_cast<int>(players[i0].domain_dice[i1])); return;
    case kFidPlayerDomainRowUsedDie:       h.add(static_cast<int>(players[i0].domain_row_used_die[i1])); return;
    case kFidPlayerDomainRowUsedBonus:     h.add(static_cast<int>(players[i0].domain_row_used_bonus[i1])); return;
    case kFidPlayerPassagePos:             h.add(static_cast<int>(players[i0].passage_pos)); return;
    case kFidPlayerPassagePrio:            h.add(static_cast<int>(players[i0].passage_prio)); return;
    case kFidPlayerSealExchangeFlags:      h.add(static_cast<int>(players[i0].seal_exchange_flags)); return;
    case kFidPlayerSealsExchangedThisTurn: h.add(static_cast<int>(players[i0].seals_exchanged_this_turn)); return;

    case kFidStewardDeck:                  h.add(static_cast<int>(steward_deck[i0])); return;
    case kFidDiplomatDeck:                 h.add(static_cast<int>(diplomat_deck[i0])); return;
    case kFidUnusedDaimyoCards:            h.add(static_cast<int>(unused_daimyo_cards[i0])); return;
    case kFidUnusedBoxBeliefCards:         h.add(static_cast<int>(unused_box_belief_cards[i0])); return;
    case kFidUnusedPlantGardens:           h.add(static_cast<int>(unused_plant_gardens[i0])); return;
    case kFidUnusedRockGardens:            h.add(static_cast<int>(unused_rock_gardens[i0])); return;
    case kFidUnusedYardTiles:              h.add(static_cast<int>(unused_yard_tiles[i0])); return;
    case kFidPlayerLanternHiddenTrueCards: h.add(static_cast<int>(players[i0].lantern_hidden_true_cards[i1])); return;
  }
}

void TheWhiteCastleState::hash_field_bulk(
    Hasher& h, viz::FieldId fid, const viz::VizTensor& v, int perspective) const {
  IGameState::hash_field_bulk(h, fid, v, perspective);
}

void TheWhiteCastleState::mask_field_slot(
    viz::FieldId fid, const std::vector<int>& idx) {
  if (idx.empty()) return;
  const auto i0 = static_cast<std::size_t>(idx[0]);
  switch (fid) {
    case kFidStewardDeck:
      if (i0 < steward_deck.size()) steward_deck[i0] = kPlaceholderInt8;
      return;
    case kFidDiplomatDeck:
      if (i0 < diplomat_deck.size()) diplomat_deck[i0] = kPlaceholderInt8;
      return;
    case kFidUnusedDaimyoCards:
      if (i0 < unused_daimyo_cards.size()) unused_daimyo_cards[i0] = kPlaceholderInt8;
      return;
    case kFidUnusedBoxBeliefCards:
      if (i0 < unused_box_belief_cards.size()) unused_box_belief_cards[i0] = kPlaceholderInt8;
      return;
    case kFidUnusedPlantGardens:
      if (i0 < unused_plant_gardens.size()) unused_plant_gardens[i0] = kPlaceholderInt8;
      return;
    case kFidUnusedRockGardens:
      if (i0 < unused_rock_gardens.size()) unused_rock_gardens[i0] = kPlaceholderInt8;
      return;
    case kFidUnusedYardTiles:
      if (i0 < unused_yard_tiles.size()) unused_yard_tiles[i0] = kPlaceholderInt8;
      return;
    case kFidPlayerLanternHiddenTrueCards:
      if (idx.size() >= 2 && i0 < players.size()) {
        const auto i1 = static_cast<std::size_t>(idx[1]);
        if (i1 < players[i0].lantern_hidden_true_cards.size()) {
          players[i0].lantern_hidden_true_cards[i1] = kPlaceholderInt8;
        }
      }
      return;
    default:
      return;
  }
}

void TheWhiteCastleState::mask_field_bulk(
    viz::FieldId fid, const viz::VizTensor& v, int perspective) {
  if (v.is_all_hidden_for(perspective)) {
    switch (fid) {
      case kFidStewardDeck:          steward_deck.fill(kPlaceholderInt8); return;
      case kFidDiplomatDeck:         diplomat_deck.fill(kPlaceholderInt8); return;
      case kFidUnusedDaimyoCards:    unused_daimyo_cards.fill(kPlaceholderInt8); return;
      case kFidUnusedBoxBeliefCards: unused_box_belief_cards.fill(kPlaceholderInt8); return;
      case kFidUnusedPlantGardens:   unused_plant_gardens.fill(kPlaceholderInt8); return;
      case kFidUnusedRockGardens:    unused_rock_gardens.fill(kPlaceholderInt8); return;
      case kFidUnusedYardTiles:      unused_yard_tiles.fill(kPlaceholderInt8); return;
      case kFidPlayerLanternHiddenTrueCards:
        for (int p = 0; p < num_players_; ++p) {
          players[static_cast<std::size_t>(p)].lantern_hidden_true_cards.fill(kPlaceholderInt8);
        }
        return;
      default:
        break;
    }
  }
  IGameState::mask_field_bulk(fid, v, perspective);
}

std::any TheWhiteCastleState::read_field_slot(
    viz::FieldId fid, const std::vector<int>& idx) const {
  const auto i0 = idx.empty() ? 0u : static_cast<std::size_t>(idx[0]);
  const auto i1 = idx.size() < 2 ? 0u : static_cast<std::size_t>(idx[1]);
  switch (fid) {
    case kFidRestrictRes4:        return std::any(static_cast<int>(restrict_res4));
    case kFidPhase:               return std::any(static_cast<int>(phase));
    case kFidRound:               return std::any(static_cast<int>(round));
    case kFidTurnsTakenInRound:   return std::any(static_cast<int>(turns_taken_in_round));
    case kFidCurrentPlayer:       return std::any(current_player_);
    case kFidGameFirstPlayer:     return std::any(game_first_player_);
    case kFidTerminal:            return std::any(terminal_);
    case kFidWinner:              return std::any(winner_);
    case kFidWinnerMask:          return std::any(static_cast<int>(winner_mask));
    case kFidNextPassagePrio:     return std::any(static_cast<int>(next_passage_prio));
    case kFidDraftStep:           return std::any(static_cast<int>(draft_step));
    case kFidWellDiceCount:       return std::any(static_cast<int>(well_dice_count));
    case kFidStewardDeckLen:      return std::any(static_cast<int>(steward_deck_len));
    case kFidDiplomatDeckLen:     return std::any(static_cast<int>(diplomat_deck_len));
    case kFidDaimyoCardId:        return std::any(static_cast<int>(daimyo_card_id));
    case kFidUnusedBoxBeliefLen:  return std::any(static_cast<int>(unused_box_belief_len));
    case kFidPendingLen:          return std::any(static_cast<int>(pending_len));
    case kFidEorBridgeIdx:        return std::any(static_cast<int>(eor_bridge_idx));
    case kFidEorGardenSub:        return std::any(static_cast<int>(eor_garden_sub));
    case kFidEorTurnIdx:          return std::any(static_cast<int>(eor_turn_idx));

    case kFidTurnOrder:           return std::any(static_cast<int>(turn_order[i0]));
    case kFidDraftResCard:        return std::any(static_cast<int>(draft_pairs[i0].res_card_id));
    case kFidDraftActCard:        return std::any(static_cast<int>(draft_pairs[i0].act_card_id));
    case kFidDraftTakenBy:        return std::any(static_cast<int>(draft_pairs[i0].taken_by));
    case kFidBridgeDice:          return std::any(static_cast<int>(bridge_dice[i0][i1]));
    case kFidBridgeCount:         return std::any(static_cast<int>(bridge_count[i0]));
    case kFidBridgeSingleRightMask: return std::any(static_cast<int>(bridge_single_right_mask));
    case kFidActionSpaceDice:     return std::any(static_cast<int>(action_space_dice[i0][i1]));
    case kFidActionSpaceCount:    return std::any(static_cast<int>(action_space_count[i0]));
    case kFidWellDice:            return std::any(static_cast<int>(well_dice[i0]));
    case kFidStewardSlots:        return std::any(static_cast<int>(steward_slots[i0]));
    case kFidDiplomatSlots:       return std::any(static_cast<int>(diplomat_slots[i0]));
    case kFidDaimyoSlotOwner:     return std::any(static_cast<int>(daimyo_slot_owner[i0]));
    case kFidCourtiersInRoom:     return std::any(static_cast<int>(courtiers_in_room[i0][i1]));
    case kFidDieTileIds:          return std::any(static_cast<int>(die_tile_ids[i0]));
    case kFidYardTileIds:         return std::any(static_cast<int>(yard_tile_ids[i0]));
    case kFidYardTileSides:       return std::any(static_cast<int>(yard_tile_sides[i0]));
    case kFidYardWarriors:        return std::any(static_cast<int>(yard_warriors[i0][i1]));
    case kFidGardenCardIds:       return std::any(static_cast<int>(garden_card_ids[i0]));
    case kFidGardenOccupants:     return std::any(static_cast<int>(garden_occupants[i0]));
    case kFidPendingKind:         return std::any(static_cast<int>(pending[i0].kind));
    case kFidPendingPlayer:       return std::any(static_cast<int>(pending[i0].player));
    case kFidPendingParams:       return std::any(static_cast<int>(pending[i0].params[i1]));

    case kFidPlayerFood:                   return std::any(static_cast<int>(players[i0].food));
    case kFidPlayerIron:                   return std::any(static_cast<int>(players[i0].iron));
    case kFidPlayerPearl:                  return std::any(static_cast<int>(players[i0].pearl));
    case kFidPlayerSeals:                  return std::any(static_cast<int>(players[i0].seals));
    case kFidPlayerCoins:                  return std::any(static_cast<int>(players[i0].coins));
    case kFidPlayerVpDuringGame:           return std::any(static_cast<int>(players[i0].vp_during_game));
    case kFidPlayerFinalVp:                return std::any(final_vp[i0]);
    case kFidPlayerCourtiersSupply:        return std::any(static_cast<int>(players[i0].courtiers_supply));
    case kFidPlayerGardenersSupply:        return std::any(static_cast<int>(players[i0].gardeners_supply));
    case kFidPlayerWarriorsSupply:         return std::any(static_cast<int>(players[i0].warriors_supply));
    case kFidPlayerActionCardKind:         return std::any(static_cast<int>(players[i0].action_card_kind));
    case kFidPlayerActionCardId:           return std::any(static_cast<int>(players[i0].action_card_id));
    case kFidPlayerDecreeMask:             return std::any(static_cast<int>(players[i0].decree_mask));
    case kFidPlayerLanternCounts:          return std::any(static_cast<int>(players[i0].lantern_counts[i1]));
    case kFidPlayerLanternCardCount:       return std::any(static_cast<int>(players[i0].lantern_card_count));
    case kFidPlayerUnknownLanternByGroup:  return std::any(static_cast<int>(players[i0].unknown_lantern_by_group[i1]));
    case kFidPlayerLanternPublicCards:     return std::any(static_cast<int>(players[i0].lantern_public_cards[i1]));
    case kFidPlayerDomainDice:             return std::any(static_cast<int>(players[i0].domain_dice[i1]));
    case kFidPlayerDomainRowUsedDie:       return std::any(static_cast<int>(players[i0].domain_row_used_die[i1]));
    case kFidPlayerDomainRowUsedBonus:     return std::any(static_cast<int>(players[i0].domain_row_used_bonus[i1]));
    case kFidPlayerPassagePos:             return std::any(static_cast<int>(players[i0].passage_pos));
    case kFidPlayerPassagePrio:            return std::any(static_cast<int>(players[i0].passage_prio));
    case kFidPlayerSealExchangeFlags:      return std::any(static_cast<int>(players[i0].seal_exchange_flags));
    case kFidPlayerSealsExchangedThisTurn: return std::any(static_cast<int>(players[i0].seals_exchanged_this_turn));

    case kFidStewardDeck:                  return std::any(static_cast<int>(steward_deck[i0]));
    case kFidDiplomatDeck:                 return std::any(static_cast<int>(diplomat_deck[i0]));
    case kFidUnusedDaimyoCards:            return std::any(static_cast<int>(unused_daimyo_cards[i0]));
    case kFidUnusedBoxBeliefCards:         return std::any(static_cast<int>(unused_box_belief_cards[i0]));
    case kFidUnusedPlantGardens:           return std::any(static_cast<int>(unused_plant_gardens[i0]));
    case kFidUnusedRockGardens:            return std::any(static_cast<int>(unused_rock_gardens[i0]));
    case kFidUnusedYardTiles:              return std::any(static_cast<int>(unused_yard_tiles[i0]));
    case kFidPlayerLanternHiddenTrueCards: return std::any(static_cast<int>(players[i0].lantern_hidden_true_cards[i1]));
  }
  return {};
}

void TheWhiteCastleState::write_field_slot(
    viz::FieldId fid, const std::vector<int>& idx, const std::any& value) {
  auto as_int = [&]() -> int {
    if (value.type() == typeid(int)) return std::any_cast<int>(value);
    if (value.type() == typeid(bool)) return std::any_cast<bool>(value) ? 1 : 0;
    if (value.type() == typeid(std::int8_t)) return std::any_cast<std::int8_t>(value);
    if (value.type() == typeid(std::uint8_t)) return std::any_cast<std::uint8_t>(value);
    if (value.type() == typeid(std::int16_t)) return std::any_cast<std::int16_t>(value);
    throw std::invalid_argument("TheWhiteCastleState::write_field_slot: expected int/bool");
  };
  auto as_bool = [&]() -> bool {
    if (value.type() == typeid(bool)) return std::any_cast<bool>(value);
    if (value.type() == typeid(int)) return std::any_cast<int>(value) != 0;
    throw std::invalid_argument("TheWhiteCastleState::write_field_slot: expected bool/int");
  };
  const auto i0 = idx.empty() ? 0u : static_cast<std::size_t>(idx[0]);
  const auto i1 = idx.size() < 2 ? 0u : static_cast<std::size_t>(idx[1]);
  switch (fid) {
    case kFidRestrictRes4:        restrict_res4 = static_cast<std::int8_t>(as_int() != 0 ? 1 : 0); return;
    case kFidPhase:               phase = static_cast<Phase>(as_int()); return;
    case kFidRound:               round = static_cast<std::int8_t>(as_int()); return;
    case kFidTurnsTakenInRound:   turns_taken_in_round = static_cast<std::int8_t>(as_int()); return;
    case kFidCurrentPlayer:       current_player_ = as_int(); return;
    case kFidGameFirstPlayer:     game_first_player_ = as_int(); return;
    case kFidTerminal:            terminal_ = as_bool(); return;
    case kFidWinner:              winner_ = as_int(); return;
    case kFidWinnerMask:          winner_mask = static_cast<std::uint8_t>(as_int()); return;
    case kFidNextPassagePrio:     next_passage_prio = static_cast<std::int16_t>(as_int()); return;
    case kFidDraftStep:           draft_step = static_cast<std::int8_t>(as_int()); return;
    case kFidWellDiceCount:       well_dice_count = static_cast<std::int8_t>(as_int()); return;
    case kFidStewardDeckLen:      steward_deck_len = static_cast<std::int8_t>(as_int()); return;
    case kFidDiplomatDeckLen:     diplomat_deck_len = static_cast<std::int8_t>(as_int()); return;
    case kFidDaimyoCardId:        daimyo_card_id = static_cast<std::int8_t>(as_int()); return;
    case kFidUnusedBoxBeliefLen:  unused_box_belief_len = static_cast<std::int8_t>(as_int()); return;
    case kFidPendingLen:          pending_len = static_cast<std::int8_t>(as_int()); return;
    case kFidEorBridgeIdx:        eor_bridge_idx = static_cast<std::int8_t>(as_int()); return;
    case kFidEorGardenSub:        eor_garden_sub = static_cast<std::int8_t>(as_int()); return;
    case kFidEorTurnIdx:          eor_turn_idx = static_cast<std::int8_t>(as_int()); return;

    case kFidTurnOrder:           turn_order[i0] = static_cast<std::int8_t>(as_int()); return;
    case kFidDraftResCard:        draft_pairs[i0].res_card_id = static_cast<std::int8_t>(as_int()); return;
    case kFidDraftActCard:        draft_pairs[i0].act_card_id = static_cast<std::int8_t>(as_int()); return;
    case kFidDraftTakenBy:        draft_pairs[i0].taken_by = static_cast<std::int8_t>(as_int()); return;
    case kFidBridgeDice:          bridge_dice[i0][i1] = static_cast<std::int8_t>(as_int()); return;
    case kFidBridgeCount:         bridge_count[i0] = static_cast<std::int8_t>(as_int()); return;
    case kFidBridgeSingleRightMask: bridge_single_right_mask = static_cast<std::uint8_t>(as_int()); return;
    case kFidActionSpaceDice:     action_space_dice[i0][i1] = static_cast<std::int8_t>(as_int()); return;
    case kFidActionSpaceCount:    action_space_count[i0] = static_cast<std::int8_t>(as_int()); return;
    case kFidWellDice:            well_dice[i0] = static_cast<std::int8_t>(as_int()); return;
    case kFidStewardSlots:        steward_slots[i0] = static_cast<std::int8_t>(as_int()); return;
    case kFidDiplomatSlots:       diplomat_slots[i0] = static_cast<std::int8_t>(as_int()); return;
    case kFidDaimyoSlotOwner:     daimyo_slot_owner[i0] = static_cast<std::int8_t>(as_int()); return;
    case kFidCourtiersInRoom:     courtiers_in_room[i0][i1] = static_cast<std::int8_t>(as_int()); return;
    case kFidDieTileIds:          die_tile_ids[i0] = static_cast<std::int8_t>(as_int()); return;
    case kFidYardTileIds:         yard_tile_ids[i0] = static_cast<std::int8_t>(as_int()); return;
    case kFidYardTileSides:       yard_tile_sides[i0] = static_cast<std::int8_t>(as_int()); return;
    case kFidYardWarriors:        yard_warriors[i0][i1] = static_cast<std::int8_t>(as_int()); return;
    case kFidGardenCardIds:       garden_card_ids[i0] = static_cast<std::int8_t>(as_int()); return;
    case kFidGardenOccupants:     garden_occupants[i0] = static_cast<std::uint8_t>(as_int()); return;
    case kFidPendingKind:         pending[i0].kind = static_cast<std::int8_t>(as_int()); return;
    case kFidPendingPlayer:       pending[i0].player = static_cast<std::int8_t>(as_int()); return;
    case kFidPendingParams:       pending[i0].params[i1] = static_cast<std::int8_t>(as_int()); return;

    case kFidPlayerFood:                   players[i0].food = static_cast<std::int8_t>(as_int()); return;
    case kFidPlayerIron:                   players[i0].iron = static_cast<std::int8_t>(as_int()); return;
    case kFidPlayerPearl:                  players[i0].pearl = static_cast<std::int8_t>(as_int()); return;
    case kFidPlayerSeals:                  players[i0].seals = static_cast<std::int8_t>(as_int()); return;
    case kFidPlayerCoins:                  players[i0].coins = static_cast<std::int16_t>(as_int()); return;
    case kFidPlayerVpDuringGame:           players[i0].vp_during_game = static_cast<std::int16_t>(as_int()); return;
    case kFidPlayerFinalVp:                final_vp[i0] = as_int(); return;
    case kFidPlayerCourtiersSupply:        players[i0].courtiers_supply = static_cast<std::int8_t>(as_int()); return;
    case kFidPlayerGardenersSupply:        players[i0].gardeners_supply = static_cast<std::int8_t>(as_int()); return;
    case kFidPlayerWarriorsSupply:         players[i0].warriors_supply = static_cast<std::int8_t>(as_int()); return;
    case kFidPlayerActionCardKind:         players[i0].action_card_kind = static_cast<ActionCardKind>(as_int()); return;
    case kFidPlayerActionCardId:           players[i0].action_card_id = static_cast<std::int8_t>(as_int()); return;
    case kFidPlayerDecreeMask:             players[i0].decree_mask = static_cast<std::uint8_t>(as_int()); return;
    case kFidPlayerLanternCounts:          players[i0].lantern_counts[i1] = static_cast<std::uint8_t>(as_int()); return;
    case kFidPlayerLanternCardCount:       players[i0].lantern_card_count = static_cast<std::uint8_t>(as_int()); return;
    case kFidPlayerUnknownLanternByGroup:  players[i0].unknown_lantern_by_group[i1] = static_cast<std::uint8_t>(as_int()); return;
    case kFidPlayerLanternPublicCards:     players[i0].lantern_public_cards[i1] = static_cast<std::int8_t>(as_int()); return;
    case kFidPlayerDomainDice:             players[i0].domain_dice[i1] = static_cast<std::int8_t>(as_int()); return;
    case kFidPlayerDomainRowUsedDie:       players[i0].domain_row_used_die[i1] = static_cast<std::uint8_t>(as_int()); return;
    case kFidPlayerDomainRowUsedBonus:     players[i0].domain_row_used_bonus[i1] = static_cast<std::uint8_t>(as_int()); return;
    case kFidPlayerPassagePos:             players[i0].passage_pos = static_cast<std::int8_t>(as_int()); return;
    case kFidPlayerPassagePrio:            players[i0].passage_prio = static_cast<std::int16_t>(as_int()); return;
    case kFidPlayerSealExchangeFlags:      players[i0].seal_exchange_flags = static_cast<std::uint8_t>(as_int()); return;
    case kFidPlayerSealsExchangedThisTurn: players[i0].seals_exchanged_this_turn = static_cast<std::uint8_t>(as_int()); return;

    case kFidStewardDeck:                  steward_deck[i0] = static_cast<std::int8_t>(as_int()); return;
    case kFidDiplomatDeck:                 diplomat_deck[i0] = static_cast<std::int8_t>(as_int()); return;
    case kFidUnusedDaimyoCards:            unused_daimyo_cards[i0] = static_cast<std::int8_t>(as_int()); return;
    case kFidUnusedBoxBeliefCards:         unused_box_belief_cards[i0] = static_cast<std::int8_t>(as_int()); return;
    case kFidUnusedPlantGardens:           unused_plant_gardens[i0] = static_cast<std::int8_t>(as_int()); return;
    case kFidUnusedRockGardens:            unused_rock_gardens[i0] = static_cast<std::int8_t>(as_int()); return;
    case kFidUnusedYardTiles:              unused_yard_tiles[i0] = static_cast<std::int8_t>(as_int()); return;
    case kFidPlayerLanternHiddenTrueCards: players[i0].lantern_hidden_true_cards[i1] = static_cast<std::int8_t>(as_int()); return;
  }
}

void TheWhiteCastleBeliefTracker::init(IGameState& state, int /*perspective*/,
                                       const AnyMap& payload) {
  if (!payload.empty()) {
    checked_cast<TheWhiteCastleState>(state).init_from_payload(payload);
  }
}

void TheWhiteCastleBeliefTracker::observe_public_event(
    int /*actor*/, ActionId /*action*/, const std::vector<PublicEvent>& /*events*/) {}

void TheWhiteCastleBeliefTracker::randomize_unseen(IGameState& state, int observer,
                                                   std::mt19937_64& rng) const {
  checked_cast<TheWhiteCastleState>(state).randomize_unseen(observer, rng);
}

std::unique_ptr<IBeliefTracker> TheWhiteCastleBeliefTracker::clone() const {
  return std::make_unique<TheWhiteCastleBeliefTracker>(*this);
}

AnyMap TheWhiteCastleBeliefTracker::serialize() const {
  return {};
}

}  // namespace board_ai::thewhitecastle
