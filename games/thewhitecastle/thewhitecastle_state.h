#pragma once

#include <any>
#include <array>
#include <cstdint>
#include <memory>
#include <random>
#include <vector>

#include "../../engine/core/belief_tracker.h"
#include "../../engine/core/game_interfaces.h"
#include "../../engine/core/visibility_schema.h"
#include "thewhitecastle_data.h"

namespace board_ai::thewhitecastle {

using ScoreBreakdown = std::array<int, kNumScoreCategories>;

// ---- Fixed capacity constants for zero-heap POD state ----
inline constexpr int kMaxLanternCards = 16;
inline constexpr int kMaxStewardDeck = 12;          // 15 - 3 in 3/4P (6 in 2P)
inline constexpr int kMaxDiplomatDeck = 10;         // 12 - 2 in 3/4P (7 in 2P)
inline constexpr int kMaxUnusedDaimyo = 8;          // 9 - 1 on 3F
inline constexpr int kMaxUnusedGardensPerKind = 2;  // 5 - 3 on board
inline constexpr int kMaxUnusedYardTiles = 4;       // 8 - 4 on board
inline constexpr int kMaxUnusedBoxBeliefCards = 16; // Unrevealed start res/act in box
inline constexpr int kMaxActionSpaceStack = 2;      // 1 in 2P, 2 in 3/4P
inline constexpr int kMaxWellDice = 15;             // Max total dice in a round (4P)
inline constexpr int kMaxPendingFrames = 24;        // Fixed LIFO atomic action stack

inline constexpr std::int8_t kEmptyCardId = 0;      // For 1-based card/tile IDs
inline constexpr std::int8_t kEmptyDie = -1;        // For encoded dice (0..17)
inline constexpr std::int8_t kLanternSlotEmpty = -1;

// ---- Die encoding: color * 6 + (val - 1) in [0..17], -1 = empty ----
constexpr std::int8_t encode_die(DieColor color, int val) noexcept {
  return (color >= kColorRed && color <= kColorWhite && val >= 1 && val <= 6)
             ? static_cast<std::int8_t>(static_cast<int>(color) * 6 + (val - 1))
             : kEmptyDie;
}
constexpr DieColor decode_die_color(std::int8_t enc) noexcept {
  return (enc >= 0 && enc < 18) ? static_cast<DieColor>(enc / 6) : kColorAny;
}
constexpr int decode_die_val(std::int8_t enc) noexcept {
  return (enc >= 0 && enc < 18) ? (enc % 6) + 1 : 0;
}

// ---- Lantern unknown card-back group encoding (-2..-7 for G0..G5) ----
constexpr std::int8_t encode_unknown_lantern_group(BeliefCardGroup grp) noexcept {
  return static_cast<std::int8_t>(-2 - static_cast<int>(grp));
}
constexpr bool is_unknown_lantern_group(std::int8_t v) noexcept {
  return v <= -2 && v >= -7;
}
constexpr BeliefCardGroup decode_unknown_lantern_group(std::int8_t v) noexcept {
  return static_cast<BeliefCardGroup>(-2 - static_cast<int>(v));
}

// ---- Game Phases ----
enum class Phase : std::uint8_t {
  kPhaseDraft = 0,
  kPhaseMainTurn = 1,
  kPhaseEndOfRound = 2,
  kPhaseGameOver = 3,
};

// ---- Atomic LIFO Pending Decision / Resolution Frames ----
enum class PendingKind : std::uint8_t {
  kPendNone = 0,
  kPendDraftPickPair = 1,        // Action 0..4
  kPendGainAnyResource = 2,      // Action 5..7 (params[0] = remaining count)
  kPendTurnPreSeal = 3,          // Optional pre-die seal exchange (144..148) or place die
  kPendMainPlaceDie = 4,         // Action 8..73 (and optional free seal exchange 144..147)
  kPendTriggerLanterns = 5,      // Auto-resolve player's lantern_counts
  kPendChooseMatchingRow = 6,    // Action 74..76 (params[0]=room, params[1]=row_mask)
  kPendResolveCardBlock = 7,     // params[0]=card_kind, params[1]=card_id, params[2]=block_idx
  kPendConfirmSealAction = 8,    // Action 149..150 (params[0]=eff_kind, params[1]=amt, params[2]=cost)
  kPendChooseClanAction = 9,     // Action 77..79 (params[0]=clan_mask bit0=C, bit1=G, bit2=W)
  kPendResolveWellTile = 10,     // params[0]=well_slot_idx (13 or 14)
  kPendActCourtier = 11,         // Action 82..98 (params[0]=mode_flags)
  kPendChooseLightBlock = 12,    // Action 99..101 (params[0]=card_kind, params[1]=card_id, params[2]=mask)
  kPendChooseDaimyoSlot = 13,    // Action 102..104
  kPendActWarrior = 14,          // Action 105..107
  kPendChooseYardTileOrder = 15, // Action 80..81 (params[0]=yard_idx)
  kPendResolveYardTile = 16,     // params[0]=yard_slot_idx (0..3)
  kPendActGardener = 17,         // Action 108..113
  kPendOptPlantGarden = 18,      // Action 114..115 (params[0]=garden_slot 0..5)
  kPendBonusPersonalDomain = 19, // Action 116..118
  kPendChooseCastleDieTile = 20, // Action 119..131 (params[0]=color_filter, -1=any)
  kPendChooseAnyLightBlock = 21, // Action 132..139
  kPendPassageCheckpoint = 22,   // Action 140..143 (params[0]=rem_steps, params[1]=gate_pos, params[2]=cost)
  kPendTurnEndSeal = 23,         // Action 144..148
  kPendEndRoundGarden = 24,      // params[0]=garden_slot (0..5), params[1]=owner_player
  kPendEorChooseGarden = 25,     // Action 108..113 (params[0]=6-bit garden_slot mask)
  kPendRefillCastleRoom = 26,    // Auto-resolve: params[0]=CastleRoomId (1..5) to refill from deck
};

struct PendingFrame {
  std::int8_t kind = 0;    // PendingKind
  std::int8_t player = 0;  // Acting/target player (0..3)
  std::array<std::int8_t, 3> params{{0, 0, 0}};
};

struct DraftPair {
  std::int8_t res_card_id = 0;  // 1..9 (0 if unused slot)
  std::int8_t act_card_id = 0;  // 1..3 (0 if unused slot)
  std::int8_t taken_by = -1;    // -1 = available, 0..3 = player, -2 = unpicked discarded
};

// ---- Per-turn Seal Exchange anti-loop bit flags ----
enum SealExchangeFlags : std::uint8_t {
  kSealFlagUsedPreDie = 1u << 0,
  kSealFlagDonePreDie = 1u << 1,
  kSealFlagPlacedDie  = 1u << 2,
  kSealFlagInEndPhase = 1u << 3,
};

// ---- Per-Player POD State ----
struct PlayerState {
  std::int8_t food = 0;   // 0..7
  std::int8_t iron = 0;   // 0..7
  std::int8_t pearl = 0;  // 0..7
  std::int8_t seals = 0;  // 0..5
  std::int16_t coins = 0; // >= 0 (unbounded)
  std::int16_t vp_during_game = 0;

  std::int8_t courtiers_supply = kMaxClanSupply;  // 0..5
  std::int8_t gardeners_supply = kMaxClanSupply;  // 0..5
  std::int8_t warriors_supply = kMaxClanSupply;   // 0..5

  ActionCardKind action_card_kind = ActionCardKind::kNone;
  std::int8_t action_card_id = 0;  // 1-based ID (0 if kNone)
  std::uint8_t decree_mask = 0;    // bit (decree_id - 1) for Decree 1..3

  // 7-element single-trigger lantern summary: food, iron, pearl, coin, seal, vp, time
  std::array<std::uint8_t, kNumLanternTypes> lantern_counts{};
  std::uint8_t lantern_card_count = 0;
  std::array<std::uint8_t, kNumBeliefCardGroups> unknown_lantern_by_group{};
  // PUBLIC: 0..37 known belief class, -2..-7 unknown group G0..G5, -1 empty
  std::array<std::int8_t, kMaxLanternCards> lantern_public_cards{};
  // HIDDEN (viz::all_hidden): 0..37 true/determinized belief class, -1 empty
  std::array<std::int8_t, kMaxLanternCards> lantern_hidden_true_cards{};

  std::array<std::int8_t, kNumColors> domain_dice{{kEmptyDie, kEmptyDie, kEmptyDie}};
  // Official errata per-turn locks: <=1 from die placement and <=1 from bonus action per row
  std::array<std::uint8_t, kNumColors> domain_row_used_die{};
  std::array<std::uint8_t, kNumColors> domain_row_used_bonus{};

  std::int8_t passage_pos = 0;    // 0..20
  std::int16_t passage_prio = 0;  // Larger = stacked higher on same space
  std::uint8_t seal_exchange_flags = 0;
  std::uint8_t seals_exchanged_this_turn = 0;
};

// ---- External Snapshot Descriptor (for BGA bridge & mid-game unit tests) ----
struct TheWhiteCastleSnapshot {
  int num_players = kDefaultPlayers;
  bool restrict_res4 = true;
  Phase phase = Phase::kPhaseMainTurn;
  int round = 1;
  int turns_taken_in_round = 0;
  int current_player = 0;
  int game_first_player = 0;
  bool terminal = false;

  std::array<std::int8_t, kMaxPlayers> turn_order{{0, 1, 2, 3}};
  std::array<DraftPair, kMaxDraftPairs> draft_pairs{};
  int draft_step = 0;

  std::array<std::vector<int>, kNumBridges> bridge_dice{};
  std::uint8_t bridge_single_right_mask = 0;
  std::array<std::vector<int>, kNumMainBoardRegularSpaces> action_space_dice{};
  std::vector<int> well_dice{};

  std::array<std::int8_t, 3> steward_slots{};
  int steward_deck_len = -1;  // -1 = auto from unseen pool (or steward_deck.size())
  std::vector<int> steward_deck{};

  std::array<std::int8_t, 2> diplomat_slots{};
  int diplomat_deck_len = -1; // -1 = auto from unseen pool (or diplomat_deck.size())
  std::vector<int> diplomat_deck{};

  int daimyo_card_id = 1;
  std::array<std::int8_t, 3> daimyo_slot_owner{{-1, -1, -1}};
  std::array<std::array<std::int8_t, kMaxPlayers>, kNumCastleRooms> courtiers_in_room{};

  std::array<std::int8_t, kNumDieTiles> die_tile_ids{};
  std::array<std::int8_t, kNumYardTileSlots> yard_tile_ids{};
  std::array<std::int8_t, kNumYardTileSlots> yard_tile_sides{{0, 1, 0, 1}};
  std::array<std::array<std::int8_t, kMaxPlayers>, kNumTrainingYards> yard_warriors{};

  std::array<std::int8_t, kNumGardenSlots> garden_card_ids{};
  std::array<std::uint8_t, kNumGardenSlots> garden_occupants{};

  std::array<PlayerState, kMaxPlayers> players{};
  std::vector<PendingFrame> pending{};
  int eor_bridge_idx = 0;
  int eor_garden_sub = 0;
  int eor_turn_idx = 0;
};

class TheWhiteCastleState final : public CloneableState<TheWhiteCastleState> {
 public:
  static constexpr int kNumSchemaFields = 75;

  explicit TheWhiteCastleState(int num_players = kDefaultPlayers,
                               bool restrict_res4_cfg = true);

  static const viz::VisibilitySchema& schema_for_players(int num_players);
  static const viz::VisibilitySchema& schema() {
    return schema_for_players(kDefaultPlayers);
  }
  const viz::VisibilitySchema& schema_ref() const override {
    return schema_for_players(num_players_);
  }

  // ---- Global public scalars ----
  std::int8_t restrict_res4 = 1;
  Phase phase = Phase::kPhaseDraft;
  std::int8_t round = 1;                 // 1..3
  std::int8_t turns_taken_in_round = 0;  // 0 .. 3 * num_players_
  int current_player_ = 0;
  int game_first_player_ = 0;
  bool terminal_ = false;
  int winner_ = -1;
  std::uint8_t winner_mask = 0;
  std::int16_t next_passage_prio = 0;

  std::int8_t draft_step = 0;
  std::int8_t well_dice_count = 0;
  std::int8_t steward_deck_len = 0;
  std::int8_t diplomat_deck_len = 0;
  std::int8_t daimyo_card_id = 0;
  std::int8_t unused_box_belief_len = 0;
  std::int8_t pending_len = 0;
  std::int8_t eor_bridge_idx = 0;
  std::int8_t eor_garden_sub = 0;
  std::int8_t eor_turn_idx = 0;

  // ---- Global public arrays ----
  std::array<std::int8_t, kMaxPlayers> turn_order{{0, 1, 2, 3}};
  std::array<DraftPair, kMaxDraftPairs> draft_pairs{};
  std::array<std::array<std::int8_t, kMaxDicePerBridge>, kNumBridges> bridge_dice{};
  std::array<std::int8_t, kNumBridges> bridge_count{};
  std::uint8_t bridge_single_right_mask = 0;
  std::array<std::array<std::int8_t, kMaxActionSpaceStack>, kNumMainBoardRegularSpaces> action_space_dice{};
  std::array<std::int8_t, kNumMainBoardRegularSpaces> action_space_count{};
  std::array<std::int8_t, kMaxWellDice> well_dice{};

  std::array<std::int8_t, 3> steward_slots{};
  std::array<std::int8_t, 2> diplomat_slots{};
  std::array<std::int8_t, 3> daimyo_slot_owner{{-1, -1, -1}};
  std::array<std::array<std::int8_t, kMaxPlayers>, kNumCastleRooms> courtiers_in_room{};
  std::array<std::int8_t, kNumDieTiles> die_tile_ids{};
  std::array<std::int8_t, kNumYardTileSlots> yard_tile_ids{};
  std::array<std::int8_t, kNumYardTileSlots> yard_tile_sides{{0, 1, 0, 1}};
  std::array<std::array<std::int8_t, kMaxPlayers>, kNumTrainingYards> yard_warriors{};
  std::array<std::int8_t, kNumGardenSlots> garden_card_ids{};
  std::array<std::uint8_t, kNumGardenSlots> garden_occupants{};
  std::array<PendingFrame, kMaxPendingFrames> pending{};

  // ---- Per-player state & endgame scores ----
  std::array<PlayerState, kMaxPlayers> players{};
  std::array<int, kMaxPlayers> final_vp{};

  // ---- Hidden decks & unseen box pools (viz::all_hidden) ----
  std::array<std::int8_t, kMaxStewardDeck> steward_deck{};
  std::array<std::int8_t, kMaxDiplomatDeck> diplomat_deck{};
  std::array<std::int8_t, kMaxUnusedDaimyo> unused_daimyo_cards{};
  std::array<std::int8_t, kMaxUnusedBoxBeliefCards> unused_box_belief_cards{};
  std::array<std::int8_t, kMaxUnusedGardensPerKind> unused_plant_gardens{};
  std::array<std::int8_t, kMaxUnusedGardensPerKind> unused_rock_gardens{};
  std::array<std::int8_t, kMaxUnusedYardTiles> unused_yard_tiles{};

  // ---- State manipulation & setup helpers ----
  int dice_round() const noexcept { return (turns_taken_in_round / num_players_) + 1; }
  bool has_pending() const noexcept { return pending_len > 0; }
  void push_pending(PendingKind kind, int player, int p0 = 0, int p1 = 0, int p2 = 0);
  PendingFrame pop_pending();
  const PendingFrame& top_pending() const;

  void reset_turn_locks(int player) noexcept;
  void advance_passage_of_time(int player, int new_pos) noexcept;
  void reorder_turn_order_from_passage() noexcept;
  void roll_round_bridges(std::mt19937_64& rng) noexcept;
  std::int8_t take_bridge_die(int bridge, bool from_right);
  int draw_steward_card() noexcept;
  int draw_diplomat_card() noexcept;

  void add_known_lantern_card(int player, ActionCardKind kind, int card_id);
  void add_decree_to_lantern(int player, int decree_id);
  void add_unknown_lantern_card(int player, BeliefCardGroup group,
                                bool also_add_lantern_count = true);

  // ---- External snapshot / AnyMap hydration & determinization ----
  void apply_snapshot(const TheWhiteCastleSnapshot& snap,
                      std::uint64_t hidden_fill_seed = 0x5EED1234ULL);
  TheWhiteCastleSnapshot export_snapshot() const;
  AnyMap pack_init_payload() const;
  void init_from_payload(const AnyMap& payload);

  void randomize_unseen(int observer, std::mt19937_64& rng);
  void randomize_unseen(int observer, std::uint64_t seed);

  // ---- Scoring & endgame tiebreaker: (total_vp, passage_pos, passage_prio) ----
  int inner_castle_courtiers(int player) const noexcept;
  int weighted_training_warriors(int player) const noexcept;
  ScoreBreakdown compute_score_breakdown(int player) const noexcept;
  int compute_total_score(int player) const noexcept;
  std::array<int, kMaxPlayers> compute_final_scores() const noexcept;
  void finalize_endgame_scores() noexcept;
  std::vector<int> first_place() const;

  // ---- Rule engine interface (implemented in thewhitecastle_rules.cpp) ----
  std::vector<ActionId> legal_actions() const;
  void apply_action(ActionId action, std::mt19937_64& rng);
  void apply_action(ActionId action);

  // ---- IGameState overrides ----
  void reset_with_seed(std::uint64_t seed) override;
  int current_player() const override { return current_player_; }
  int first_player() const override { return game_first_player_; }
  bool is_terminal() const override { return terminal_; }
  int num_players() const override { return num_players_; }
  int winner() const override { return winner_; }
  bool is_turn_start() const override;
  std::vector<int> winners() const override;
  std::vector<int> losers() const override;

  StateHash64 state_hash() const override;
  void hash_field_slot(Hasher& h, viz::FieldId fid,
                       const std::vector<int>& idx) const override;
  void hash_field_bulk(Hasher& h, viz::FieldId fid,
                       const viz::VizTensor& v,
                       int perspective) const override;
  void mask_field_slot(viz::FieldId fid,
                       const std::vector<int>& idx) override;
  void mask_field_bulk(viz::FieldId fid,
                       const viz::VizTensor& v,
                       int perspective) override;
  std::any read_field_slot(viz::FieldId fid,
                           const std::vector<int>& idx) const override;
  void write_field_slot(viz::FieldId fid,
                        const std::vector<int>& idx,
                        const std::any& value) override;

 private:
  void clear_all_pods() noexcept;
  int num_players_ = kDefaultPlayers;
};

class TheWhiteCastleBeliefTracker final : public IBeliefTracker {
 public:
  void init(IGameState& state, int perspective, const AnyMap& payload) override;
  void observe_public_event(int actor, ActionId action,
                            const std::vector<PublicEvent>& events) override;
  void randomize_unseen(IGameState& state, int observer,
                        std::mt19937_64& rng) const override;
  std::unique_ptr<IBeliefTracker> clone() const override;
  AnyMap serialize() const override;
};

}  // namespace board_ai::thewhitecastle
