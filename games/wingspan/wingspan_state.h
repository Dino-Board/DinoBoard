#pragma once

#include <algorithm>
#include <any>
#include <array>
#include <cstdint>
#include <random>
#include <vector>

#include "../../engine/core/game_interfaces.h"
#include "../../engine/core/visibility_schema.h"
#include "wingspan_data.h"

namespace board_ai::wingspan {

// Compact non-overlapping ActionId layout (bound directly to Token Transformer heads):
//   [0, 179]    Bird card 0..179 (play / discard / tuck from hand / draft display)
//   [180, 182]  Take face-up tray slot 0..2
//   [183, 197]  Own board slot h*5 + c (lay egg / pay egg / repeat target)
//   [198, 200]  Habitat 0..2 (activate without trade / choose play hab / move rightmost)
//   [201, 203]  Habitat 0..2 activate WITH resource trade
//   [204, 210]  Take feeder die: 0..4 single faces, 5=InvOrSeed->Inv, 6=InvOrSeed->Seed
//   [211, 215]  Gain supply food 0..4
//   [216, 220]  Pay or discard personal food 0..4
//   [221, 246]  Keep bonus card 0..25 (setup or draw-bonus power)
//   [247, 278]  5-bit setup mask 0..31 (setup birds mask / setup food mask)
//   [279, 282]  Global control actions (draw deck, reroll feeder, confirm, skip/decline)
constexpr ActionId kActBirdBase = 0;
constexpr ActionId kActTrayBase = kActBirdBase + kNumBirds;                    // 180
constexpr int kNumBoardSlots = kNumHabitats * kMaxHabitatSlots;                // 15
constexpr ActionId kActSlotBase = kActTrayBase + kTraySize;                    // 183
constexpr ActionId kActHabBase = kActSlotBase + kNumBoardSlots;                // 198
constexpr ActionId kActHabTradeBase = kActHabBase + kNumHabitats;              // 201
constexpr int kNumFeederDieActions = 7;                                        // 5 single + 2 dual
constexpr ActionId kActFeederDieBase = kActHabTradeBase + kNumHabitats;        // 204
constexpr ActionId kActFeederInvOrSeedAsInv = kActFeederDieBase + 5;           // 209
constexpr ActionId kActFeederInvOrSeedAsSeed = kActFeederDieBase + 6;          // 210
constexpr ActionId kActGainFoodBase = kActFeederDieBase + kNumFeederDieActions;// 211
constexpr ActionId kActPayFoodBase = kActGainFoodBase + kNumFoods;             // 216
constexpr ActionId kActBonusBase = kActPayFoodBase + kNumFoods;                // 221
constexpr int kNumSetupMasks = 1 << kStartDealBirds;                           // 32
constexpr ActionId kActSetupMaskBase = kActBonusBase + kNumBonuses;            // 247
constexpr ActionId kActDrawDeck = kActSetupMaskBase + kNumSetupMasks;          // 279
constexpr ActionId kActRerollFeeder = kActDrawDeck + 1;                        // 280
constexpr ActionId kActConfirm = kActDrawDeck + 2;                             // 281
constexpr ActionId kActSkipOptional = kActDrawDeck + 3;                        // 282
constexpr int kActionSpace = kActSkipOptional + 1;                             // 283

// Stand-in action IDs returned by public_action() when a hidden choice stays hidden.
constexpr ActionId kPublicHiddenSetupCommit = kActionSpace;                    // 283
constexpr ActionId kPublicHiddenHandCard = kActionSpace + 1;                   // 284
constexpr ActionId kPublicHiddenBonusPick = kActionSpace + 2;                  // 285

constexpr int kMaxPinkQueue = 8;
constexpr int kMaxDisplayBirds = 3;  // N + 1 in 2-player (#9 American Oystercatcher)
constexpr int kMaxBonusDrawChoices = 2;

enum Phase : std::int8_t {
  kPhaseSetup = 0,                      // Simultaneous initial setup (3 commits per seat)
  kPhaseMainTurn = 1,                   // Start of turn: play bird or activate habitat
  kPhasePlayChooseHabitat = 2,          // Pick habitat 0..2 for pending_bird
  kPhasePlayPayFood = 3,                // Pay food (exact / OR / wild / 2-for-1) for pending_bird
  kPhasePlayPayEggs = 4,                // Pay egg cost for column placement
  kPhaseTradeDiscardCard = 5,           // Forest trade: discard 1 bird from hand for +1 die
  kPhaseGainFeederDie = 6,              // Forest action: take pending_count dice from feeder
  kPhaseTradePayFood = 7,               // Grassland trade: pay 1 food for +1 egg
  kPhaseLayEggs = 8,                    // Grassland action: lay pending_count eggs on birds
  kPhaseTradePayEgg = 9,                // Wetland trade: pay 1 egg for +1 card draw
  kPhaseDrawCards = 10,                 // Wetland action: draw pending_count from tray or deck
  kPhasePowerConfirm = 11,              // Confirm or skip an optional bird power
  kPhasePowerChooseSupplyFood = 12,     // Gain/cache chosen food(s) from general supply
  kPhasePowerGainFeederDie = 13,        // Bird power: take die from feeder (filtered/any)
  kPhasePowerMayCache = 14,             // Decide whether just-gained food is cached on bird
  kPhasePowerLayEggs = 15,              // Bird power: lay egg(s) on filtered own bird(s)
  kPhasePowerPayEgg = 16,               // Bird power: discard 1 egg to pay for effect
  kPhasePowerPayFood = 17,              // Bird power: pay 1 food (#21 trade wild / #22 tuck paid)
  kPhasePowerTuckFromHand = 18,         // Bird power: choose 1 card from hand to tuck (or skip)
  kPhasePowerMoveHabitat = 19,          // Bird power (#28): move rightmost bird to new habitat
  kPhasePowerChooseRepeatTarget = 20,   // Bird power (#29/#30): pick brown/predator bird in row
  kPhasePowerChooseBonus = 21,          // White (#36): keep 1 of pending_bonus_choices
  kPhaseDraftDisplay = 22,              // White (#38): alternate drafting from display_birds
  kPhasePowerPlayAdditionalBird = 23,   // White (#41/#42): play extra bird (or skip)
  kPhasePinkResolve = 24,               // Resolve queued opponent/shared reactive power
  kPhaseDiscardHand = 25,               // End-of-turn deferred discard (#13)
};

// Return-continuation tag after an inline sub-phase or pink queue finishes.
enum ResumePoint : std::int8_t {
  kResumeTurnEnd = 0,
  kResumeAfterPlayOnPlay = 1,
  kResumeHabitatChainStart = 2,
  kResumeNextBrownCol = 3,
  kResumeAfterPowerFollowup = 4,
};

struct ScoreBreakdown {
  int birds_vp = 0;
  int bonus_vp = 0;
  int goals_vp = 0;
  int eggs_vp = 0;
  int cached_vp = 0;
  int tucked_vp = 0;
  int total_vp = 0;
  int unused_food = 0;
};

struct WingspanData {
  // Public turn, round, and simultaneous-setup control state
  std::int8_t current_player = 0;
  bool terminal = false;
  std::int8_t winner = -1;
  int ply = 0;
  std::int8_t phase = kPhaseSetup;
  std::uint8_t deck_mode = kDeckBgaArenaModern;
  std::int8_t goal_board_type = kGoalBoardGreen;            // 0 = Green, 1 = Blue
  std::int8_t include_lang_bonuses = 1;                     // 1 = Include (26), 0 = Exclude (22)
  std::int8_t powerful_birds_mode = kPowerfulRemovePlusDuck;// 0 = Include, 1 = Remove Big 4, 2 = Remove + Wood Duck
  std::int8_t include_swift_start = 1;                      // 1 = Shuffle into deck, 0 = Do not use
  std::int8_t round = 0;
  std::int8_t first_player = 0;
  std::int8_t turn_owner = 0;
  std::array<std::int8_t, kNumPlayers> acts_mask{};
  std::array<std::int8_t, kNumPlayers> cubes_left{};
  std::array<std::int8_t, kNumRounds> round_goals{};
  std::array<std::array<std::int8_t, kNumRounds>, kNumPlayers> round_goal_pts{};

  // Public shared zones (feeder active dice sorted non-decreasingly, -1 at tail)
  std::int8_t feeder_count = 0;
  std::array<std::int8_t, kNumFeederDice> feeder_dice{};
  std::array<std::int16_t, kTraySize> tray_birds{};
  std::int8_t display_picks_left = 0;
  std::array<std::int16_t, kMaxDisplayBirds> display_birds{};
  std::int16_t bird_deck_size = 0;
  std::int16_t bird_discard_size = 0;
  std::int8_t bonus_deck_size = 0;
  std::int8_t bonus_discard_size = 0;
  std::array<std::int8_t, kNumBirds> bird_known_discarded{};
  std::array<std::int8_t, kNumBirds> bird_known_tucked{};
  std::array<std::int8_t, kNumBonuses> bonus_known_discarded{};

  // Public per-player supplies, 3x5 tableau, and non-leaking score counters
  std::array<std::array<std::int8_t, kNumFoods>, kNumPlayers> food{};
  std::array<std::array<std::int8_t, kNumHabitats>, kNumPlayers> hab_count{};
  std::array<std::array<std::array<std::int16_t, kMaxHabitatSlots>, kNumHabitats>, kNumPlayers> slot_bird{};
  std::array<std::array<std::array<std::int8_t, kMaxHabitatSlots>, kNumHabitats>, kNumPlayers> slot_eggs{};
  std::array<std::array<std::array<std::int8_t, kMaxHabitatSlots>, kNumHabitats>, kNumPlayers> slot_cached{};
  std::array<std::array<std::array<std::int8_t, kMaxHabitatSlots>, kNumHabitats>, kNumPlayers> slot_tucked{};
  std::array<std::array<std::array<std::int8_t, kMaxHabitatSlots>, kNumHabitats>, kNumPlayers> pink_used{};
  std::array<std::int8_t, kNumPlayers> hand_count{};
  std::array<std::int8_t, kNumPlayers> bonus_count{};
  std::array<std::array<std::int8_t, kNumBirds>, kNumPlayers> hand_known_public{};
  std::array<std::array<std::int8_t, kNumBirds>, kNumPlayers> hand_maybe_public{};
  std::array<int, kNumPlayers> public_vp{};
  std::array<int, kNumPlayers> final_vp{};

  // Public intra-turn sub-phase & reactive pink-power queue state
  std::int8_t resume_point = kResumeTurnEnd;
  std::int8_t active_habitat = kHabNone;
  std::int8_t brown_col = -1;
  std::int8_t active_slot = -1;
  std::int16_t active_spec_bird = -1;
  std::int16_t pending_bird = -1;
  std::int8_t pending_hab = kHabNone;
  std::int8_t pending_forced_hab = kHabNone;
  std::int8_t pending_is_additional = 0;
  std::int8_t pending_trade = 0;
  std::int8_t pending_count = 0;
  std::int8_t pending_cache_dest = 0;
  std::uint8_t pending_food_mask = 0;
  std::int8_t pending_can_reroll = 0;
  std::int8_t pending_nest_filter = kNestNone;
  std::int8_t pending_hab_filter = kHabNone;
  std::int8_t pending_exclude_slot = -1;
  std::uint16_t pending_laid_slot_mask = 0;
  std::int8_t pending_second_actor = -1;
  std::array<std::int8_t, kNumFoods> pending_food_rem{};
  std::int8_t pending_wild_rem = 0;
  std::int8_t pending_is_or_cost = 0;
  std::int8_t pending_sub_half = 0;
  std::uint8_t turn_gained_food_mask = 0;
  std::int8_t pending_eot_discards = 0;
  std::int8_t pink_q_len = 0;
  std::array<std::int8_t, kMaxPinkQueue> pink_q_player{};
  std::array<std::int8_t, kMaxPinkQueue> pink_q_slot{};
  std::array<std::int8_t, kMaxPinkQueue> pink_q_kind{};

  // Owner-only private fields (order-invariant bitmaps + setup/draw choices)
  std::array<std::array<std::int16_t, kStartDealBirds>, kNumPlayers> setup_dealt_birds{};
  std::array<std::array<std::int8_t, kStartDealBonuses>, kNumPlayers> setup_dealt_bonuses{};
  std::array<std::array<std::int8_t, 3>, kNumPlayers> pending_commits{};
  std::array<std::array<std::int8_t, kNumBirds>, kNumPlayers> hand_has_bird{};
  std::array<std::array<std::int8_t, kNumBonuses>, kNumPlayers> bonus_has_card{};
  std::array<std::array<std::int8_t, kMaxBonusDrawChoices>, kNumPlayers> pending_bonus_choices{};
  std::array<std::array<std::int8_t, kNumBonuses>, kNumPlayers> seen_discarded_bonuses{};

  // All-hidden physical draw & face-down discard stacks
  std::array<std::int16_t, kNumBirds> bird_deck{};
  std::array<std::int16_t, kNumBirds> bird_discard{};
  std::array<std::int8_t, kNumBonuses> bonus_deck{};
  std::array<std::int8_t, kNumBonuses> bonus_discard{};

  constexpr bool is_bird_enabled(int bird_id) const {
    return IsBirdEnabledByOptions(bird_id, powerful_birds_mode, include_swift_start);
  }
  constexpr bool is_bonus_enabled(int bonus_id) const {
    return IsBonusEnabledByOptions(bonus_id, include_lang_bonuses);
  }
};

struct WingspanState final : public CloneableState<WingspanState> {
  static constexpr std::int8_t kPlaceholderInt8 = -99;
  static constexpr std::int16_t kPlaceholderInt16 = -99;

  WingspanData data;
  bool randomize_options_on_reset_ = false;
  std::vector<WingspanData> undo_stack_;

  WingspanState();
  explicit WingspanState(DeckMode mode);
  WingspanState(int goal_board, int lang_bonus, int powerful_mode, int swift_start,
                bool randomize_on_reset = false);

  static const viz::VisibilitySchema& schema();

  constexpr bool is_bird_enabled(int bird_id) const { return data.is_bird_enabled(bird_id); }
  constexpr bool is_bonus_enabled(int bonus_id) const { return data.is_bonus_enabled(bonus_id); }
  void set_randomize_options_on_reset(bool v) { randomize_options_on_reset_ = v; }
  bool randomize_options_on_reset() const { return randomize_options_on_reset_; }
  void configure_options(int goal_board, int lang_bonus, int powerful_mode, int swift_start);

  void reset_with_seed(std::uint64_t seed) override;
  void reset_with_seed_and_mode(std::uint64_t seed, DeckMode mode);
  void reset_with_seed_and_options(std::uint64_t seed, int goal_board, int lang_bonus,
                                   int powerful_mode, int swift_start);

  StateHash64 state_hash() const override;
  void hash_field_slot(Hasher& h, viz::FieldId fid, const std::vector<int>& idx) const override;
  void hash_field_bulk(Hasher& h, viz::FieldId fid, const viz::VizTensor& v, int perspective) const override;
  void mask_field_slot(viz::FieldId fid, const std::vector<int>& idx) override;
  std::any read_field_slot(viz::FieldId fid, const std::vector<int>& idx) const override;
  void write_field_slot(viz::FieldId fid, const std::vector<int>& idx, const std::any& value) override;
  const viz::VisibilitySchema& schema_ref() const override { return schema(); }

  // Two-stage simultaneous setup cursor (simultaneous.md recipe):
  // A seat whose masked pending_commits[p][2] is 0 counts as uncommitted so
  // ISMCTS search plays out opponent setup commits without leakage.
  int current_player() const override {
    const auto& d = data;
    if (d.phase == kPhaseSetup) {
      auto uncommitted = [&](int p) {
        const auto& pc = d.pending_commits[static_cast<std::size_t>(p)];
        return pc[0] == 0 || pc[1] == 0 || pc[2] == 0;
      };
      const int cur = d.current_player;
      if (cur >= 0 && cur < kNumPlayers && d.acts_mask[static_cast<std::size_t>(cur)] &&
          uncommitted(cur)) {
        return cur;
      }
      for (int p = 0; p < kNumPlayers; ++p) {
        if (d.acts_mask[static_cast<std::size_t>(p)] && uncommitted(p)) {
          return p;
        }
      }
    }
    return d.current_player;
  }

  int first_player() const override { return data.first_player; }
  int num_players() const override { return kNumPlayers; }
  bool is_terminal() const override { return data.terminal; }
  int winner() const override { return data.winner; }
  bool is_turn_start() const override { return data.phase == kPhaseMainTurn || data.phase == kPhaseSetup; }

  // Reusable state & zone manipulation helpers for rules, encoder, and diff tests.
  void canonicalize_feeder();
  void roll_all_feeder_dice(std::mt19937_64& rng);
  bool can_reroll_feeder() const;
  bool has_feeder_die(DieFace face) const;
  bool remove_feeder_die(DieFace face);

  int draw_bird_card(std::mt19937_64& rng);
  void discard_bird_card(int bird_id, bool publicly_seen);
  int draw_bonus_card(std::mt19937_64& rng);
  void discard_bonus_card(int bonus_id, int seen_by_player = -1);
  void refill_tray(std::mt19937_64& rng);
  void discard_and_refill_tray(std::mt19937_64& rng);

  // Scoring & goal/bonus evaluators (0-discrepancy verified against BGA 2P corpus).
  int total_food_supply(int player) const;
  int total_eggs_on_board(int player) const;
  int total_birds_on_board(int player) const;
  int eval_goal_progress(int player, int goal_id) const;
  int eval_single_bonus(int player, int bonus_id) const;
  ScoreBreakdown compute_score(int player) const;
  void update_public_vp();
  void finalize_game_scores();
  std::array<float, kNumPlayers> final_scores() const;
};

class WingspanValueModel final : public IStateValueModel {
 public:
  float terminal_value_for_player(const IGameState& state, int player) const override;
  std::array<float, kNumPlayers> final_scores(const IGameState& state) const;
};

}  // namespace board_ai::wingspan
