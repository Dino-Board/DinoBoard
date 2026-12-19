#pragma once

// DinoBoard adapter of the Ark Nova rules core (2 players, Map 0).
//
// Hidden information:
//   - hand: per-player membership by card (hand[p][c] = 1 when card c is in p's hand), so a hand
//     of any size needs no slots. Owners see their row; the opponent sees the entries of cards it
//     saw enter the hand (Player::hand_known). Hand sizes are public (part of `public`).
//   - final_cards, tucked (Pouch), private_cards (the cards of the owner's ab_pick / ab_resist
//     frames), final_known (endgame cards the owner returned to the final deck) and stored (Caves'
//     face-down storage): owner only.
//   - deck and final_deck contents are not schema slots; their sizes are public. The tracker
//     resamples them (randomize_unseen).
// Everything else is public and travels as one packed integer vector (field `public`).
//
// The hidden fields above are the source of truth for the matching core members (hand bitmap,
// final cards, tucked cards, private frame cards); `sync_core` writes them into the core state
// before the rules read it. A snapshot apply or a resample only marks the core stale.
//
// Decisions are factored (engine/core/factored_action.h): the atoms chosen so far for the
// pending decision are `prefix`, which is public.

#include <array>
#include <cstdint>
#include <limits>
#include <memory>
#include <random>
#include <vector>

#include "../../engine/core/game_interfaces.h"
#include "../../engine/core/visibility_schema.h"
#include "arknova_core.h"

namespace board_ai::arknova {

constexpr int kPrivateFrames = 4;  // private frames of one player on the stack at once
constexpr int kPrivateCards = 6;
constexpr int kFinalKnown = 17;  // Adapt may put back any number of endgame cards (11 base + 6 MW)
constexpr int kDraftCards = 20;
constexpr int kDraftSlots = 3;
constexpr int kDraftSeenSlots = 5;  // [0..3] Player::draft_seen, [4] mover's 1st chosen draft card in prefix
constexpr int kMaxPrefix = 8;
constexpr std::int16_t kEmptySlot = -1;
// Placeholder written into masked hidden card slots (card ids are int16).
constexpr std::int16_t kHiddenCard = std::numeric_limits<std::int16_t>::min();

// Schema field ids, in declaration order.
enum ArknovaField : viz::FieldId {
  kFieldPublic = 0,
  kFieldHand,
  kFieldFinalCards,
  kFieldTucked,
  kFieldPrivateCards,
  kFieldFinalKnown,
  kFieldStored,
  kFieldDraftPool,
  kFieldDraftKept,
  kFieldDraftSeen,
  kFieldDiscard,
};

// Perspective-invariant public action history accumulated via ArknovaBeliefTracker::observe_public_event
// or bootstrapped from external JSON ("tracker_memory").
struct ArknovaPublicMemory {
  std::array<int, kPlayers> active_discards{};
  std::array<std::array<int, 3>, kPlayers> discard_type{};         // animal, sponsor, project
  std::array<std::array<int, 5>, kPlayers> discard_animal_size{};  // size 1..5
  std::array<std::array<int, kNumIcons>, kPlayers> discard_icons{};
  std::array<int, kPlayers> discard_cost_sum{};
  std::array<int, kPlayers> fresh_blind_draws{};
  std::array<int, kPlayers> total_blind_draws{};
  std::array<int, kPlayers> display_takes{};
  std::array<int, kPlayers> animal_turns{};
  std::array<int, kPlayers> sponsor_turns{};
  std::array<int, kPlayers> assoc_turns{};
  std::array<int, kPlayers> dark_discards{};
  std::array<int, kPlayers> last_dark_hand_before{};
  int take_clock = 0;
  std::array<std::array<int, kCardSlots>, kPlayers> public_take_dark_epoch{};
  std::array<std::array<int, kCardSlots>, kPlayers> public_take_seq{};
};

std::uint64_t state_tracker_fingerprint(const State& s);
void store_parsed_tracker_memory(const State* core_ptr, std::uint64_t fp,
                                 std::shared_ptr<const ArknovaPublicMemory> mem);
std::shared_ptr<const ArknovaPublicMemory> lookup_parsed_tracker_memory(const State* core_ptr, std::uint64_t fp);

class ArknovaState final : public CloneableState<ArknovaState> {
 public:
  ArknovaState();

  static const viz::VisibilitySchema& schema();
  const viz::VisibilitySchema& schema_ref() const override { return schema(); }

  void reset_with_seed(std::uint64_t seed) override;
  // Reset to a core state in the Python engine's JSON layout (arknova_json.h), at its pending decision.
  void reset_from_json(const std::string& json);
  int current_player() const override;
  bool is_terminal() const override { return core.over; }
  int num_players() const override { return kPlayers; }
  int winner() const override;
  std::vector<int> winners() const override;
  std::vector<int> losers() const override;
  bool is_turn_start() const override;

  StateHash64 state_hash() const override;
  void hash_field_slot(Hasher& h, viz::FieldId fid, const std::vector<int>& idx) const override;
  void hash_field_bulk(Hasher& h, viz::FieldId fid, const viz::VizTensor& v, int perspective) const override;
  std::any read_field_slot(viz::FieldId fid, const std::vector<int>& idx) const override;
  void write_field_slot(viz::FieldId fid, const std::vector<int>& idx, const std::any& value) override;
  void mask_field_slot(viz::FieldId fid, const std::vector<int>& idx) override;
  void mask_all_hidden_slots(const viz::VisibilitySchema& schema, int perspective) override;

  // Core state with the hidden fields written in (no-op unless stale).
  State& synced_core() const;
  // After the core changed through the rules: refresh the hidden fields from the core.
  // Visibility is the rules' job (absorb_step).
  void absorb_core();
  void mark_core_stale() { core_stale_ = true; }

  // Public part of the core plus the public adapter fields (prefix).
  void pack_public(std::vector<int>& out) const;
  void unpack_public(const std::vector<int>& in);

  mutable State core;
  std::int16_t hand[kPlayers][kCardSlots];
  std::int16_t final_cards[kPlayers][kMaxFinalCards];
  std::int16_t tucked[kPlayers][kMaxTucked];
  std::int16_t private_cards[kPlayers][kPrivateFrames][kPrivateCards];
  std::int16_t final_known[kPlayers][kFinalKnown];
  std::int16_t stored[kPlayers][kMapPackSlots];
  std::int16_t draft_pool[kPlayers][kDraftSlots];
  std::int16_t draft_kept[kPlayers][kDraftSlots];
  std::int16_t draft_seen[kPlayers][kDraftSeenSlots];
  std::int16_t discard_slots[kCardSlots];
  std::vector<ActionId> prefix;
  // The arknova_bga variant: reset_with_seed deals only Board Game Arena's maps.
  bool bga_maps_only = false;
  // The arknova_mw variant: enables the Marine Worlds expansion.
  bool marine_worlds = false;
  // Optional non-hashed, non-schema external bootstrap pointer (cleared in reset_with_seed/reset_from_json,
  // populated from JSON "tracker_memory" when present).
  mutable std::shared_ptr<const ArknovaPublicMemory> external_tracker_memory;

 private:
  mutable bool core_stale_ = false;
};

// Private frames: ab_pick and ab_resist hold cards only their player sees. Returns the stack
// indices of player p's private frames, bottom first, and the frame's card list offsets.
bool is_private_frame(FrameKind k);
void private_list_offsets(FrameKind k, int* n_off, int* list_off);
std::vector<int> private_frames_of(const State& s, int p);

}  // namespace board_ai::arknova
