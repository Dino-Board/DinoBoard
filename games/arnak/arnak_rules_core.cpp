#include "games/arnak/arnak_rules.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace board_ai::arnak {

void mix_chance_hash(std::uint64_t* h, std::uint32_t domain, int value) noexcept {
  if (h == nullptr) return;
  std::uint64_t x = *h ^ (static_cast<std::uint64_t>(domain) << 32) ^
                    static_cast<std::uint64_t>(static_cast<std::uint32_t>(value));
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  *h = x ^ (x >> 31);
}

void mix_chance_token(ArnakExecTrace* trace, std::uint32_t domain, int value) noexcept {
  if (trace != nullptr) mix_chance_hash(&trace->chance_hash, domain, value);
}

void record_event(ArnakExecTrace* trace, ArnakEventKind kind, int player, int a, int b, int c) {
  if (trace == nullptr) return;
  trace->events.push_back({kind, static_cast<std::int32_t>(player),
                           static_cast<std::int32_t>(a), static_cast<std::int32_t>(b),
                           static_cast<std::int32_t>(c)});
}

PublicEvent to_public_event(const ArnakEventRecord& ev, int perspective_player) {
  AnyMap payload;
  payload["kind"] = static_cast<int>(ev.kind);
  payload["player"] = static_cast<int>(ev.player);
  int a = ev.a;
  if (ev.kind == kEvCardToDeckTop && ev.b == 0 && ev.player != perspective_player) {
    a = -1;
  } else if (ev.kind == kEvCardExiled && ev.b != 0 && ev.player != perspective_player) {
    // Exiled cards go to the public exile pile in Arnak, so card_instance is public in state_after.
    a = ev.a;
  }
  payload["a"] = a;
  payload["b"] = static_cast<int>(ev.b);
  payload["c"] = static_cast<int>(ev.c);
  return {"arnak_ev", std::move(payload)};
}

namespace rules_internal {

namespace {

template <int N>
std::int8_t pop_stack_front(std::int8_t (&arr)[N], std::int8_t& count) noexcept {
  if (count <= 0) return -1;
  const std::int8_t top = arr[0];
  const int n = static_cast<int>(count);
  for (int i = 0; i + 1 < n; ++i) arr[i] = arr[i + 1];
  arr[n - 1] = -1;
  --count;
  return top;
}

bool can_pay_any_resource_upgrade(const ArnakStateData& s, int p) noexcept {
  return s.resources[p][static_cast<int>(Resource::kTablet)] > 0 ||
         s.resources[p][static_cast<int>(Resource::kArrowhead)] > 0;
}

bool has_any_recruitable_supply_assistant(const ArnakStateData& s, int p) noexcept {
  if (s.player_assistant_count[p] >= kMaxOwnedAssistants) return false;
  for (int i = 0; i < kSupplyAssistants2P; ++i) {
    if (s.supply_assistant_count[i] > 0 && s.supply_assistant_top[i] >= 0) return true;
  }
  return false;
}

bool has_any_upgradable_owned_assistant(const ArnakStateData& s, int p) noexcept {
  for (int i = 0; i < s.player_assistant_count[p]; ++i) {
    if (s.player_assistants[p][i] >= 0 && s.player_assistant_gold[p][i] == 0) return true;
  }
  return false;
}

bool has_any_exhausted_owned_assistant(const ArnakStateData& s, int p) noexcept {
  for (int i = 0; i < s.player_assistant_count[p]; ++i) {
    if (s.player_assistants[p][i] >= 0 && s.player_assistant_exhausted[p][i] != 0) return true;
  }
  return false;
}

bool activate_subphase_now(ArnakStateData& s, SubPhase phase, PendingMode mode, int arg,
                           bool optional_skip, std::mt19937_64* rng, ArnakExecTrace* trace);

}  // namespace

// ---- Hand, Deck, PlayArea, Exile & Fear Helpers ------------------------------------------------

bool hand_contains(const ArnakStateData& s, int p, int card_inst) noexcept {
  if (p < 0 || p >= kNumPlayers || card_inst < 0) return false;
  const int n = std::clamp(static_cast<int>(s.hand_count[p]), 0, kMaxHandSize);
  for (int i = 0; i < n; ++i) {
    if (s.hand[p][i] == card_inst) return true;
  }
  return false;
}

void add_card_to_hand(ArnakStateData& s, int p, int card_inst) {
  if (p < 0 || p >= kNumPlayers || card_inst < 0 || s.hand_count[p] >= kMaxHandSize) return;
  const int n = s.hand_count[p];
  s.hand[p][n] = static_cast<std::int8_t>(card_inst);
  s.hand_count[p] = static_cast<std::int8_t>(n + 1);
  std::sort(s.hand[p], s.hand[p] + (n + 1));
}

bool remove_card_from_hand(ArnakStateData& s, int p, int card_inst) {
  if (p < 0 || p >= kNumPlayers || card_inst < 0) return false;
  const int n = s.hand_count[p];
  for (int i = 0; i < n; ++i) {
    if (s.hand[p][i] == card_inst) {
      for (int j = i; j + 1 < n; ++j) s.hand[p][j] = s.hand[p][j + 1];
      s.hand[p][n - 1] = kEmptyCard;
      s.hand_count[p] = static_cast<std::int8_t>(n - 1);
      return true;
    }
  }
  return false;
}

void add_card_to_play_area(ArnakStateData& s, int p, int card_inst) {
  if (p < 0 || p >= kNumPlayers || card_inst < 0 || s.play_area_count[p] >= kMaxPlayAreaSize) {
    return;
  }
  const int n = s.play_area_count[p];
  s.play_area[p][n] = static_cast<std::int8_t>(card_inst);
  s.play_area_count[p] = static_cast<std::int8_t>(n + 1);
}

bool remove_card_from_play_area(ArnakStateData& s, int p, int card_inst) {
  if (p < 0 || p >= kNumPlayers || card_inst < 0) return false;
  const int n = s.play_area_count[p];
  for (int i = 0; i < n; ++i) {
    if (s.play_area[p][i] == card_inst) {
      for (int j = i; j + 1 < n; ++j) s.play_area[p][j] = s.play_area[p][j + 1];
      s.play_area[p][n - 1] = kEmptyCard;
      s.play_area_count[p] = static_cast<std::int8_t>(n - 1);
      return true;
    }
  }
  return false;
}

void add_card_to_exile(ArnakStateData& s, int card_inst) {
  if (card_inst < 0 || s.exile_count >= kNumCardInstances) return;
  // Fear cards (instances 8..26) return to the public fear supply when exiled!
  if (instance_to_design(card_inst) == kCardFear) {
    if (s.fear_deck_count < kNumFearCards) {
      s.fear_deck[s.fear_deck_count++] = static_cast<std::int8_t>(card_inst);
    }
    return;
  }
  const int n = s.exile_count;
  s.exile_cards[n] = static_cast<std::int8_t>(card_inst);
  s.exile_count = static_cast<std::int8_t>(n + 1);
}

bool remove_card_from_exile(ArnakStateData& s, int card_inst) {
  if (card_inst < 0) return false;
  const int n = s.exile_count;
  for (int i = 0; i < n; ++i) {
    if (s.exile_cards[i] == card_inst) {
      for (int j = i; j + 1 < n; ++j) s.exile_cards[j] = s.exile_cards[j + 1];
      s.exile_cards[n - 1] = kEmptyCard;
      s.exile_count = static_cast<std::int8_t>(n - 1);
      return true;
    }
  }
  return false;
}

void put_card_to_deck_bottom(ArnakStateData& s, int p, int card_inst, bool emit_item_ev,
                             ArnakExecTrace* trace) {
  if (p < 0 || p >= kNumPlayers || card_inst < 0 || s.deck_count[p] >= kMaxPlayerDeckSize) return;
  s.deck[p][s.deck_count[p]++] = static_cast<std::int8_t>(card_inst);
  if (emit_item_ev) record_event(trace, kEvItemToDeckBottom, p, card_inst);
}

void put_card_to_deck_top(ArnakStateData& s, int p, int card_inst, bool known_public,
                          ArnakExecTrace* trace) {
  if (p < 0 || p >= kNumPlayers || card_inst < 0 || s.deck_count[p] >= kMaxPlayerDeckSize) return;
  const int n = s.deck_count[p];
  for (int i = n; i > 0; --i) s.deck[p][i] = s.deck[p][i - 1];
  s.deck[p][0] = static_cast<std::int8_t>(card_inst);
  s.deck_count[p] = static_cast<std::int8_t>(n + 1);
  record_event(trace, kEvCardToDeckTop, p, card_inst, known_public ? 1 : 0);
}

int draw_from_deck_top(ArnakStateData& s, int p, int count, ArnakExecTrace* trace) {
  if (p < 0 || p >= kNumPlayers || count <= 0) return 0;
  int drawn = 0;
  for (int k = 0; k < count; ++k) {
    if (s.deck_count[p] <= 0 || s.hand_count[p] >= kMaxHandSize) break;
    const std::int8_t cid = pop_stack_front(s.deck[p], s.deck_count[p]);
    if (cid < 0) break;
    add_card_to_hand(s, p, cid);
    mix_chance_token(trace, kChanceDrawDeckTop, (p << 8) | static_cast<int>(cid));
    ++drawn;
  }
  if (drawn > 0) record_event(trace, kEvDrawTop, p, drawn);
  return drawn;
}

int draw_from_deck_bottom(ArnakStateData& s, int p, int count, ArnakExecTrace* trace) {
  if (p < 0 || p >= kNumPlayers || count <= 0) return 0;
  int drawn = 0;
  for (int k = 0; k < count; ++k) {
    if (s.deck_count[p] <= 0 || s.hand_count[p] >= kMaxHandSize) break;
    const int idx = s.deck_count[p] - 1;
    const std::int8_t cid = s.deck[p][idx];
    s.deck[p][idx] = kEmptyCard;
    --s.deck_count[p];
    add_card_to_hand(s, p, cid);
    mix_chance_token(trace, kChanceDrawDeckBottom, (p << 8) | static_cast<int>(cid));
    ++drawn;
  }
  if (drawn > 0) record_event(trace, kEvDrawBottom, p, drawn);
  return drawn;
}

void gain_fear_card(ArnakStateData& s, int p, int count, ArnakExecTrace* /*trace*/) {
  if (p < 0 || p >= kNumPlayers || count <= 0) return;
  for (int k = 0; k < count; ++k) {
    if (s.fear_deck_count > 0) {
      const std::int8_t fc = pop_stack_front(s.fear_deck, s.fear_deck_count);
      if (fc >= 0) add_card_to_play_area(s, p, fc);
    } else if (s.fear_tiles[p] < kMaxFearTiles) {
      ++s.fear_tiles[p];
    }
  }
}

void push_site_tile_to_bottom(ArnakStateData& s, int tier, int tile_id, ArnakExecTrace* trace) {
  if (tile_id < 0) return;
  if (tier == 1 && s.l1_site_deck_count < kNumL1SiteTiles) {
    s.l1_site_deck[s.l1_site_deck_count++] = static_cast<std::int8_t>(tile_id);
    record_event(trace, kEvSiteTileToBottom, -1, 1, tile_id);
  } else if (tier == 2 && s.l2_site_deck_count < kNumL2SiteTiles) {
    s.l2_site_deck[s.l2_site_deck_count++] = static_cast<std::int8_t>(tile_id);
    record_event(trace, kEvSiteTileToBottom, -1, 2, tile_id);
  }
}

// ---- Continuation Queue & Turn Lifecycle -------------------------------------------------------

void clear_pending_registers(ArnakStateData& s) noexcept {
  s.pending_mode = kPendNone;
  s.pending_target = -1;
  s.pending_source = -1;
  s.pending_discount = 0;
  s.pending_optional = 0;
  s.pending_count = 0;
  s.pending_flags = 0;
  s.pending_mask = 0;
  for (int i = 0; i < kNumTravelIcons; ++i) s.pending_travel_req[i] = 0;
}

void clear_pending_private(ArnakStateData& s, int p) noexcept {
  if (p < 0 || p >= kNumPlayers) return;
  for (int i = 0; i < kMaxPendingPrivate; ++i) {
    s.pending_private_cards[p][i] = kEmptyCard;
    s.pending_private_assistants[p][i] = -1;
    s.pending_private_bonuses[p][i] = -1;
  }
}

bool push_continuation(ArnakStateData& s, SubPhase phase, PendingMode mode, int arg) noexcept {
  if (s.queued_count >= kMaxQueuedEffects) return false;
  const int idx = s.queued_count++;
  s.queued_phase[idx] = static_cast<std::int8_t>(phase);
  s.queued_mode[idx] = static_cast<std::int8_t>(mode);
  s.queued_arg[idx] = static_cast<std::int8_t>(arg);
  return true;
}

bool push_continuation_front(ArnakStateData& s, SubPhase phase, PendingMode mode,
                             int arg) noexcept {
  if (s.queued_count >= kMaxQueuedEffects) return false;
  const int n = s.queued_count;
  for (int i = n; i > 0; --i) {
    s.queued_phase[i] = s.queued_phase[i - 1];
    s.queued_mode[i] = s.queued_mode[i - 1];
    s.queued_arg[i] = s.queued_arg[i - 1];
  }
  s.queued_phase[0] = static_cast<std::int8_t>(phase);
  s.queued_mode[0] = static_cast<std::int8_t>(mode);
  s.queued_arg[0] = static_cast<std::int8_t>(arg);
  s.queued_count = static_cast<std::int8_t>(n + 1);
  return true;
}

namespace {

bool has_any_site_for_free_overcome(const ArnakStateData& s, int p) noexcept {
  for (int site = 0; site < kNumBoardSites; ++site) {
    if (s.site_occupant[site] == p && s.site_guardian[site] >= 0) return true;
  }
  return false;
}

bool has_any_shared_row_bonus(const ArnakStateData& s, int row) noexcept {
  const auto& track = temple_track(static_cast<TempleId>(s.temple_id));
  for (int n = 0; n < track.num_nodes; ++n) {
    const auto& node = track.nodes[static_cast<std::size_t>(n)];
    if (node.row == row && node.shared_row_bonus_choice && s.node_bonus_count[n] > 0) return true;
  }
  return false;
}

bool activate_subphase_now(ArnakStateData& s, SubPhase phase, PendingMode mode, int arg,
                           bool optional_skip, std::mt19937_64* /*rng*/, ArnakExecTrace* trace) {
  const int p = s.turn_owner;
  switch (phase) {
    case kExileCard: {
      const int flags = (arg > 0) ? arg : 0;
      const bool allow_play = (flags & 1) == 0;
      const bool allow_tile = (flags & 2) != 0;
      if (!has_exilable_card_or_tile(s, p, allow_play, allow_tile)) return false;
      clear_pending_registers(s);
      s.sub_phase = kExileCard;
      s.pending_mode = mode;
      s.pending_flags = static_cast<std::uint8_t>(flags);
      s.pending_optional = optional_skip ? 1 : 0;
      s.current_player = static_cast<std::int8_t>(p);
      return true;
    }
    case kDiscardCard: {
      if (s.hand_count[p] <= 0) return false;
      clear_pending_registers(s);
      s.sub_phase = kDiscardCard;
      s.pending_mode = mode;
      s.pending_target = static_cast<std::int8_t>(arg);
      s.pending_optional = optional_skip ? 1 : 0;
      s.current_player = static_cast<std::int8_t>(p);
      return true;
    }
    case kResourceUpgrade: {
      const bool can_idol_slot =
          (s.supply_idols[p] > 0 && s.idol_slots_used[p] < kIdolSlotsPerPlayer);
      if (!can_pay_any_resource_upgrade(s, p) && !can_idol_slot) return false;
      clear_pending_registers(s);
      s.sub_phase = kResourceUpgrade;
      s.pending_mode = mode;
      s.pending_optional = optional_skip ? 1 : 0;
      s.current_player = static_cast<std::int8_t>(p);
      return true;
    }
    case kSelectMarketCard: {
      const int disc = (arg > 0) ? arg : 0;
      if (!has_any_acquirable_market_slot(s, p, mode, disc)) return false;
      clear_pending_registers(s);
      s.sub_phase = kSelectMarketCard;
      s.pending_mode = mode;
      s.pending_discount = static_cast<std::int8_t>(disc);
      s.pending_optional = optional_skip ? 1 : 0;
      s.current_player = static_cast<std::int8_t>(p);
      return true;
    }
    case kSelectAssistant: {
      if (mode == kAsstRecruitSilver && !has_any_recruitable_supply_assistant(s, p)) return false;
      if (mode == kAsstUpgradeOwned && !has_any_upgradable_owned_assistant(s, p)) return false;
      if (mode == kAsstRefreshOwned && !has_any_exhausted_owned_assistant(s, p)) return false;
      if (mode == kAsstSnakeRescue) {
        if (s.snake_rescue_count <= 0 || s.player_assistant_count[p] >= kMaxOwnedAssistants) {
          return false;
        }
        clear_pending_private(s, p);
        s.pending_private_assistants[p][0] = s.snake_rescue_top;
        mix_chance_token(trace, kChanceRevealSnakeRescue, s.snake_rescue_top);
        for (int u = 0; u < s.snake_rescue_count - 1 && u < 3; ++u) {
          s.pending_private_assistants[p][1 + u] = s.snake_rescue_under[u];
          mix_chance_token(trace, kChanceRevealSnakeRescue, s.snake_rescue_under[u]);
        }
      }
      clear_pending_registers(s);
      s.sub_phase = kSelectAssistant;
      s.pending_mode = mode;
      s.pending_optional = (mode == kAsstSnakeRescue) ? 0 : (optional_skip ? 1 : 0);
      s.current_player = static_cast<std::int8_t>(p);
      return true;
    }
    case kSelectSite: {
      if (mode == kSiteFreeOvercomeGuardian && !has_any_site_for_free_overcome(s, p)) return false;
      clear_pending_registers(s);
      s.sub_phase = kSelectSite;
      s.pending_mode = mode;
      s.pending_target = static_cast<std::int8_t>(arg);
      s.pending_optional = optional_skip ? 1 : 0;
      s.current_player = static_cast<std::int8_t>(p);
      return true;
    }
    case kSelectResearchBonus: {
      if (arg >= 0) {
        if (!has_any_shared_row_bonus(s, arg)) return false;
        clear_pending_registers(s);
        s.sub_phase = kSelectResearchBonus;
        s.pending_source = static_cast<std::int8_t>(arg);
        s.pending_optional = 0;
        s.current_player = static_cast<std::int8_t>(p);
        return true;
      }
      if (s.lost_temple_bonus_count <= 0) return false;
      clear_pending_private(s, p);
      for (int i = 0; i < s.lost_temple_bonus_count && i < kMaxPendingPrivate; ++i) {
        s.pending_private_bonuses[p][i] = s.lost_temple_bonus_stack[i];
        mix_chance_token(trace, kChanceRevealLostTempleBonus, s.lost_temple_bonus_stack[i]);
      }
      clear_pending_registers(s);
      s.sub_phase = kSelectResearchBonus;
      s.pending_source = -1;
      s.pending_optional = 0;
      s.current_player = static_cast<std::int8_t>(p);
      return true;
    }
    default: {
      clear_pending_registers(s);
      s.sub_phase = static_cast<std::int8_t>(phase);
      s.pending_mode = mode;
      s.pending_target = static_cast<std::int8_t>(arg);
      s.pending_optional = optional_skip ? 1 : 0;
      s.current_player = static_cast<std::int8_t>(p);
      return true;
    }
  }
}

}  // namespace

void enter_or_queue_subphase(ArnakStateData& s, SubPhase phase, PendingMode mode, int arg,
                             bool optional_skip, ArnakExecTrace* trace) {
  if (s.sub_phase == kTurnAction) {
    if (activate_subphase_now(s, phase, mode, arg, optional_skip, nullptr, trace)) return;
  } else {
    push_continuation(s, phase, mode, arg);
  }
}

void advance_continuation(ArnakStateData& s, std::mt19937_64& rng, ArnakExecTrace* trace) {
  clear_pending_registers(s);
  while (s.queued_count > 0) {
    const auto q_phase = static_cast<SubPhase>(s.queued_phase[0]);
    const auto q_mode = static_cast<PendingMode>(s.queued_mode[0]);
    const int q_arg = s.queued_arg[0];
    const int n = s.queued_count;
    for (int i = 0; i + 1 < n; ++i) {
      s.queued_phase[i] = s.queued_phase[i + 1];
      s.queued_mode[i] = s.queued_mode[i + 1];
      s.queued_arg[i] = s.queued_arg[i + 1];
    }
    s.queued_phase[n - 1] = 0;
    s.queued_mode[n - 1] = 0;
    s.queued_arg[n - 1] = 0;
    s.queued_count = static_cast<std::int8_t>(n - 1);

    const bool opt = !((q_phase == kDiscardCard && q_mode != kDiscardForJewel) ||
                       q_phase == kSelectResearchBonus || q_phase == kBinaryChoice);
    if (activate_subphase_now(s, q_phase, q_mode, q_arg, opt, &rng, trace)) return;
  }
  s.sub_phase = kTurnAction;
  s.current_player = s.turn_owner;
  if (s.passed[s.turn_owner] != 0) {
    end_player_turn(s, rng, trace);
  }
}

void finish_main_or_free_step(ArnakStateData& s, bool was_main_action, std::mt19937_64& rng,
                              ArnakExecTrace* trace) {
  if (was_main_action) s.main_action_done = 1;
  if (s.sub_phase == kTurnAction) {
    advance_continuation(s, rng, trace);
  }
}

void end_player_turn(ArnakStateData& s, std::mt19937_64& rng, ArnakExecTrace* trace) {
  const int p = s.turn_owner;
  s.main_action_done = 0;
  clear_pending_registers(s);
  clear_pending_private(s, p);
  s.queued_count = 0;

  if (s.passed[0] != 0 && s.passed[1] != 0) {
    begin_round_end_cleanup(s, rng, trace);
    return;
  }
  const int opp = 1 - p;
  const int next_p = (s.passed[opp] == 0) ? opp : p;
  s.turn_owner = static_cast<std::int8_t>(next_p);
  s.current_player = static_cast<std::int8_t>(next_p);
  s.sub_phase = kTurnAction;
}

void pass_player_for_round(ArnakStateData& s, int p, std::mt19937_64& rng, ArnakExecTrace* trace) {
  s.passed[p] = 1;
  s.main_action_done = 1;
  record_event(trace, kEvActionSummary, p, kCatPassRound, 0);
  if (s.sub_phase == kTurnAction && s.queued_count == 0) {
    end_player_turn(s, rng, trace);
  }
}

// ---- Travel Feasibility & Micro-Step Payment Solver --------------------------------------------

bool hall_travel_covers(const TravelVec& avail, const TravelVec& req) noexcept {
  const int req_b = std::max<int>(0, req[static_cast<int>(TravelIcon::kBoot)]);
  const int req_c = std::max<int>(0, req[static_cast<int>(TravelIcon::kCar)]);
  const int req_s = std::max<int>(0, req[static_cast<int>(TravelIcon::kBoat)]);
  const int req_p = std::max<int>(0, req[static_cast<int>(TravelIcon::kPlane)]);

  const int av_b = std::max<int>(0, avail[static_cast<int>(TravelIcon::kBoot)]);
  const int av_c = std::max<int>(0, avail[static_cast<int>(TravelIcon::kCar)]);
  const int av_s = std::max<int>(0, avail[static_cast<int>(TravelIcon::kBoat)]);
  const int av_p = std::max<int>(0, avail[static_cast<int>(TravelIcon::kPlane)]);

  if (av_p < req_p) return false;
  const int rem_p = av_p - req_p;
  const int def_c = std::max(0, req_c - av_c);
  const int def_s = std::max(0, req_s - av_s);
  if (rem_p < def_c + def_s) return false;

  const int sur_c = std::max(0, av_c - req_c);
  const int sur_s = std::max(0, av_s - req_s);
  const int rem_p2 = rem_p - def_c - def_s;
  return (av_b + sur_c + sur_s + rem_p2) >= req_b;
}

TravelVec card_travel_value(const ArnakStateData& s, int p, int card_inst) noexcept {
  if (card_inst < 0 || card_inst >= kNumCardInstances) return {0, 0, 0, 0};
  const TravelVec base = card_instance_spec(card_inst).travel;
  if (p >= 0 && p < kNumPlayers && s.ocarina_active[p] != 0) {
    const int tot = static_cast<int>(base[0]) + static_cast<int>(base[1]) +
                    static_cast<int>(base[2]) + static_cast<int>(base[3]);
    return {0, 0, 0, static_cast<std::int8_t>(tot)};
  }
  return base;
}

namespace {

void add_travel_vec(TravelVec& acc, const TravelVec& v) noexcept {
  for (int i = 0; i < kNumTravelIcons; ++i) {
    acc[static_cast<std::size_t>(i)] =
        static_cast<std::int8_t>(acc[static_cast<std::size_t>(i)] + v[static_cast<std::size_t>(i)]);
  }
}

TravelVec guardian_boon_travel(const ArnakStateData& s, int p, GuardianBoon boon) noexcept {
  const bool ocarina = (p >= 0 && p < kNumPlayers && s.ocarina_active[p] != 0);
  switch (boon) {
    case GuardianBoon::kTravelPlane:
      return {0, 0, 0, 1};
    case GuardianBoon::kTravelCar:
      return ocarina ? TravelVec{0, 0, 0, 1} : TravelVec{0, 1, 0, 0};
    case GuardianBoon::kTravelBoat:
      return ocarina ? TravelVec{0, 0, 0, 1} : TravelVec{0, 0, 1, 0};
    default:
      return {0, 0, 0, 0};
  }
}

// Reduces `req` using a single provider `prov`, assigning any leftover Planes to whichever of
// Car/Boat has larger deficit relative to `rest_avail` (provably preserving Hall feasibility!).
TravelVec reduce_travel_req_with_provider(const TravelVec& req, const TravelVec& prov,
                                          const TravelVec& rest_avail) noexcept {
  int b = std::max<int>(0, req[0]);
  int c = std::max<int>(0, req[1]);
  int s = std::max<int>(0, req[2]);
  int p = std::max<int>(0, req[3]);

  b = std::max(0, b - static_cast<int>(prov[0]));

  const int vc = std::max<int>(0, prov[1]);
  const int uc = std::min(c, vc);
  c -= uc;
  b = std::max(0, b - (vc - uc));

  const int vs = std::max<int>(0, prov[2]);
  const int us = std::min(s, vs);
  s -= us;
  b = std::max(0, b - (vs - us));

  int vp = std::max<int>(0, prov[3]);
  const int up = std::min(p, vp);
  p -= up;
  vp -= up;

  const int rest_c = std::max<int>(0, rest_avail[1]);
  const int rest_s = std::max<int>(0, rest_avail[2]);
  while (vp > 0) {
    --vp;
    if (c > 0 && (s == 0 || (c - rest_c) >= (s - rest_s))) {
      --c;
    } else if (s > 0) {
      --s;
    } else if (b > 0) {
      --b;
    }
  }
  return {static_cast<std::int8_t>(b), static_cast<std::int8_t>(c),
          static_cast<std::int8_t>(s), static_cast<std::int8_t>(p)};
}

bool provider_reduces_any_req(const TravelVec& req, const TravelVec& prov) noexcept {
  const TravelVec after = reduce_travel_req_with_provider(req, prov, {0, 0, 0, 0});
  return (after[0] + after[1] + after[2] + after[3]) < (req[0] + req[1] + req[2] + req[3]);
}

bool can_pay_travel_after_action(const ArnakStateData& s, int p, const TravelVec& next_req,
                                 bool reserve_one_hand_card, int exclude_card_a,
                                 int reserved_coins, int exclude_asst_id,
                                 int exclude_guardian_id) noexcept {
  if (next_req[0] <= 0 && next_req[1] <= 0 && next_req[2] <= 0 && next_req[3] <= 0) {
    if (!reserve_one_hand_card) return true;
    const int rem_cards = s.hand_count[p] - (exclude_card_a >= 0 ? 1 : 0);
    return rem_cards >= 1;
  }
  if (!reserve_one_hand_card) {
    const TravelVec avail = total_available_travel(s, p, exclude_card_a, reserved_coins,
                                                   exclude_asst_id, exclude_guardian_id);
    return hall_travel_covers(avail, next_req);
  }
  // Must leave at least 1 card in hand unspent after completing travel.
  for (int i = 0; i < s.hand_count[p]; ++i) {
    const int cid = s.hand[p][i];
    if (cid == exclude_card_a) continue;
    TravelVec avail = total_available_travel(s, p, exclude_card_a, reserved_coins,
                                             exclude_asst_id, exclude_guardian_id);
    const TravelVec cv = card_travel_value(s, p, cid);
    for (int k = 0; k < kNumTravelIcons; ++k) {
      avail[static_cast<std::size_t>(k)] = static_cast<std::int8_t>(
          std::max(0, static_cast<int>(avail[static_cast<std::size_t>(k)]) -
                          static_cast<int>(cv[static_cast<std::size_t>(k)])));
    }
    if (hall_travel_covers(avail, next_req)) return true;
  }
  return false;
}

}  // namespace

TravelVec total_available_travel(const ArnakStateData& s, int p, int exclude_card_inst,
                                 int reserved_coins, int exclude_asst_id,
                                 int exclude_guardian_id) noexcept {
  TravelVec tot{0, 0, 0, 0};
  if (p < 0 || p >= kNumPlayers) return tot;

  for (int i = 0; i < s.hand_count[p]; ++i) {
    const int cid = s.hand[p][i];
    if (cid < 0 || cid == exclude_card_inst) continue;
    add_travel_vec(tot, card_travel_value(s, p, cid));
  }

  const auto& asst_specs = assistants();
  for (int i = 0; i < s.player_assistant_count[p]; ++i) {
    const int aid = s.player_assistants[p][i];
    if (aid < 0 || aid >= kNumAssistants || aid == exclude_asst_id) continue;
    if (s.player_assistant_exhausted[p][i] != 0) continue;
    const auto& spec = asst_specs[static_cast<std::size_t>(aid)];
    const auto& side = (s.player_assistant_gold[p][i] != 0) ? spec.gold : spec.silver;
    if (side.effect == AssistantEffect::kResOrTravel) {
      add_travel_vec(tot, side.travel_alt);
    }
  }

  const auto& g_specs = guardians();
  for (int i = 0; i < s.player_guardian_count[p]; ++i) {
    const int gid = s.player_guardians[p][i];
    if (gid < 0 || gid >= kNumGuardians || gid == exclude_guardian_id) continue;
    if (s.player_guardian_boon_used[p][i] != 0) continue;
    add_travel_vec(tot, guardian_boon_travel(s, p, g_specs[static_cast<std::size_t>(gid)].boon));
  }

  const int avail_coins =
      std::max(0, static_cast<int>(s.resources[p][static_cast<int>(Resource::kCoin)]) -
                      std::max(0, reserved_coins));
  tot[static_cast<int>(TravelIcon::kPlane)] =
      static_cast<std::int8_t>(tot[static_cast<int>(TravelIcon::kPlane)] + (avail_coins / 2));
  return tot;
}

TravelVec apply_travel_discount(const TravelVec& raw_req, const TravelVec& avail_after,
                                const TravelVec& discount) noexcept {
  return reduce_travel_req_with_provider(raw_req, discount, avail_after);
}

bool can_pay_travel(const ArnakStateData& s, int p, const TravelVec& req, int exclude_card_inst,
                    int reserved_coins) noexcept {
  return hall_travel_covers(total_available_travel(s, p, exclude_card_inst, reserved_coins), req);
}

bool travel_req_satisfied(const ArnakStateData& s) noexcept {
  return s.pending_travel_req[0] <= 0 && s.pending_travel_req[1] <= 0 &&
         s.pending_travel_req[2] <= 0 && s.pending_travel_req[3] <= 0;
}

void begin_travel_payment(ArnakStateData& s, int p, const TravelVec& req, PendingMode mode,
                          int target, int discount, std::mt19937_64* rng, ArnakExecTrace* trace) {
  clear_pending_registers(s);
  s.pending_mode = mode;
  s.pending_target = static_cast<std::int8_t>(target);
  s.pending_discount = static_cast<std::int8_t>(discount);
  for (int i = 0; i < kNumTravelIcons; ++i) s.pending_travel_req[i] = std::max<std::int8_t>(0, req[i]);

  if (travel_req_satisfied(s)) {
    if (rng != nullptr) {
      if (mode == kTravelDigSite || mode == kTravelDiscoverSite) {
        complete_site_travel(s, *rng, trace);
      } else if (mode == kTravelGuardianCost) {
        complete_overcome_guardian(s, p, target, *rng, trace);
      } else if (mode == kTravelAssistantBoot) {
        ++s.resources[p][static_cast<int>(Resource::kArrowhead)];
        advance_continuation(s, *rng, trace);
      } else if (mode == kTravelCardCost) {
        s.sub_phase = kTurnAction;
        if (target >= 0) resolve_card_effect(s, p, target, true, *rng, trace);
        if (s.sub_phase == kTurnAction) advance_continuation(s, *rng, trace);
      }
    }
    return;
  }
  s.sub_phase = kPayTravel;
  s.current_player = static_cast<std::int8_t>(p);
}

void legal_pay_travel_actions(const ArnakStateData& s, std::vector<ActionId>* out) {
  const int p = s.current_player;
  const TravelVec req = {s.pending_travel_req[0], s.pending_travel_req[1],
                         s.pending_travel_req[2], s.pending_travel_req[3]};
  const bool reserve_card = (s.pending_flags & 1U) != 0U;

  // 1. Hand cards (kActCardSecondaryBase + cid).
  for (int i = 0; i < s.hand_count[p]; ++i) {
    const int cid = s.hand[p][i];
    if (cid < 0) continue;
    const TravelVec pv = card_travel_value(s, p, cid);
    if (!provider_reduces_any_req(req, pv)) continue;
    const TravelVec rest = total_available_travel(s, p, cid, 0, -1, -1);
    const TravelVec next_req = reduce_travel_req_with_provider(req, pv, rest);
    if (can_pay_travel_after_action(s, p, next_req, reserve_card, cid, 0, -1, -1)) {
      out->push_back(encode_card_secondary(cid));
    }
  }

  // 2. Ready travel assistants #8, #9, #10 (kActAssistantSecondaryBase + aid).
  const auto& asst_specs = assistants();
  for (int i = 0; i < s.player_assistant_count[p]; ++i) {
    const int aid = s.player_assistants[p][i];
    if (aid < 0 || aid >= kNumAssistants || s.player_assistant_exhausted[p][i] != 0) continue;
    const auto& spec = asst_specs[static_cast<std::size_t>(aid)];
    const auto& side = (s.player_assistant_gold[p][i] != 0) ? spec.gold : spec.silver;
    if (side.effect != AssistantEffect::kResOrTravel) continue;
    if (!provider_reduces_any_req(req, side.travel_alt)) continue;
    const TravelVec rest = total_available_travel(s, p, -1, 0, aid, -1);
    const TravelVec next_req = reduce_travel_req_with_provider(req, side.travel_alt, rest);
    if (can_pay_travel_after_action(s, p, next_req, reserve_card, -1, 0, aid, -1)) {
      out->push_back(encode_assistant_secondary(aid));
    }
  }

  // 3. Unused overcome Guardian travel boons (kActGuardianBoonBase + gid).
  const auto& g_specs = guardians();
  for (int i = 0; i < s.player_guardian_count[p]; ++i) {
    const int gid = s.player_guardians[p][i];
    if (gid < 0 || gid >= kNumGuardians || s.player_guardian_boon_used[p][i] != 0) continue;
    const TravelVec gv = guardian_boon_travel(s, p, g_specs[static_cast<std::size_t>(gid)].boon);
    if (!provider_reduces_any_req(req, gv)) continue;
    const TravelVec rest = total_available_travel(s, p, -1, 0, -1, gid);
    const TravelVec next_req = reduce_travel_req_with_provider(req, gv, rest);
    if (can_pay_travel_after_action(s, p, next_req, reserve_card, -1, 0, -1, gid)) {
      out->push_back(encode_guardian_boon(gid));
    }
  }

  // 4. Spend 2 Coins for 1 Plane (kActPayCoinsForPlane = 329).
  if (s.resources[p][static_cast<int>(Resource::kCoin)] >= 2) {
    const TravelVec cv{0, 0, 0, 1};
    if (provider_reduces_any_req(req, cv)) {
      const TravelVec rest = total_available_travel(s, p, -1, 2, -1, -1);
      const TravelVec next_req = reduce_travel_req_with_provider(req, cv, rest);
      if (can_pay_travel_after_action(s, p, next_req, reserve_card, -1, 2, -1, -1)) {
        out->push_back(kActPayCoinsForPlane);
      }
    }
  }
}

void apply_pay_travel_action(ArnakStateData& s, ActionId action, std::mt19937_64& rng,
                             ArnakExecTrace* trace) {
  const int p = s.current_player;
  const TravelVec req = {s.pending_travel_req[0], s.pending_travel_req[1],
                         s.pending_travel_req[2], s.pending_travel_req[3]};
  TravelVec prov{0, 0, 0, 0};

  if (const int cid = decode_card_secondary(action); cid >= 0) {
    prov = card_travel_value(s, p, cid);
    remove_card_from_hand(s, p, cid);
    add_card_to_play_area(s, p, cid);
    record_event(trace, kEvCardPlayed, p, cid);
  } else if (const int aid = decode_assistant_secondary(action); aid >= 0) {
    const int slot = find_owned_assistant_slot(s, p, aid);
    if (slot >= 0) {
      const auto& spec = assistants()[static_cast<std::size_t>(aid)];
      const auto& side = (s.player_assistant_gold[p][slot] != 0) ? spec.gold : spec.silver;
      prov = side.travel_alt;
      s.player_assistant_exhausted[p][slot] = 1;
    }
  } else if (const int gid = decode_guardian_boon(action); gid >= 0) {
    for (int i = 0; i < s.player_guardian_count[p]; ++i) {
      if (s.player_guardians[p][i] == gid && s.player_guardian_boon_used[p][i] == 0) {
        prov = guardian_boon_travel(s, p, guardians()[static_cast<std::size_t>(gid)].boon);
        s.player_guardian_boon_used[p][i] = 1;
        break;
      }
    }
  } else if (action == kActPayCoinsForPlane) {
    s.resources[p][static_cast<int>(Resource::kCoin)] =
        static_cast<std::int8_t>(s.resources[p][static_cast<int>(Resource::kCoin)] - 2);
    prov = {0, 0, 0, 1};
  }

  const TravelVec rest = total_available_travel(s, p);
  const TravelVec next_req = reduce_travel_req_with_provider(req, prov, rest);
  for (int i = 0; i < kNumTravelIcons; ++i) s.pending_travel_req[i] = next_req[i];

  if (!travel_req_satisfied(s)) return;

  const auto mode = static_cast<PendingMode>(s.pending_mode);
  const int target = s.pending_target;
  if (mode == kTravelDigSite || mode == kTravelDiscoverSite) {
    complete_site_travel(s, rng, trace);
  } else if (mode == kTravelGuardianCost) {
    complete_overcome_guardian(s, p, target, rng, trace);
  } else if (mode == kTravelAssistantBoot) {
    clear_pending_registers(s);
    s.sub_phase = kTurnAction;
    ++s.resources[p][static_cast<int>(Resource::kArrowhead)];
    advance_continuation(s, rng, trace);
  } else if (mode == kTravelCardCost) {
    clear_pending_registers(s);
    s.sub_phase = kTurnAction;
    if (target >= 0) resolve_card_effect(s, p, target, true, rng, trace);
    if (s.sub_phase == kTurnAction) advance_continuation(s, rng, trace);
  }
}

// ---- Market Row & Buying / Gaining Cards -------------------------------------------------------

bool is_artifact_market_slot(const ArnakStateData& s, int slot) noexcept {
  if (slot == 7) return true;
  if (slot == 6) return false;
  return slot >= 0 && slot < s.moon_staff_split;
}

void refill_market_slot(ArnakStateData& s, int slot, ArnakExecTrace* trace) {
  if (slot < 0 || slot >= kMarketRowSize) return;
  if (slot < s.moon_staff_split) {
    // Artifact side (left of Moon Staff): slide existing Artifacts right toward Moon Staff,
    // deal new Artifact into slot 0 (closest to Artifact deck on far left).
    for (int i = slot; i > 0; --i) s.card_row[i] = s.card_row[i - 1];
    if (s.artifact_deck_count > 0) {
      s.card_row[0] = pop_stack_front(s.artifact_deck, s.artifact_deck_count);
      mix_chance_token(trace, kChanceMarketRefill, s.card_row[0]);
    } else {
      s.card_row[0] = kEmptyCard;
    }
  } else {
    // Item side (right of Moon Staff): slide existing Items left toward Moon Staff,
    // deal new Item into slot 5 (closest to Item deck on far right).
    for (int i = slot; i + 1 < kMarketRowSize; ++i) s.card_row[i] = s.card_row[i + 1];
    if (s.item_deck_count > 0) {
      s.card_row[kMarketRowSize - 1] = pop_stack_front(s.item_deck, s.item_deck_count);
      mix_chance_token(trace, kChanceMarketRefill, s.card_row[kMarketRowSize - 1]);
    } else {
      s.card_row[kMarketRowSize - 1] = kEmptyCard;
    }
  }
}

namespace {

int market_slot_card(const ArnakStateData& s, int slot) noexcept {
  if (slot >= 0 && slot < kMarketRowSize) return s.card_row[slot];
  if (slot == 6) return (s.item_deck_count > 0) ? s.item_deck[0] : kEmptyCard;
  if (slot == 7) return (s.artifact_deck_count > 0) ? s.artifact_deck[0] : kEmptyCard;
  return kEmptyCard;
}

}  // namespace

int effective_market_card_cost(const ArnakStateData& /*s*/, int card_inst, PendingMode mode,
                               int discount) noexcept {
  if (card_inst < 0 || card_inst >= kNumCardInstances) return 999;
  if (mode == kMarketFreeArtifact || mode == kMarketAirdrop || mode == kMarketMonkeyMedallion) {
    return 0;
  }
  const int base = card_instance_spec(card_inst).buy_cost;
  return std::max(0, base - std::max(0, discount));
}

bool can_acquire_market_slot(const ArnakStateData& s, int p, int slot, PendingMode mode,
                             int discount) noexcept {
  if (slot < 0 || slot >= kMarketRowSize) return false;
  const int cid = market_slot_card(s, slot);
  if (cid < 0) return false;
  const bool is_art = is_artifact_market_slot(s, slot);
  const auto& spec = card_instance_spec(cid);

  switch (mode) {
    case kMarketNormalBuy:
      break;
    case kMarketFreeArtifact:
    case kMarketArtifactDiscount:
    case kMarketPrecisionCompass:
    case kMarketWhip:
      if (!is_art) return false;
      break;
    case kMarketItemDiscount:
    case kMarketFishingRod:
      if (is_art) return false;
      break;
    case kMarketAirdrop:
    case kMarketMonkeyMedallion:
      if (is_art || spec.buy_cost > discount) return false;
      break;
    default:
      return false;
  }

  const int cost = effective_market_card_cost(s, cid, mode, discount);
  const auto res_idx =
      static_cast<int>(is_art ? Resource::kCompass : Resource::kCoin);
  return s.resources[p][res_idx] >= cost;
}

bool has_any_acquirable_market_slot(const ArnakStateData& s, int p, PendingMode mode,
                                    int discount) noexcept {
  for (int slot = 0; slot < kMarketRowSize; ++slot) {
    if (can_acquire_market_slot(s, p, slot, mode, discount)) return true;
  }
  return false;
}

void legal_select_market_actions(const ArnakStateData& s, std::vector<ActionId>* out) {
  const int p = s.current_player;
  const auto mode = static_cast<PendingMode>(s.pending_mode);
  const int disc = s.pending_discount;
  for (int slot = 0; slot < kMarketRowSize; ++slot) {
    if (can_acquire_market_slot(s, p, slot, mode, disc)) {
      out->push_back(encode_market_slot(slot));
    }
  }
  if (s.pending_optional != 0 || out->empty()) {
    out->push_back(kActConfirmOrSkip);
  }
}

void buy_market_card(ArnakStateData& s, int p, int slot, PendingMode mode, int discount,
                     std::mt19937_64& rng, ArnakExecTrace* trace) {
  if (slot < 0 || slot >= kMarketRowSize) return;
  const int cid = s.card_row[slot];
  if (cid < 0) return;
  const bool is_art = is_artifact_market_slot(s, slot);
  const auto& spec = card_instance_spec(cid);
  const int cost = effective_market_card_cost(s, cid, mode, discount);
  const auto res_idx = static_cast<int>(is_art ? Resource::kCompass : Resource::kCoin);
  s.resources[p][res_idx] = static_cast<std::int8_t>(s.resources[p][res_idx] - cost);

  if (mode == kMarketNormalBuy) {
    s.main_action_done = 1;
    record_event(trace, kEvActionSummary, p, kCatBuyMarket, cid, slot);
  }

  refill_market_slot(s, slot, trace);
  clear_pending_registers(s);
  s.sub_phase = kTurnAction;

  if (is_art) {
    add_card_to_play_area(s, p, cid);
    resolve_card_effect(s, p, spec.design_id, /*from_artifact_buy=*/true, rng, trace);
    if (s.sub_phase == kTurnAction) advance_continuation(s, rng, trace);
    return;
  }

  if (mode == kMarketAirdrop || mode == kMarketMonkeyMedallion || mode == kMarketWhip) {
    add_card_to_hand(s, p, cid);
    record_event(trace, kEvCardToHandPublic, p, cid);
  } else if (mode == kMarketPrecisionCompass || mode == kMarketFishingRod) {
    put_card_to_deck_top(s, p, cid, /*known_public=*/true, trace);
  } else {
    put_card_to_deck_bottom(s, p, cid, /*emit_item_ev=*/true, trace);
  }
  advance_continuation(s, rng, trace);
}

// ---- Sites (Dig / Discover / Effects) & Guardians (Overcome / Boons) ---------------------------

bool can_activate_site_effect(const ArnakStateData& s, int p, int tier, int tile_id) noexcept {
  if (tile_id < 0) return false;
  if (tier == 0) {
    if (tile_id >= kNumCampsites) return false;
    if (campsite_specs()[static_cast<std::size_t>(tile_id)].pay_card_for_jewel) {
      return s.hand_count[p] >= 1;
    }
    return true;
  }
  if (tier == 1) return tile_id < kNumL1SiteTiles;
  if (tier == 2) return tile_id < kNumL2SiteTiles;
  return false;
}

void resolve_site_tile_effect(ArnakStateData& s, int p, int tier, int tile_id,
                              std::mt19937_64& /*rng*/, ArnakExecTrace* trace) {
  if (!can_activate_site_effect(s, p, tier, tile_id)) return;
  const SiteTileSpec& spec = (tier == 0)
                                 ? campsite_specs()[static_cast<std::size_t>(tile_id)]
                                 : (tier == 1 ? l1_site_tiles()[static_cast<std::size_t>(tile_id)]
                                              : l2_site_tiles()[static_cast<std::size_t>(tile_id)]);
  if (spec.pay_card_for_jewel) {
    enter_or_queue_subphase(s, kDiscardCard, kDiscardForJewel, -1, /*optional_skip=*/true);
    return;
  }
  if (spec.or_buy_item_disc1) {
    if (has_any_acquirable_market_slot(s, p, kMarketItemDiscount, 99)) {
      enter_or_queue_subphase(s, kBinaryChoice, kBinarySiteL1_6, 99, /*optional_skip=*/false);
    } else {
      s.resources[p][static_cast<int>(Resource::kCompass)] =
          static_cast<std::int8_t>(s.resources[p][static_cast<int>(Resource::kCompass)] + 2);
    }
    return;
  }
  for (int r = 0; r < kNumResources; ++r) {
    s.resources[p][r] = static_cast<std::int8_t>(
        s.resources[p][r] + spec.res_gain[static_cast<std::size_t>(r)]);
  }
  if (spec.gain_fear > 0) gain_fear_card(s, p, spec.gain_fear, trace);
  if (spec.draw_cards > 0) draw_from_deck_top(s, p, spec.draw_cards, trace);
}

void resolve_idol_bonus(ArnakStateData& s, int p, IdolBonus bonus, std::mt19937_64& /*rng*/,
                        ArnakExecTrace* /*trace*/) {
  switch (bonus) {
    case IdolBonus::kCompass:
      ++s.resources[p][static_cast<int>(Resource::kCompass)];
      break;
    case IdolBonus::kCoin:
      ++s.resources[p][static_cast<int>(Resource::kCoin)];
      break;
    case IdolBonus::kTablet:
      ++s.resources[p][static_cast<int>(Resource::kTablet)];
      break;
    case IdolBonus::kExileCard:
      enter_or_queue_subphase(s, kExileCard, kPendNone, 0, /*optional_skip=*/true);
      break;
    case IdolBonus::kRefreshAssistant:
      enter_or_queue_subphase(s, kSelectAssistant, kAsstRefreshOwned, 0, /*optional_skip=*/true);
      break;
    case IdolBonus::kUpgradeResource:
      enter_or_queue_subphase(s, kResourceUpgrade, kPendNone, 0, /*optional_skip=*/true);
      break;
  }
}

bool can_dig_site(const ArnakStateData& s, int p, int site_id,
                  const TravelVec& travel_disc) noexcept {
  if (site_id < 0 || site_id >= kNumBoardSites) return false;
  if (s.site_discovered[site_id] == 0 || s.site_occupant[site_id] != -1) return false;
  if (s.free_archaeologists[p] <= 0) return false;

  const TravelVec raw_req =
      board_site_slots()[static_cast<std::size_t>(site_id)].travel_cost[s.temple_id];
  const TravelVec avail = total_available_travel(s, p);
  const TravelVec req = apply_travel_discount(raw_req, avail, travel_disc);
  return can_pay_travel_after_action(s, p, req, false, -1, 0, -1, -1);
}

void start_dig_site(ArnakStateData& s, int p, int site_id, const TravelVec& travel_disc,
                    std::mt19937_64& rng, ArnakExecTrace* trace) {
  s.main_action_done = 1;
  --s.free_archaeologists[p];
  record_event(trace, kEvActionSummary, p, kCatDigSite, site_id);

  const TravelVec raw_req =
      board_site_slots()[static_cast<std::size_t>(site_id)].travel_cost[s.temple_id];
  const TravelVec avail = total_available_travel(s, p);
  const TravelVec req = apply_travel_discount(raw_req, avail, travel_disc);
  begin_travel_payment(s, p, req, kTravelDigSite, site_id, 0, &rng, trace);
}

bool can_discover_site(const ArnakStateData& s, int p, int site_id, int compass_disc,
                       const TravelVec& travel_disc) noexcept {
  if (site_id < kL1SiteFirst || site_id >= kNumBoardSites) return false;
  if (s.site_discovered[site_id] != 0 || s.site_occupant[site_id] != -1) return false;
  if (s.free_archaeologists[p] <= 0) return false;

  const auto& slot = board_site_slots()[static_cast<std::size_t>(site_id)];
  if (slot.tier == 1 && s.l1_site_deck_count <= 0) return false;
  if (slot.tier == 2 && s.l2_site_deck_count <= 0) return false;

  const int comp_cost = std::max(0, static_cast<int>(slot.discover_compass_cost) - compass_disc);
  if (s.resources[p][static_cast<int>(Resource::kCompass)] < comp_cost) return false;

  const TravelVec avail = total_available_travel(s, p);
  const TravelVec req = apply_travel_discount(slot.travel_cost[s.temple_id], avail, travel_disc);
  return hall_travel_covers(avail, req);
}

void start_discover_site(ArnakStateData& s, int p, int site_id, int compass_disc,
                         const TravelVec& travel_disc, std::mt19937_64& rng,
                         ArnakExecTrace* trace) {
  const auto& slot = board_site_slots()[static_cast<std::size_t>(site_id)];
  const int comp_cost = std::max(0, static_cast<int>(slot.discover_compass_cost) - compass_disc);
  s.main_action_done = 1;
  --s.free_archaeologists[p];
  s.resources[p][static_cast<int>(Resource::kCompass)] = static_cast<std::int8_t>(
      s.resources[p][static_cast<int>(Resource::kCompass)] - comp_cost);
  record_event(trace, kEvActionSummary, p, kCatDiscoverSite, site_id);

  const TravelVec avail = total_available_travel(s, p);
  const TravelVec req = apply_travel_discount(slot.travel_cost[s.temple_id], avail, travel_disc);
  begin_travel_payment(s, p, req, kTravelDiscoverSite, site_id, 0, &rng, trace);
}

void complete_site_travel(ArnakStateData& s, std::mt19937_64& rng, ArnakExecTrace* trace) {
  const int p = s.turn_owner;
  const auto mode = static_cast<PendingMode>(s.pending_mode);
  const int site_id = s.pending_target;
  clear_pending_registers(s);
  s.sub_phase = kTurnAction;
  if (site_id < 0 || site_id >= kNumBoardSites) {
    advance_continuation(s, rng, trace);
    return;
  }

  s.site_occupant[site_id] = static_cast<std::int8_t>(p);
  const int tier = board_site_slots()[static_cast<std::size_t>(site_id)].tier;

  if (mode == kTravelDigSite) {
    resolve_site_tile_effect(s, p, tier, effective_site_tile(s, site_id), rng, trace);
  } else if (mode == kTravelDiscoverSite) {
    s.site_discovered[site_id] = 1;
    if (s.site_faceup_idol[site_id] >= 0) {
      const auto b1 = static_cast<IdolBonus>(s.site_faceup_idol[site_id]);
      s.site_faceup_idol[site_id] = -1;
      ++s.supply_idols[p];
      resolve_idol_bonus(s, p, b1, rng, trace);
    }
    if (s.site_has_facedown_idol[site_id] != 0) {
      const int raw_b2 = s.site_facedown_idol[site_id];
      s.site_facedown_idol[site_id] = -1;
      s.site_has_facedown_idol[site_id] = 0;
      ++s.supply_idols[p];
      if (raw_b2 >= 0) {
        mix_chance_token(trace, kChanceRevealFacedownIdol, (site_id << 4) | raw_b2);
      }
    }
    if (tier == 1 && s.l1_site_deck_count > 0) {
      const int tid = pop_stack_front(s.l1_site_deck, s.l1_site_deck_count);
      s.site_tile[site_id] = static_cast<std::int8_t>(tid);
      mix_chance_token(trace, kChanceRevealL1Site, (site_id << 4) | tid);
      resolve_site_tile_effect(s, p, 1, tid, rng, trace);
    } else if (tier == 2 && s.l2_site_deck_count > 0) {
      const int tid = pop_stack_front(s.l2_site_deck, s.l2_site_deck_count);
      s.site_tile[site_id] = static_cast<std::int8_t>(tid);
      mix_chance_token(trace, kChanceRevealL2Site, (site_id << 4) | tid);
      resolve_site_tile_effect(s, p, 2, tid, rng, trace);
    }
    if (s.guardian_deck_count > 0) {
      const int gid = pop_stack_front(s.guardian_deck, s.guardian_deck_count);
      s.site_guardian[site_id] = static_cast<std::int8_t>(gid);
      mix_chance_token(trace, kChanceRevealGuardian, (site_id << 4) | gid);
    }
  }
  if (s.sub_phase == kTurnAction) advance_continuation(s, rng, trace);
}

bool can_overcome_guardian_at_site(const ArnakStateData& s, int p, int site_id,
                                   bool free_cost) noexcept {
  if (site_id < 0 || site_id >= kNumBoardSites) return false;
  if (s.site_occupant[site_id] != p) return false;
  const int gid = s.site_guardian[site_id];
  if (gid < 0 || gid >= kNumGuardians) return false;
  if (free_cost) return true;

  const auto& g = guardians()[static_cast<std::size_t>(gid)];
  for (int r = 0; r < kNumResources; ++r) {
    if (s.resources[p][r] < g.res_cost[static_cast<std::size_t>(r)]) return false;
  }
  if (g.pay_card && s.hand_count[p] <= 0) return false;

  const bool has_travel =
      (g.travel_cost[0] > 0 || g.travel_cost[1] > 0 || g.travel_cost[2] > 0 || g.travel_cost[3] > 0);
  if (!has_travel) return true;

  const int res_coins = g.res_cost[static_cast<int>(Resource::kCoin)];
  return can_pay_travel_after_action(s, p, g.travel_cost, g.pay_card, -1, res_coins, -1, -1);
}

void start_overcome_guardian(ArnakStateData& s, int p, int site_id, bool free_cost,
                             std::mt19937_64& rng, ArnakExecTrace* trace) {
  const int gid = s.site_guardian[site_id];
  if (gid < 0 || gid >= kNumGuardians) return;

  if (free_cost) {
    complete_overcome_guardian(s, p, site_id, rng, trace);
    return;
  }

  s.main_action_done = 1;
  record_event(trace, kEvActionSummary, p, kCatOvercomeGuardian, site_id, gid);
  const auto& g = guardians()[static_cast<std::size_t>(gid)];
  for (int r = 0; r < kNumResources; ++r) {
    s.resources[p][r] =
        static_cast<std::int8_t>(s.resources[p][r] - g.res_cost[static_cast<std::size_t>(r)]);
  }

  const bool has_travel =
      (g.travel_cost[0] > 0 || g.travel_cost[1] > 0 || g.travel_cost[2] > 0 || g.travel_cost[3] > 0);
  if (g.pay_card) {
    if (has_travel) {
      push_continuation_front(s, kDiscardCard, kDiscardForGuardian, site_id);
      begin_travel_payment(s, p, g.travel_cost, kTravelGuardianCost, -1, 0, &rng, trace);
      s.pending_flags |= 1U;
    } else {
      clear_pending_registers(s);
      s.sub_phase = kDiscardCard;
      s.pending_mode = kDiscardForGuardian;
      s.pending_target = static_cast<std::int8_t>(site_id);
      s.pending_optional = 0;
      s.current_player = static_cast<std::int8_t>(p);
    }
    return;
  }
  if (has_travel) {
    begin_travel_payment(s, p, g.travel_cost, kTravelGuardianCost, site_id, 0, &rng, trace);
    return;
  }
  complete_overcome_guardian(s, p, site_id, rng, trace);
}

void complete_overcome_guardian(ArnakStateData& s, int p, int site_id, std::mt19937_64& rng,
                                ArnakExecTrace* trace) {
  if (site_id >= 0 && site_id < kNumBoardSites) {
    const int gid = s.site_guardian[site_id];
    if (gid >= 0 && s.player_guardian_count[p] < kNumGuardians) {
      s.site_guardian[site_id] = -1;
      const int idx = s.player_guardian_count[p]++;
      s.player_guardians[p][idx] = static_cast<std::int8_t>(gid);
      s.player_guardian_boon_used[p][idx] = 0;
    }
  }
  clear_pending_registers(s);
  s.sub_phase = kTurnAction;
  advance_continuation(s, rng, trace);
}

bool can_use_guardian_boon(const ArnakStateData& s, int p, int guardian_id) noexcept {
  if (guardian_id < 0 || guardian_id >= kNumGuardians) return false;
  int slot = -1;
  for (int i = 0; i < s.player_guardian_count[p]; ++i) {
    if (s.player_guardians[p][i] == guardian_id && s.player_guardian_boon_used[p][i] == 0) {
      slot = i;
      break;
    }
  }
  if (slot < 0) return false;
  switch (guardians()[static_cast<std::size_t>(guardian_id)].boon) {
    case GuardianBoon::kFreeExile:
      return has_exilable_card_or_tile(s, p, true, false);
    case GuardianBoon::kFreeDraw:
      return s.deck_count[p] > 0 && s.hand_count[p] < kMaxHandSize;
    case GuardianBoon::kFreeUpgrade:
      return can_pay_any_resource_upgrade(s, p);
    default:
      return false;  // Travel boons are used inside kPayTravel.
  }
}

void use_guardian_boon(ArnakStateData& s, int p, int guardian_id, std::mt19937_64& rng,
                       ArnakExecTrace* trace) {
  for (int i = 0; i < s.player_guardian_count[p]; ++i) {
    if (s.player_guardians[p][i] == guardian_id && s.player_guardian_boon_used[p][i] == 0) {
      s.player_guardian_boon_used[p][i] = 1;
      break;
    }
  }
  record_event(trace, kEvActionSummary, p, kCatGuardianBoon, guardian_id);
  switch (guardians()[static_cast<std::size_t>(guardian_id)].boon) {
    case GuardianBoon::kFreeExile:
      enter_or_queue_subphase(s, kExileCard, kPendNone, 0, true, trace);
      break;
    case GuardianBoon::kFreeDraw:
      draw_from_deck_top(s, p, 1, trace);
      finish_main_or_free_step(s, false, rng, trace);
      break;
    case GuardianBoon::kFreeUpgrade:
      enter_or_queue_subphase(s, kResourceUpgrade, kPendNone, 0, true, trace);
      break;
    default:
      break;
  }
}

// ---- Research Track & Temple Tiles -------------------------------------------------------------

ResourceVec discounted_research_cost(const ResourceVec& base,
                                     std::uint8_t discount_flags) noexcept {
  if ((discount_flags & 1U) != 0U) return {0, 0, 0, 0, 0};
  ResourceVec out = base;
  if ((discount_flags & 2U) != 0U) {
    const auto j = static_cast<std::size_t>(Resource::kJewel);
    out[j] = static_cast<std::int8_t>(std::max(0, static_cast<int>(out[j]) - 1));
  }
  if ((discount_flags & 4U) != 0U) {
    const auto a = static_cast<std::size_t>(Resource::kArrowhead);
    out[a] = static_cast<std::int8_t>(std::max(0, static_cast<int>(out[a]) - 1));
  }
  if ((discount_flags & 8U) != 0U) {
    const auto t = static_cast<std::size_t>(Resource::kTablet);
    out[t] = static_cast<std::int8_t>(std::max(0, static_cast<int>(out[t]) - 2));
  }
  return out;
}

namespace {

const ResearchEdgeSpec* find_research_edge(const TempleTrackSpec& track, int from_node,
                                           int to_node) noexcept {
  for (int e = 0; e < track.num_edges; ++e) {
    const auto& edge = track.edges[static_cast<std::size_t>(e)];
    if (edge.from_node == from_node && edge.to_node == to_node) return &edge;
  }
  return nullptr;
}

}  // namespace

bool can_advance_research(const ArnakStateData& s, int p, bool is_notebook, int to_node,
                          std::uint8_t discount_flags) noexcept {
  const auto& track = temple_track(static_cast<TempleId>(s.temple_id));
  if (to_node < 0 || to_node >= track.num_nodes) return false;
  const int from_node = is_notebook ? s.note_node[p] : s.mag_node[p];
  if (from_node < 0 || from_node >= track.num_nodes) return false;

  const auto& dest = track.nodes[static_cast<std::size_t>(to_node)];
  if (is_notebook) {
    if (!dest.allow_notebook || dest.row >= 8) return false;
    const int mag_row = track.nodes[static_cast<std::size_t>(s.mag_node[p])].row;
    if (dest.row > mag_row) return false;
  }

  const ResearchEdgeSpec* edge = find_research_edge(track, from_node, to_node);
  if (edge == nullptr) return false;
  if (edge->sacrifice_supply_idol && s.supply_idols[p] <= 0) return false;

  const ResourceVec cost = discounted_research_cost(edge->res_cost, discount_flags);
  for (int r = 0; r < kNumResources; ++r) {
    if (s.resources[p][r] < cost[static_cast<std::size_t>(r)]) return false;
  }
  return true;
}

void resolve_research_bonus(ArnakStateData& s, int p, ResearchBonus bonus, std::mt19937_64& /*rng*/,
                            ArnakExecTrace* trace) {
  switch (bonus) {
    case ResearchBonus::kCompass:
      ++s.resources[p][static_cast<int>(Resource::kCompass)];
      break;
    case ResearchBonus::kCoin:
      ++s.resources[p][static_cast<int>(Resource::kCoin)];
      break;
    case ResearchBonus::kTablet:
      ++s.resources[p][static_cast<int>(Resource::kTablet)];
      break;
    case ResearchBonus::kUpgradeResource:
      enter_or_queue_subphase(s, kResourceUpgrade, kPendNone, 0, true, trace);
      break;
    case ResearchBonus::kExileCard:
      enter_or_queue_subphase(s, kExileCard, kPendNone, 0, true, trace);
      break;
    case ResearchBonus::kDrawCard:
      draw_from_deck_top(s, p, 1, trace);
      break;
  }
}

void advance_research(ArnakStateData& s, int p, bool is_notebook, int to_node,
                      std::uint8_t discount_flags, std::mt19937_64& rng, ArnakExecTrace* trace) {
  const auto& track = temple_track(static_cast<TempleId>(s.temple_id));
  const int from_node = is_notebook ? s.note_node[p] : s.mag_node[p];
  const ResearchEdgeSpec* edge = find_research_edge(track, from_node, to_node);
  if (edge == nullptr) return;

  s.main_action_done = 1;
  record_event(trace, kEvActionSummary, p, is_notebook ? kCatResearchNote : kCatResearchMag,
               to_node, from_node);

  const ResourceVec cost = discounted_research_cost(edge->res_cost, discount_flags);
  for (int r = 0; r < kNumResources; ++r) {
    s.resources[p][r] =
        static_cast<std::int8_t>(s.resources[p][r] - cost[static_cast<std::size_t>(r)]);
  }
  if (edge->sacrifice_supply_idol) --s.supply_idols[p];
  if (edge->gain_fear > 0) gain_fear_card(s, p, edge->gain_fear, trace);

  if (is_notebook) {
    s.note_node[p] = static_cast<std::int8_t>(to_node);
  } else {
    s.mag_node[p] = static_cast<std::int8_t>(to_node);
  }

  const auto& dest = track.nodes[static_cast<std::size_t>(to_node)];

  // 1. Public Research Bonus tiles on the entered node (or Snake Row 6 shared row choice).
  if (dest.shared_row_bonus_choice) {
    if (has_any_shared_row_bonus(s, dest.row)) {
      enter_or_queue_subphase(s, kSelectResearchBonus, kPendNone, dest.row, false, trace);
    }
  } else {
    while (s.node_bonus_count[to_node] > 0) {
      const int b = pop_stack_front(s.node_bonus_tiles[to_node], s.node_bonus_count[to_node]);
      if (b >= 0) resolve_research_bonus(s, p, static_cast<ResearchBonus>(b), rng, trace);
    }
  }

  // 2. Intrinsic node effect & resource reward.
  const ResearchNodeEffect eff = is_notebook ? dest.note_effect : dest.mag_effect;
  const ResourceVec& rg = is_notebook ? dest.note_res_gain : dest.mag_res_gain;
  switch (eff) {
    case ResearchNodeEffect::kNone:
      break;
    case ResearchNodeEffect::kGainResources:
      for (int r = 0; r < kNumResources; ++r) {
        s.resources[p][r] =
            static_cast<std::int8_t>(s.resources[p][r] + rg[static_cast<std::size_t>(r)]);
      }
      break;
    case ResearchNodeEffect::kDrawCard:
      draw_from_deck_top(s, p, 1, trace);
      break;
    case ResearchNodeEffect::kExileCard:
      enter_or_queue_subphase(s, kExileCard, kPendNone, 0, true, trace);
      break;
    case ResearchNodeEffect::kRecruitSilverAssistant:
      enter_or_queue_subphase(s, kSelectAssistant, kAsstRecruitSilver, 0, true, trace);
      break;
    case ResearchNodeEffect::kUpgradeAssistant:
      enter_or_queue_subphase(s, kSelectAssistant, kAsstUpgradeOwned, 0, true, trace);
      break;
    case ResearchNodeEffect::kRefreshAssistant:
      enter_or_queue_subphase(s, kSelectAssistant, kAsstRefreshOwned, 0, true, trace);
      break;
    case ResearchNodeEffect::kRescueAssistant:
      enter_or_queue_subphase(s, kSelectAssistant, kAsstSnakeRescue, 0, false, trace);
      break;
    case ResearchNodeEffect::kFreeArtifact:
      enter_or_queue_subphase(s, kSelectMarketCard, kMarketFreeArtifact, 0, true, trace);
      break;
    case ResearchNodeEffect::kFreeOvercomeGuardian:
      enter_or_queue_subphase(s, kSelectSite, kSiteFreeOvercomeGuardian, 0, true, trace);
      break;
    case ResearchNodeEffect::kGainFearCard:
      gain_fear_card(s, p, 1, trace);
      break;
    case ResearchNodeEffect::kLostTempleBonusStack: {
      if (s.lost_temple_rank[p] == 0) {
        const int best = std::max<int>(s.lost_temple_rank[0], s.lost_temple_rank[1]);
        s.lost_temple_rank[p] = static_cast<std::int8_t>(best + 1);
      }
      enter_or_queue_subphase(s, kSelectResearchBonus, kPendNone, -1, false, trace);
      break;
    }
  }

  if (s.sub_phase == kTurnAction) advance_continuation(s, rng, trace);
}

void legal_select_research_bonus_actions(const ArnakStateData& s, std::vector<ActionId>* out) {
  const int p = s.current_player;
  std::array<bool, kNumResearchBonusKinds> avail{};
  if (s.pending_source >= 0) {
    const auto& track = temple_track(static_cast<TempleId>(s.temple_id));
    for (int n = 0; n < track.num_nodes; ++n) {
      const auto& node = track.nodes[static_cast<std::size_t>(n)];
      if (node.row == s.pending_source && node.shared_row_bonus_choice) {
        for (int i = 0; i < s.node_bonus_count[n]; ++i) {
          const int b = s.node_bonus_tiles[n][i];
          if (b >= 0 && b < kNumResearchBonusKinds) avail[static_cast<std::size_t>(b)] = true;
        }
      }
    }
  } else {
    for (int i = 0; i < kMaxPendingPrivate; ++i) {
      const int b = s.pending_private_bonuses[p][i];
      if (b >= 0 && b < kNumResearchBonusKinds) avail[static_cast<std::size_t>(b)] = true;
    }
  }
  for (int b = 0; b < kNumResearchBonusKinds; ++b) {
    if (avail[static_cast<std::size_t>(b)]) out->push_back(encode_research_bonus_choice(b));
  }
  if (out->empty()) out->push_back(kActConfirmOrSkip);
}

void apply_select_research_bonus_action(ArnakStateData& s, ActionId action, std::mt19937_64& rng,
                                        ArnakExecTrace* trace) {
  const int p = s.current_player;
  if (action == kActConfirmOrSkip) {
    clear_pending_private(s, p);
    advance_continuation(s, rng, trace);
    return;
  }
  const int kind = decode_research_bonus_choice(action);
  if (kind < 0 || kind >= kNumResearchBonusKinds) return;

  const int src_row = s.pending_source;
  clear_pending_registers(s);
  clear_pending_private(s, p);
  s.sub_phase = kTurnAction;

  if (src_row >= 0) {
    const auto& track = temple_track(static_cast<TempleId>(s.temple_id));
    bool removed = false;
    for (int n = 0; n < track.num_nodes && !removed; ++n) {
      const auto& node = track.nodes[static_cast<std::size_t>(n)];
      if (node.row != src_row || !node.shared_row_bonus_choice) continue;
      const int cnt = s.node_bonus_count[n];
      for (int i = 0; i < cnt; ++i) {
        if (s.node_bonus_tiles[n][i] == kind) {
          for (int j = i; j + 1 < cnt; ++j) s.node_bonus_tiles[n][j] = s.node_bonus_tiles[n][j + 1];
          s.node_bonus_tiles[n][cnt - 1] = -1;
          s.node_bonus_count[n] = static_cast<std::int8_t>(cnt - 1);
          removed = true;
          break;
        }
      }
    }
  } else {
    const int cnt = s.lost_temple_bonus_count;
    for (int i = 0; i < cnt; ++i) {
      if (s.lost_temple_bonus_stack[i] == kind) {
        for (int j = i; j + 1 < cnt; ++j) {
          s.lost_temple_bonus_stack[j] = s.lost_temple_bonus_stack[j + 1];
        }
        s.lost_temple_bonus_stack[cnt - 1] = -1;
        s.lost_temple_bonus_count = static_cast<std::int8_t>(cnt - 1);
        break;
      }
    }
  }

  resolve_research_bonus(s, p, static_cast<ResearchBonus>(kind), rng, trace);
  if (s.sub_phase == kTurnAction) advance_continuation(s, rng, trace);
}

bool can_buy_temple_tile(const ArnakStateData& s, int p, int stack_id,
                         std::uint8_t discount_flags) noexcept {
  // Official rule: Journal (flag bit 1) cannot be used to gain a temple tile.
  if ((discount_flags & 1U) != 0U) return false;
  if (stack_id < 0 || stack_id >= kNumTempleStacks) return false;
  if (s.temple_stack_counts[stack_id] <= 0) return false;

  const auto& track = temple_track(static_cast<TempleId>(s.temple_id));
  const int mn = s.mag_node[p];
  if (mn < 0 || mn >= track.num_nodes) return false;
  if (track.nodes[static_cast<std::size_t>(mn)].row != 8) return false;

  const ResourceVec base = temple_stack_cost(static_cast<TempleId>(s.temple_id), stack_id);
  const ResourceVec cost = discounted_research_cost(base, discount_flags);
  for (int r = 0; r < kNumResources; ++r) {
    if (s.resources[p][r] < cost[static_cast<std::size_t>(r)]) return false;
  }
  return true;
}

void buy_temple_tile(ArnakStateData& s, int p, int stack_id, std::uint8_t discount_flags,
                     std::mt19937_64& rng, ArnakExecTrace* trace) {
  const ResourceVec base = temple_stack_cost(static_cast<TempleId>(s.temple_id), stack_id);
  const ResourceVec cost = discounted_research_cost(base, discount_flags);
  for (int r = 0; r < kNumResources; ++r) {
    s.resources[p][r] =
        static_cast<std::int8_t>(s.resources[p][r] - cost[static_cast<std::size_t>(r)]);
  }
  --s.temple_stack_counts[stack_id];
  const int tier_idx = (stack_id < 3) ? 0 : (stack_id < 5 ? 1 : 2);
  ++s.player_temple_tiles[p][tier_idx];

  s.main_action_done = 1;
  record_event(trace, kEvActionSummary, p, kCatBuyTempleTile, stack_id);
  advance_continuation(s, rng, trace);
}

// ---- Idol Slots & Assistants (Use / Recruit / Upgrade / Refresh / Rescue / Swap) ---------------

bool can_place_idol_slot(const ArnakStateData& s, int p, int effect_idx) noexcept {
  if (effect_idx < 0 || effect_idx >= kNumIdolBoardEffects) return false;
  if (s.supply_idols[p] <= 0 || s.idol_slots_used[p] >= kIdolSlotsPerPlayer) return false;
  if (effect_idx == 0 && s.resources[p][static_cast<int>(Resource::kCoin)] < 1) return false;
  return true;
}

void place_idol_slot(ArnakStateData& s, int p, int effect_idx, std::mt19937_64& rng,
                     ArnakExecTrace* trace) {
  --s.supply_idols[p];
  ++s.idol_slots_used[p];
  record_event(trace, kEvActionSummary, p, kCatPlaceIdol, effect_idx);
  switch (effect_idx) {
    case 0:
      --s.resources[p][static_cast<int>(Resource::kCoin)];
      ++s.resources[p][static_cast<int>(Resource::kJewel)];
      break;
    case 1:
      ++s.resources[p][static_cast<int>(Resource::kArrowhead)];
      break;
    case 2:
      s.resources[p][static_cast<int>(Resource::kTablet)] += 2;
      break;
    case 3:
      ++s.resources[p][static_cast<int>(Resource::kCoin)];
      ++s.resources[p][static_cast<int>(Resource::kCompass)];
      break;
    case 4:
      draw_from_deck_top(s, p, 1, trace);
      break;
  }
  finish_main_or_free_step(s, false, rng, trace);
}

int find_owned_assistant_slot(const ArnakStateData& s, int p, int asst_id) noexcept {
  if (p < 0 || p >= kNumPlayers || asst_id < 0) return -1;
  for (int i = 0; i < s.player_assistant_count[p]; ++i) {
    if (s.player_assistants[p][i] == asst_id) return i;
  }
  return -1;
}

namespace {

bool can_execute_assistant_side(const ArnakStateData& s, int p, int asst_id, bool is_gold,
                                bool secondary_mode, bool exclude_self_travel) noexcept {
  if (asst_id < 0 || asst_id >= kNumAssistants) return false;
  const auto& spec = assistants()[static_cast<std::size_t>(asst_id)];
  const auto& side = is_gold ? spec.gold : spec.silver;
  if (s.resources[p][static_cast<int>(Resource::kCoin)] < side.coin_cost) return false;

  switch (side.effect) {
    case AssistantEffect::kUpgradeResource:
      if (secondary_mode) return false;
      return is_gold || !exclude_self_travel || can_pay_any_resource_upgrade(s, p);
    case AssistantEffect::kGainResources:
      return !secondary_mode;
    case AssistantEffect::kBootToArrowhead: {
      if (secondary_mode) return false;
      const TravelVec avail =
          total_available_travel(s, p, -1, 0, exclude_self_travel ? asst_id : -1, -1);
      return hall_travel_covers(avail, side.travel_alt);
    }
    case AssistantEffect::kCoinToArrowOrJewel:
      return true;  // primary = Arrowhead, secondary = Jewel
    case AssistantEffect::kExileCard:
      if (secondary_mode) return false;
      return is_gold || !exclude_self_travel || has_exilable_card_or_tile(s, p, true, false);
    case AssistantEffect::kLootOrDraw:
      if (secondary_mode) return false;
      return s.deck_count[p] > 0 || (!is_gold && s.hand_count[p] > 0);
    case AssistantEffect::kResOrTravel:
      return !secondary_mode;  // Travel alt is only used in kPayTravel
    case AssistantEffect::kBuyDiscount: {
      const PendingMode m = secondary_mode ? kMarketArtifactDiscount : kMarketItemDiscount;
      return !exclude_self_travel || has_any_acquirable_market_slot(s, p, m, side.buy_discount);
    }
  }
  return false;
}

}  // namespace

bool can_use_owned_assistant(const ArnakStateData& s, int p, int asst_id,
                             bool secondary_mode) noexcept {
  const int slot = find_owned_assistant_slot(s, p, asst_id);
  if (slot < 0 || s.player_assistant_exhausted[p][slot] != 0) return false;
  const auto& spec = assistants()[static_cast<std::size_t>(asst_id)];
  if (spec.is_main_action && s.main_action_done != 0) return false;
  const bool is_gold = (s.player_assistant_gold[p][slot] != 0);
  return can_execute_assistant_side(s, p, asst_id, is_gold, secondary_mode, true);
}

void execute_assistant_side_effect(ArnakStateData& s, int p, int asst_id, bool is_gold,
                                   bool secondary_mode, std::mt19937_64& rng,
                                   ArnakExecTrace* trace) {
  const auto& spec = assistants()[static_cast<std::size_t>(asst_id)];
  const auto& side = is_gold ? spec.gold : spec.silver;
  if (side.coin_cost > 0) {
    s.resources[p][static_cast<int>(Resource::kCoin)] =
        static_cast<std::int8_t>(s.resources[p][static_cast<int>(Resource::kCoin)] - side.coin_cost);
  }

  switch (side.effect) {
    case AssistantEffect::kUpgradeResource:
      for (int r = 0; r < kNumResources; ++r) {
        s.resources[p][r] =
            static_cast<std::int8_t>(s.resources[p][r] + side.res_gain[static_cast<std::size_t>(r)]);
      }
      enter_or_queue_subphase(s, kResourceUpgrade, kPendNone, 0, true, trace);
      break;
    case AssistantEffect::kGainResources:
    case AssistantEffect::kResOrTravel:
      for (int r = 0; r < kNumResources; ++r) {
        s.resources[p][r] =
            static_cast<std::int8_t>(s.resources[p][r] + side.res_gain[static_cast<std::size_t>(r)]);
      }
      break;
    case AssistantEffect::kBootToArrowhead:
      begin_travel_payment(s, p, side.travel_alt, kTravelAssistantBoot, asst_id, 0, &rng, trace);
      return;
    case AssistantEffect::kCoinToArrowOrJewel:
      if (secondary_mode) {
        ++s.resources[p][static_cast<int>(Resource::kJewel)];
      } else {
        ++s.resources[p][static_cast<int>(Resource::kArrowhead)];
      }
      break;
    case AssistantEffect::kExileCard:
      for (int r = 0; r < kNumResources; ++r) {
        s.resources[p][r] =
            static_cast<std::int8_t>(s.resources[p][r] + side.res_gain[static_cast<std::size_t>(r)]);
      }
      enter_or_queue_subphase(s, kExileCard, kPendNone, 0, true, trace);
      break;
    case AssistantEffect::kLootOrDraw:
      draw_from_deck_top(s, p, 1, trace);
      if (!is_gold && s.hand_count[p] > 0) {
        enter_or_queue_subphase(s, kDiscardCard, kDiscardForCardEffect, -1, false, trace);
      }
      break;
    case AssistantEffect::kBuyDiscount: {
      const PendingMode m = secondary_mode ? kMarketArtifactDiscount : kMarketItemDiscount;
      enter_or_queue_subphase(s, kSelectMarketCard, m, side.buy_discount, true, trace);
      break;
    }
  }
  if (s.sub_phase == kTurnAction) advance_continuation(s, rng, trace);
}

void use_owned_assistant(ArnakStateData& s, int p, int asst_id, bool secondary_mode,
                         std::mt19937_64& rng, ArnakExecTrace* trace) {
  const int slot = find_owned_assistant_slot(s, p, asst_id);
  if (slot < 0) return;
  const auto& spec = assistants()[static_cast<std::size_t>(asst_id)];
  s.player_assistant_exhausted[p][slot] = 1;
  if (spec.is_main_action) s.main_action_done = 1;
  record_event(trace, kEvActionSummary, p, kCatUseAssistant, asst_id, secondary_mode ? 1 : 0);
  const bool is_gold = (s.player_assistant_gold[p][slot] != 0);
  execute_assistant_side_effect(s, p, asst_id, is_gold, secondary_mode, rng, trace);
}

namespace {

void pop_supply_assistant_stack(ArnakStateData& s, int stack, ArnakExecTrace* trace) {
  if (stack < 0 || stack >= kSupplyAssistants2P || s.supply_assistant_count[stack] <= 0) return;
  const int cnt = s.supply_assistant_count[stack];
  if (cnt == 1) {
    s.supply_assistant_top[stack] = -1;
    s.supply_assistant_count[stack] = 0;
    return;
  }
  const std::int8_t next_top = s.supply_assistant_under[stack][0];
  for (int u = 0; u + 1 < cnt - 1; ++u) {
    s.supply_assistant_under[stack][u] = s.supply_assistant_under[stack][u + 1];
  }
  s.supply_assistant_under[stack][cnt - 2] = -1;
  s.supply_assistant_top[stack] = next_top;
  s.supply_assistant_count[stack] = static_cast<std::int8_t>(cnt - 1);
  mix_chance_token(trace, kChanceRevealAssistantStack, (stack << 4) | static_cast<int>(next_top));
}

}  // namespace

void legal_select_assistant_actions(const ArnakStateData& s, std::vector<ActionId>* out) {
  const int p = s.current_player;
  const auto mode = static_cast<PendingMode>(s.pending_mode);

  switch (mode) {
    case kAsstRecruitSilver:
      if (s.player_assistant_count[p] < kMaxOwnedAssistants) {
        for (int st = 0; st < kSupplyAssistants2P; ++st) {
          const int aid = s.supply_assistant_top[st];
          if (s.supply_assistant_count[st] > 0 && aid >= 0) {
            out->push_back(encode_assistant_primary(aid));
          }
        }
      }
      break;
    case kAsstUpgradeOwned:
      for (int i = 0; i < s.player_assistant_count[p]; ++i) {
        const int aid = s.player_assistants[p][i];
        if (aid >= 0 && s.player_assistant_gold[p][i] == 0) {
          out->push_back(encode_assistant_primary(aid));
        }
      }
      break;
    case kAsstRefreshOwned:
      for (int i = 0; i < s.player_assistant_count[p]; ++i) {
        const int aid = s.player_assistants[p][i];
        if (aid >= 0 && s.player_assistant_exhausted[p][i] != 0) {
          out->push_back(encode_assistant_primary(aid));
        }
      }
      break;
    case kAsstSnakeRescue:
      for (int i = 0; i < kMaxPendingPrivate; ++i) {
        const int aid = s.pending_private_assistants[p][i];
        if (aid >= 0) out->push_back(encode_assistant_primary(aid));
      }
      break;
    case kAsstSupplySilverUse:
    case kAsstSupplyGoldUse: {
      const bool gold = (mode == kAsstSupplyGoldUse);
      for (int st = 0; st < kSupplyAssistants2P; ++st) {
        const int aid = s.supply_assistant_top[st];
        if (s.supply_assistant_count[st] <= 0 || aid < 0) continue;
        if (can_execute_assistant_side(s, p, aid, gold, false, false)) {
          out->push_back(encode_assistant_primary(aid));
        }
        if (can_execute_assistant_side(s, p, aid, gold, true, false)) {
          out->push_back(encode_assistant_secondary(aid));
        }
      }
      break;
    }
    case kAsstHornPickOwned:
      for (int i = 0; i < s.player_assistant_count[p]; ++i) {
        const int aid = s.player_assistants[p][i];
        if (aid >= 0) out->push_back(encode_assistant_primary(aid));
      }
      break;
    case kAsstHornPickSupply:
      for (int st = 0; st < kSupplyAssistants2P; ++st) {
        const int aid = s.supply_assistant_top[st];
        if (s.supply_assistant_count[st] > 0 && aid >= 0) {
          out->push_back(encode_assistant_secondary(aid));
        }
      }
      break;
    default:
      break;
  }

  if (s.pending_optional != 0 || out->empty()) {
    out->push_back(kActConfirmOrSkip);
  }
}

void apply_select_assistant_action(ArnakStateData& s, ActionId action, std::mt19937_64& rng,
                                   ArnakExecTrace* trace) {
  const int p = s.current_player;
  if (action == kActConfirmOrSkip) {
    clear_pending_private(s, p);
    advance_continuation(s, rng, trace);
    return;
  }

  const auto mode = static_cast<PendingMode>(s.pending_mode);
  const int pri = decode_assistant_primary(action);
  const int sec = decode_assistant_secondary(action);
  const int aid = (pri >= 0) ? pri : sec;
  if (aid < 0 || aid >= kNumAssistants) return;

  switch (mode) {
    case kAsstRecruitSilver: {
      for (int st = 0; st < kSupplyAssistants2P; ++st) {
        if (s.supply_assistant_count[st] > 0 && s.supply_assistant_top[st] == aid) {
          pop_supply_assistant_stack(s, st, trace);
          const int idx = s.player_assistant_count[p]++;
          s.player_assistants[p][idx] = static_cast<std::int8_t>(aid);
          s.player_assistant_gold[p][idx] = 0;
          s.player_assistant_exhausted[p][idx] = 0;
          break;
        }
      }
      advance_continuation(s, rng, trace);
      return;
    }
    case kAsstUpgradeOwned: {
      const int slot = find_owned_assistant_slot(s, p, aid);
      if (slot >= 0) {
        s.player_assistant_gold[p][slot] = 1;
        s.player_assistant_exhausted[p][slot] = 0;  // Upgrading immediately refreshes!
      }
      advance_continuation(s, rng, trace);
      return;
    }
    case kAsstRefreshOwned: {
      const int slot = find_owned_assistant_slot(s, p, aid);
      if (slot >= 0) s.player_assistant_exhausted[p][slot] = 0;
      advance_continuation(s, rng, trace);
      return;
    }
    case kAsstSnakeRescue: {
      clear_pending_private(s, p);
      if (s.snake_rescue_count > 0) {
        if (s.snake_rescue_top == aid) {
          s.snake_rescue_top = (s.snake_rescue_count > 1) ? s.snake_rescue_under[0] : -1;
          for (int u = 0; u + 1 < 3; ++u) s.snake_rescue_under[u] = s.snake_rescue_under[u + 1];
          s.snake_rescue_under[2] = -1;
          --s.snake_rescue_count;
        } else {
          for (int u = 0; u < s.snake_rescue_count - 1 && u < 3; ++u) {
            if (s.snake_rescue_under[u] == aid) {
              for (int j = u; j + 1 < 3; ++j) {
                s.snake_rescue_under[j] = s.snake_rescue_under[j + 1];
              }
              s.snake_rescue_under[2] = -1;
              --s.snake_rescue_count;
              break;
            }
          }
        }
        if (s.player_assistant_count[p] < kMaxOwnedAssistants) {
          const int idx = s.player_assistant_count[p]++;
          s.player_assistants[p][idx] = static_cast<std::int8_t>(aid);
          s.player_assistant_gold[p][idx] = 0;
          s.player_assistant_exhausted[p][idx] = 1;  // Rescued assistant enters exhausted!
        }
      }
      advance_continuation(s, rng, trace);
      return;
    }
    case kAsstSupplySilverUse:
    case kAsstSupplyGoldUse: {
      const bool gold = (mode == kAsstSupplyGoldUse);
      clear_pending_registers(s);
      s.sub_phase = kTurnAction;
      execute_assistant_side_effect(s, p, aid, gold, sec >= 0, rng, trace);
      return;
    }
    case kAsstHornPickOwned: {
      s.pending_mode = kAsstHornPickSupply;
      s.pending_source = static_cast<std::int8_t>(aid);
      s.pending_optional = 0;
      return;
    }
    case kAsstHornPickSupply: {
      const int owned_aid = s.pending_source;
      const int slot = find_owned_assistant_slot(s, p, owned_aid);
      for (int st = 0; st < kSupplyAssistants2P; ++st) {
        if (s.supply_assistant_count[st] > 0 && s.supply_assistant_top[st] == aid && slot >= 0) {
          s.supply_assistant_top[st] = static_cast<std::int8_t>(owned_aid);
          s.player_assistants[p][slot] = static_cast<std::int8_t>(aid);
          s.player_assistant_gold[p][slot] = 0;
          s.player_assistant_exhausted[p][slot] = 0;
          break;
        }
      }
      advance_continuation(s, rng, trace);
      return;
    }
    default:
      advance_continuation(s, rng, trace);
      return;
  }
}

// ---- Generic Core Micro-Phases (Exile, Discard, Upgrade, Binary, RoundEndKeep) -----------------

bool has_exilable_card_or_tile(const ArnakStateData& s, int p, bool allow_play_area,
                               bool allow_fear_tile) noexcept {
  if (s.hand_count[p] > 0) return true;
  if (allow_play_area && s.play_area_count[p] > 0) return true;
  if (allow_fear_tile && s.fear_tiles[p] > 0) return true;
  return false;
}

void legal_exile_card_actions(const ArnakStateData& s, std::vector<ActionId>* out) {
  const int p = s.current_player;
  const bool allow_play = (s.pending_flags & 1U) == 0U;
  const bool allow_tile = (s.pending_flags & 2U) != 0U;

  std::array<bool, kNumCardInstances> seen{};
  for (int i = 0; i < s.hand_count[p]; ++i) {
    const int cid = s.hand[p][i];
    if (cid >= 0 && !seen[static_cast<std::size_t>(cid)]) {
      seen[static_cast<std::size_t>(cid)] = true;
      out->push_back(encode_card_secondary(cid));
    }
  }
  if (allow_play) {
    for (int i = 0; i < s.play_area_count[p]; ++i) {
      const int cid = s.play_area[p][i];
      if (cid >= 0 && !seen[static_cast<std::size_t>(cid)]) {
        seen[static_cast<std::size_t>(cid)] = true;
        out->push_back(encode_card_secondary(cid));
      }
    }
  }
  if (allow_tile && s.fear_tiles[p] > 0) {
    out->push_back(kActExileFearTile);
  }
  if (s.pending_optional != 0 || out->empty()) {
    out->push_back(kActConfirmOrSkip);
  }
}

void apply_exile_card_action(ArnakStateData& s, ActionId action, std::mt19937_64& rng,
                             ArnakExecTrace* trace) {
  const int p = s.current_player;
  if (action == kActConfirmOrSkip) {
    advance_continuation(s, rng, trace);
    return;
  }
  if (action == kActExileFearTile) {
    if (s.fear_tiles[p] > 0) --s.fear_tiles[p];
    advance_continuation(s, rng, trace);
    return;
  }
  const int cid = decode_card_secondary(action);
  if (cid >= 0) {
    if (remove_card_from_hand(s, p, cid)) {
      add_card_to_exile(s, cid);
      record_event(trace, kEvCardExiled, p, cid, 1);
    } else if (remove_card_from_play_area(s, p, cid)) {
      add_card_to_exile(s, cid);
      record_event(trace, kEvCardExiled, p, cid, 0);
    }
  }
  advance_continuation(s, rng, trace);
}

void legal_discard_card_actions(const ArnakStateData& s, std::vector<ActionId>* out) {
  const int p = s.current_player;
  for (int i = 0; i < s.hand_count[p]; ++i) {
    const int cid = s.hand[p][i];
    if (cid >= 0) out->push_back(encode_card_secondary(cid));
  }
  if (s.pending_optional != 0 || out->empty()) {
    out->push_back(kActConfirmOrSkip);
  }
}

void apply_discard_card_action(ArnakStateData& s, ActionId action, std::mt19937_64& rng,
                               ArnakExecTrace* trace) {
  const int p = s.current_player;
  const auto mode = static_cast<PendingMode>(s.pending_mode);
  const int target = s.pending_target;

  if (action == kActConfirmOrSkip) {
    advance_continuation(s, rng, trace);
    return;
  }
  const int cid = decode_card_secondary(action);
  if (cid < 0 || !remove_card_from_hand(s, p, cid)) return;
  add_card_to_play_area(s, p, cid);
  record_event(trace, kEvCardPlayed, p, cid);

  if (mode == kDiscardForJewel) {
    ++s.resources[p][static_cast<int>(Resource::kJewel)];
    advance_continuation(s, rng, trace);
  } else if (mode == kDiscardForGuardian) {
    complete_overcome_guardian(s, p, target, rng, trace);
  } else {
    clear_pending_registers(s);
    s.sub_phase = kTurnAction;
    if (target >= 0) resolve_card_effect(s, p, target, true, rng, trace);
    if (s.sub_phase == kTurnAction) advance_continuation(s, rng, trace);
  }
}

void legal_resource_upgrade_actions(const ArnakStateData& s, std::vector<ActionId>* out) {
  const int p = s.current_player;
  if (s.resources[p][static_cast<int>(Resource::kTablet)] > 0) {
    out->push_back(encode_binary_choice(0));
  }
  if (s.resources[p][static_cast<int>(Resource::kArrowhead)] > 0) {
    out->push_back(encode_binary_choice(1));
  }
  for (int eff = 0; eff < kNumIdolBoardEffects; ++eff) {
    if (can_place_idol_slot(s, p, eff)) {
      out->push_back(encode_place_idol_slot(eff));
    }
  }
  if (s.pending_optional != 0 || !can_pay_any_resource_upgrade(s, p) || out->empty()) {
    out->push_back(kActConfirmOrSkip);
  }
}

void apply_resource_upgrade_action(ArnakStateData& s, ActionId action, std::mt19937_64& rng,
                                   ArnakExecTrace* trace) {
  const int p = s.current_player;
  if (const int eff = decode_place_idol_slot(action); eff >= 0) {
    if (can_place_idol_slot(s, p, eff)) {
      place_idol_slot(s, p, eff, rng, trace);
    }
    return;
  }
  const int choice = decode_binary_choice(action);
  if (choice == 0 && s.resources[p][static_cast<int>(Resource::kTablet)] > 0) {
    --s.resources[p][static_cast<int>(Resource::kTablet)];
    ++s.resources[p][static_cast<int>(Resource::kArrowhead)];
  } else if (choice == 1 && s.resources[p][static_cast<int>(Resource::kArrowhead)] > 0) {
    --s.resources[p][static_cast<int>(Resource::kArrowhead)];
    ++s.resources[p][static_cast<int>(Resource::kJewel)];
  }
  advance_continuation(s, rng, trace);
}

void legal_core_binary_choice_actions(const ArnakStateData& s, std::vector<ActionId>* out) {
  const int p = s.current_player;
  const auto mode = static_cast<PendingMode>(s.pending_mode);
  if (mode == kBinarySiteL1_6) {
    out->push_back(encode_binary_choice(0));  // +2 Compasses
    if (has_any_acquirable_market_slot(s, p, kMarketItemDiscount, 99)) {
      out->push_back(encode_binary_choice(1));  // Free Item (0 Coins)
    }
  } else if (mode == kBinaryAssistantLootDraw) {
    out->push_back(encode_binary_choice(0));
    out->push_back(encode_binary_choice(1));
  }
}

bool apply_core_binary_choice_action(ArnakStateData& s, ActionId action, std::mt19937_64& rng,
                                     ArnakExecTrace* trace) {
  const int p = s.current_player;
  const auto mode = static_cast<PendingMode>(s.pending_mode);
  const int choice = decode_binary_choice(action);
  if (choice < 0) return false;

  if (mode == kBinarySiteL1_6) {
    clear_pending_registers(s);
    s.sub_phase = kTurnAction;
    if (choice == 0) {
      s.resources[p][static_cast<int>(Resource::kCompass)] =
          static_cast<std::int8_t>(s.resources[p][static_cast<int>(Resource::kCompass)] + 2);
      advance_continuation(s, rng, trace);
    } else {
      enter_or_queue_subphase(s, kSelectMarketCard, kMarketItemDiscount, 99, true, trace);
      if (s.sub_phase == kTurnAction) advance_continuation(s, rng, trace);
    }
    return true;
  }
  if (mode == kBinaryAssistantLootDraw) {
    clear_pending_registers(s);
    s.sub_phase = kTurnAction;
    draw_from_deck_top(s, p, 1, trace);
    if (choice == 1 && s.hand_count[p] > 0) {
      enter_or_queue_subphase(s, kDiscardCard, kDiscardForCardEffect, -1, true, trace);
    }
    if (s.sub_phase == kTurnAction) advance_continuation(s, rng, trace);
    return true;
  }
  return false;
}

// ---- Round-End Cleanup Sequence (Official Order) -----------------------------------------------

namespace {

void shuffle_play_area_to_deck_bottom(ArnakStateData& s, int p, int discarded_from_hand,
                                      std::mt19937_64& rng, ArnakExecTrace* trace) {
  const int n = s.play_area_count[p];
  const int prior_play = std::max(0, n - discarded_from_hand);
  if (n > 1) {
    std::shuffle(s.play_area[p], s.play_area[p] + n, rng);
  }
  for (int i = 0; i < n; ++i) {
    const std::int8_t cid = s.play_area[p][i];
    s.play_area[p][i] = kEmptyCard;
    if (cid >= 0 && s.deck_count[p] < kMaxPlayerDeckSize) {
      s.deck[p][s.deck_count[p]++] = cid;
      mix_chance_token(trace, kChanceRoundEndShuffle, (p << 8) | static_cast<int>(cid));
    }
  }
  s.play_area_count[p] = 0;
  record_event(trace, kEvRoundEndShuffleToBottom, p, s.hand_count[p], discarded_from_hand,
               prior_play);
}

void finish_round_transition_after_shuffles(ArnakStateData& s, ArnakExecTrace* trace) {
  // Step 3: Refresh all owned assistants.
  for (int p = 0; p < kNumPlayers; ++p) {
    for (int i = 0; i < s.player_assistant_count[p]; ++i) {
      s.player_assistant_exhausted[p][i] = 0;
    }
  }

  // Step 4: Check Round V end, otherwise advance Moon Staff, refill market, pass start marker,
  // and draw up to 5 cards per player.
  if (s.round >= kNumRounds - 1) {
    clear_pending_registers(s);
    s.queued_count = 0;
    s.sub_phase = kTurnAction;
    s.game_over = 1;
    return;
  }

  const int split = s.moon_staff_split;
  if (split - 1 >= 0 && split - 1 < kMarketRowSize && s.card_row[split - 1] >= 0) {
    add_card_to_exile(s, s.card_row[split - 1]);
    s.card_row[split - 1] = kEmptyCard;
  }
  if (split >= 0 && split < kMarketRowSize && s.card_row[split] >= 0) {
    add_card_to_exile(s, s.card_row[split]);
    s.card_row[split] = kEmptyCard;
  }

  const int new_split = split + 1;
  s.moon_staff_split = static_cast<std::int8_t>(new_split);
  // Refill the two vacated slots (now both on the Artifact side 0 .. new_split - 1), sliding
  // older Artifacts right toward the Moon Staff and drawing 2 new Artifacts on the left.
  if (new_split - 2 >= 0) refill_market_slot(s, new_split - 2, trace);
  if (new_split - 1 >= 0) refill_market_slot(s, new_split - 1, trace);

  ++s.round;
  s.first_player = static_cast<std::int8_t>(1 - s.first_player);
  s.passed[0] = 0;
  s.passed[1] = 0;
  s.main_action_done = 0;

  for (int step = 0; step < kNumPlayers; ++step) {
    const int p = (step == 0) ? s.first_player : (1 - s.first_player);
    if (s.hand_count[p] < 5) {
      draw_from_deck_top(s, p, 5 - s.hand_count[p], trace);
    }
  }

  clear_pending_registers(s);
  s.queued_count = 0;
  s.turn_owner = s.first_player;
  s.current_player = s.first_player;
  s.sub_phase = kTurnAction;
}

void advance_round_end_keep_queue(ArnakStateData& s, int next_seat_step, std::mt19937_64& rng,
                                  ArnakExecTrace* trace) {
  for (int step = next_seat_step; step < kNumPlayers; ++step) {
    const int p = (step == 0) ? s.first_player : (1 - s.first_player);
    if (s.hand_count[p] > 0) {
      clear_pending_registers(s);
      s.sub_phase = kRoundEndKeep;
      s.turn_owner = static_cast<std::int8_t>(p);
      s.current_player = static_cast<std::int8_t>(p);
      s.pending_count = 0;
      s.pending_flags = static_cast<std::uint8_t>(step);
      return;
    }
    shuffle_play_area_to_deck_bottom(s, p, /*discarded_from_hand=*/0, rng, trace);
  }
  finish_round_transition_after_shuffles(s, trace);
}

}  // namespace

void begin_round_end_cleanup(ArnakStateData& s, std::mt19937_64& rng, ArnakExecTrace* trace) {
  clear_pending_registers(s);
  s.queued_count = 0;

  // Step 1: Recall all archaeologists in turn order; un-overcome guardians deal 1 Fear card
  // face-up into play_area (unless protected by War Mask this round).
  for (int step = 0; step < kNumPlayers; ++step) {
    const int p = (step == 0) ? s.first_player : (1 - s.first_player);
    for (int site = 0; site < kNumBoardSites; ++site) {
      if (s.site_occupant[site] != p) continue;
      s.site_occupant[site] = -1;
      ++s.free_archaeologists[p];
      if (s.site_guardian[site] >= 0 && s.war_mask_active[p] == 0) {
        gain_fear_card(s, p, 1, trace);
      }
    }
    s.war_mask_active[p] = 0;
    s.ocarina_active[p] = 0;
  }

  // Official Round V rule: skip discard/shuffle/refill after Step 1 and proceed to Final Scoring.
  if (s.round >= kNumRounds - 1) {
    finish_round_transition_after_shuffles(s, trace);
    return;
  }

  // Step 2: Each player (in turn order) chooses any hand cards to discard, then shuffles play_area
  // to the bottom of their deck.
  advance_round_end_keep_queue(s, /*next_seat_step=*/0, rng, trace);
}

void legal_round_end_keep_actions(const ArnakStateData& s, std::vector<ActionId>* out) {
  const int p = s.current_player;
  for (int i = 0; i < s.hand_count[p]; ++i) {
    const int cid = s.hand[p][i];
    if (cid >= 0) out->push_back(encode_card_secondary(cid));
  }
  out->push_back(kActConfirmOrSkip);
}

void apply_round_end_keep_action(ArnakStateData& s, ActionId action, std::mt19937_64& rng,
                                 ArnakExecTrace* trace) {
  const int p = s.current_player;
  const int step = static_cast<int>(s.pending_flags);

  if (action != kActConfirmOrSkip) {
    const int cid = decode_card_secondary(action);
    if (cid >= 0 && remove_card_from_hand(s, p, cid)) {
      add_card_to_play_area(s, p, cid);
      ++s.pending_count;
    }
    if (s.hand_count[p] > 0) return;
  }

  const int discarded = s.pending_count;
  shuffle_play_area_to_deck_bottom(s, p, discarded, rng, trace);
  advance_round_end_keep_queue(s, step + 1, rng, trace);
}

}  // namespace rules_internal
}  // namespace board_ai::arnak
