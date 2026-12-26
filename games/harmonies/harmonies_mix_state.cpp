#include "harmonies_mix_state.h"

#include <algorithm>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>

#include "../../engine/core/masked_state.h"
#include "../../engine/core/rng_salt.h"
#include "../../engine/core/schema_hash.h"
#include "../../engine/core/snapshot_io.h"
#include "../../engine/core/viz_runtime.h"
#include "harmonies_mix_rules.h"

namespace board_ai::harmonies {

namespace {
enum : viz::FieldId {
  kFidBoardSide = 0,
  kFidPulseEnabled,
  kFidCurrentPlayer,
  kFidGameFirstPlayer,
  kFidWinner,
  kFidTerminal,
  kFidEndTriggered,
  kFidTurnStarted,
  kFidTookCardThisTurn,
  kFidSelectedTokens,
  kFidCentralBoardCounts,
  kFidAnimalMarket,
  kFidAnimalDeck,
  kFidAnimalDeckCount,
  kFidPouchCounts,
  kFidTowerType,
  kFidHasAnimal,
  kFidHeldCards,
  kFidCubeRemaining,
  kFidCubeInitial,
  kFidSpaceRemaining,
  kFidAnimalScores,
  kFidLandscapeScores,
  kFidCompletedCards,
};
}  // namespace

template <int NPlayers>
const viz::VisibilitySchema& HarmoniesMixState<NPlayers>::schema() {
  static const viz::VisibilitySchema s = []() {
    viz::VisibilitySchema schema;
    schema.n_players = NPlayers;

    // Order MUST match FieldId enum above.
    viz::declare_field(schema, "board_side",           viz::all_public({}, NPlayers));
    viz::declare_field(schema, "pulse_enabled",        viz::all_public({}, NPlayers));
    viz::declare_field(schema, "current_player",       viz::all_public({}, NPlayers));
    viz::declare_field(schema, "game_first_player",    viz::all_public({}, NPlayers));
    viz::declare_field(schema, "winner",               viz::all_public({}, NPlayers));
    viz::declare_field(schema, "terminal",             viz::all_public({}, NPlayers));
    viz::declare_field(schema, "end_triggered",        viz::all_public({}, NPlayers));
    viz::declare_field(schema, "turn_started",         viz::all_public({}, NPlayers));
    viz::declare_field(schema, "took_card_this_turn",  viz::all_public({}, NPlayers));
    viz::declare_field(schema, "selected_tokens",      viz::all_public({kColors}, NPlayers));
    viz::declare_field(schema, "central_board_counts", viz::all_public({kSlots, kColors}, NPlayers));
    viz::declare_field(schema, "animal_market",        viz::all_public({kSlots}, NPlayers));
    viz::declare_field(schema, "animal_deck",          viz::all_hidden({kNumAllCards}, NPlayers));
    viz::declare_field(schema, "animal_deck_count",    viz::all_public({}, NPlayers));
    viz::declare_field(schema, "pouch_counts",         viz::all_public({kColors}, NPlayers));
    viz::declare_field(schema, "tower_type",           viz::all_public({NPlayers, kMaxHexes}, NPlayers));
    viz::declare_field(schema, "has_animal",           viz::all_public({NPlayers, kMaxHexes}, NPlayers));
    viz::declare_field(schema, "held_cards",           viz::all_public({NPlayers, kHandSize}, NPlayers));
    viz::declare_field(schema, "cube_remaining",       viz::all_public({NPlayers, kHandSize}, NPlayers));
    viz::declare_field(schema, "cube_initial",         viz::all_public({NPlayers, kHandSize}, NPlayers));
    viz::declare_field(schema, "space_remaining",      viz::all_public({NPlayers}, NPlayers));
    viz::declare_field(schema, "animal_scores",        viz::all_public({NPlayers}, NPlayers));
    viz::declare_field(schema, "landscape_scores",     viz::all_public({NPlayers}, NPlayers));
    viz::declare_field(schema, "completed_cards",      viz::all_public({kNumAllCards}, NPlayers));
    return schema;
  }();
  return s;
}

template <int NPlayers>
HarmoniesMixState<NPlayers>::HarmoniesMixState(MixMode mode)
    : mix_mode_(mode) {
  reset_with_seed(0xC0FFEEu);
}

template <int NPlayers>
void HarmoniesMixState<NPlayers>::reset_with_seed(std::uint64_t seed) {
  IGameState::reset_step_count_base();
  undo_stack.clear();

  switch (mix_mode_) {
    case MixMode::kMixAll: {
      const std::uint64_t mode_bits =
          board_ai::rng::derive_subseed(seed, "harmonies.mix_mode");
      board_side = static_cast<int>(mode_bits & 1ULL);
      pulse_enabled = ((mode_bits >> 1) & 1ULL) != 0ULL;
      break;
    }
    case MixMode::kFixedSideA_Base:
      board_side = kSideA;
      pulse_enabled = false;
      break;
    case MixMode::kFixedSideB_Base:
      board_side = kSideB;
      pulse_enabled = false;
      break;
    case MixMode::kFixedSideA_Pulse:
      board_side = kSideA;
      pulse_enabled = true;
      break;
    case MixMode::kFixedSideB_Pulse:
      board_side = kSideB;
      pulse_enabled = true;
      break;
  }

  std::mt19937_64 rng(seed);

  current_player_ = 0;
  game_first_player_ = 0;
  winner_ = -1;
  terminal = false;
  end_triggered = false;
  turn_started = false;
  took_card_this_turn = false;
  selected_tokens.fill(0);

  const int n_hexes = num_hexes();
  for (int p = 0; p < NPlayers; ++p) {
    tower_type[p].fill(0);
    has_animal[p].fill(0);
    held_cards[p].fill(0);
    cube_remaining[p].fill(0);
    cube_initial[p].fill(0);
    space_remaining[p] = static_cast<std::int8_t>(n_hexes);
    animal_scores[p] = 0;
    landscape_scores[p] =
        HarmoniesMixRules<NPlayers>::landscape_breakdown(board_side, tower_type[p])
            .total();
  }

  for (int c = 0; c < kColors; ++c) pouch_counts[c] = kInitialPouchCounts[c];

  const int n_cards = num_active_cards();
  std::array<int, kNumAllCards> deck_order{};
  for (int i = 0; i < n_cards; ++i) deck_order[i] = i + 1;
  for (int i = n_cards - 1; i > 0; --i) {
    const int j = static_cast<int>(rng() % static_cast<std::uint64_t>(i + 1));
    std::swap(deck_order[i], deck_order[j]);
  }
  animal_deck.fill(0);
  completed_cards.fill(0);
  for (int s = 0; s < kSlots; ++s) {
    animal_market[s] = static_cast<std::int8_t>(deck_order[s]);
  }
  for (int i = kSlots; i < n_cards; ++i) {
    animal_deck[deck_order[i] - 1] = 1;
  }
  animal_deck_count = n_cards - kSlots;

  central_board_counts = {};
  for (int s = 0; s < kSlots; ++s) {
    for (int t = 0; t < kMaxTokensPerSlot; ++t) {
      int total = 0;
      for (int c = 0; c < kColors; ++c) total += pouch_counts[c];
      if (total == 0) break;
      int pick = static_cast<int>(rng() % static_cast<std::uint64_t>(total));
      for (int c = 0; c < kColors; ++c) {
        if (pick < pouch_counts[c]) {
          --pouch_counts[c];
          ++central_board_counts[s][c];
          break;
        }
        pick -= pouch_counts[c];
      }
    }
  }

  viz::init_viz(*this, schema());
}

template <int NPlayers>
std::vector<int> HarmoniesMixState<NPlayers>::first_place() const {
  const int n_hexes = num_hexes();
  auto cubes_of = [&](int p) {
    int n = 0;
    for (int h = 0; h < n_hexes; ++h) n += has_animal[p][h] ? 1 : 0;
    return n;
  };
  int best_total = -1;
  int best_cubes = -1;
  for (int p = 0; p < NPlayers; ++p) {
    const int total = animal_scores[p] + landscape_scores[p];
    const int cubes = cubes_of(p);
    if (total > best_total || (total == best_total && cubes > best_cubes)) {
      best_total = total;
      best_cubes = cubes;
    }
  }
  std::vector<int> out;
  for (int p = 0; p < NPlayers; ++p) {
    if (animal_scores[p] + landscape_scores[p] == best_total &&
        cubes_of(p) == best_cubes) {
      out.push_back(p);
    }
  }
  return out;
}

template <int NPlayers>
std::vector<int> HarmoniesMixState<NPlayers>::winners() const {
  if (!terminal) return {};
  std::vector<int> w = first_place();
  if (static_cast<int>(w.size()) == NPlayers) return {};
  return w;
}

template <int NPlayers>
std::vector<int> HarmoniesMixState<NPlayers>::losers() const {
  const std::vector<int> w = winners();
  if (w.empty()) return {};
  std::vector<int> out;
  for (int p = 0; p < NPlayers; ++p) {
    if (std::find(w.begin(), w.end(), p) == w.end()) out.push_back(p);
  }
  return out;
}

template <int NPlayers>
StateHash64 HarmoniesMixState<NPlayers>::state_hash() const {
  std::size_t h = 0;
  hash_combine(h, static_cast<std::size_t>(board_side));
  hash_combine(h, static_cast<std::size_t>(pulse_enabled ? 1 : 0));
  hash_combine(h, static_cast<std::size_t>(current_player_));
  hash_combine(h, static_cast<std::size_t>(game_first_player_));
  hash_combine(h, static_cast<std::size_t>(winner_ + 1));
  hash_combine(h, static_cast<std::size_t>(terminal ? 1 : 0));
  hash_combine(h, static_cast<std::size_t>(end_triggered ? 1 : 0));
  hash_combine(h, static_cast<std::size_t>(turn_started ? 1 : 0));
  hash_combine(h, static_cast<std::size_t>(took_card_this_turn ? 1 : 0));
  for (auto v : selected_tokens) hash_combine(h, static_cast<std::size_t>(v));
  for (const auto& slot : central_board_counts)
    for (int v : slot) hash_combine(h, static_cast<std::size_t>(v));
  for (auto v : animal_market) hash_combine(h, static_cast<std::size_t>(v));
  for (auto v : animal_deck) hash_combine(h, static_cast<std::size_t>(v));
  hash_combine(h, static_cast<std::size_t>(animal_deck_count));
  for (auto v : completed_cards) hash_combine(h, static_cast<std::size_t>(v));
  for (int v : pouch_counts) hash_combine(h, static_cast<std::size_t>(v));
  for (int p = 0; p < NPlayers; ++p) {
    for (auto v : tower_type[p]) hash_combine(h, static_cast<std::size_t>(v));
    for (auto v : has_animal[p]) hash_combine(h, static_cast<std::size_t>(v));
    for (auto v : held_cards[p]) hash_combine(h, static_cast<std::size_t>(v));
    for (auto v : cube_remaining[p]) hash_combine(h, static_cast<std::size_t>(v));
    for (auto v : cube_initial[p]) hash_combine(h, static_cast<std::size_t>(v));
    hash_combine(h, static_cast<std::size_t>(space_remaining[p]));
    hash_combine(h, static_cast<std::size_t>(animal_scores[p]));
    hash_combine(h, static_cast<std::size_t>(landscape_scores[p]));
  }
  return static_cast<StateHash64>(h);
}

template <int NPlayers>
void HarmoniesMixState<NPlayers>::hash_field_slot(
    Hasher& h, viz::FieldId fid, const std::vector<int>& idx) const {
  switch (fid) {
    case kFidBoardSide:          h.add(board_side); return;
    case kFidPulseEnabled:       h.add(pulse_enabled ? 1 : 0); return;
    case kFidCurrentPlayer:      h.add(current_player_); return;
    case kFidGameFirstPlayer:    h.add(game_first_player_); return;
    case kFidWinner:             h.add(winner_ + 1); return;
    case kFidTerminal:           h.add(terminal ? 1 : 0); return;
    case kFidEndTriggered:       h.add(end_triggered ? 1 : 0); return;
    case kFidTurnStarted:        h.add(turn_started ? 1 : 0); return;
    case kFidTookCardThisTurn:   h.add(took_card_this_turn ? 1 : 0); return;
    case kFidSelectedTokens:     h.add(static_cast<int>(selected_tokens[idx[0]])); return;
    case kFidCentralBoardCounts: h.add(central_board_counts[idx[0]][idx[1]]); return;
    case kFidAnimalMarket:       h.add(static_cast<int>(animal_market[idx[0]])); return;
    case kFidAnimalDeck:         h.add(static_cast<int>(animal_deck[idx[0]])); return;
    case kFidAnimalDeckCount:    h.add(animal_deck_count); return;
    case kFidPouchCounts:        h.add(pouch_counts[idx[0]]); return;
    case kFidTowerType:          h.add(static_cast<int>(tower_type[idx[0]][idx[1]])); return;
    case kFidHasAnimal:          h.add(static_cast<int>(has_animal[idx[0]][idx[1]])); return;
    case kFidHeldCards:          h.add(static_cast<int>(held_cards[idx[0]][idx[1]])); return;
    case kFidCubeRemaining:      h.add(static_cast<int>(cube_remaining[idx[0]][idx[1]])); return;
    case kFidCubeInitial:        h.add(static_cast<int>(cube_initial[idx[0]][idx[1]])); return;
    case kFidSpaceRemaining:     h.add(static_cast<int>(space_remaining[idx[0]])); return;
    case kFidAnimalScores:       h.add(animal_scores[idx[0]]); return;
    case kFidLandscapeScores:    h.add(landscape_scores[idx[0]]); return;
    case kFidCompletedCards:     h.add(static_cast<int>(completed_cards[idx[0]])); return;
  }
}

template <int NPlayers>
void HarmoniesMixState<NPlayers>::hash_field_bulk(
    Hasher& h, viz::FieldId fid, const viz::VizTensor& v, int perspective) const {
  switch (fid) {
    case kFidTowerType: {
      for (int p = 0; p < NPlayers; ++p) {
        for (int i = 0; i < kMaxHexes; ++i) {
          h.add(static_cast<std::size_t>(fid));
          h.add(p);
          h.add(i);
          h.add(static_cast<int>(tower_type[p][i]));
        }
      }
      return;
    }
    case kFidHasAnimal: {
      for (int p = 0; p < NPlayers; ++p) {
        for (int i = 0; i < kMaxHexes; ++i) {
          h.add(static_cast<std::size_t>(fid));
          h.add(p);
          h.add(i);
          h.add(static_cast<int>(has_animal[p][i]));
        }
      }
      return;
    }
    case kFidCentralBoardCounts: {
      for (int s = 0; s < kSlots; ++s) {
        for (int c = 0; c < kColors; ++c) {
          h.add(static_cast<std::size_t>(fid));
          h.add(s);
          h.add(c);
          h.add(central_board_counts[s][c]);
        }
      }
      return;
    }
    default:
      IGameState::hash_field_bulk(h, fid, v, perspective);
      return;
  }
}

template <int NPlayers>
void HarmoniesMixState<NPlayers>::mask_field_slot(
    viz::FieldId fid, const std::vector<int>& idx) {
  if (fid == kFidAnimalDeck && !idx.empty()) {
    animal_deck[idx[0]] = kPlaceholderInt8;
  }
}

template <int NPlayers>
std::any HarmoniesMixState<NPlayers>::read_field_slot(
    viz::FieldId fid, const std::vector<int>& idx) const {
  switch (fid) {
    case kFidBoardSide:          return std::any(board_side);
    case kFidPulseEnabled:       return std::any(pulse_enabled);
    case kFidCurrentPlayer:      return std::any(current_player_);
    case kFidGameFirstPlayer:    return std::any(game_first_player_);
    case kFidWinner:             return std::any(winner_);
    case kFidTerminal:           return std::any(terminal);
    case kFidEndTriggered:       return std::any(end_triggered);
    case kFidTurnStarted:        return std::any(turn_started);
    case kFidTookCardThisTurn:   return std::any(took_card_this_turn);
    case kFidSelectedTokens:     return std::any(static_cast<int>(selected_tokens[idx[0]]));
    case kFidCentralBoardCounts: return std::any(central_board_counts[idx[0]][idx[1]]);
    case kFidAnimalMarket:       return std::any(static_cast<int>(animal_market[idx[0]]));
    case kFidAnimalDeck:         return std::any(static_cast<int>(animal_deck[idx[0]]));
    case kFidAnimalDeckCount:    return std::any(animal_deck_count);
    case kFidPouchCounts:        return std::any(pouch_counts[idx[0]]);
    case kFidTowerType:          return std::any(static_cast<int>(tower_type[idx[0]][idx[1]]));
    case kFidHasAnimal:          return std::any(static_cast<int>(has_animal[idx[0]][idx[1]]));
    case kFidHeldCards:          return std::any(static_cast<int>(held_cards[idx[0]][idx[1]]));
    case kFidCubeRemaining:      return std::any(static_cast<int>(cube_remaining[idx[0]][idx[1]]));
    case kFidCubeInitial:        return std::any(static_cast<int>(cube_initial[idx[0]][idx[1]]));
    case kFidSpaceRemaining:     return std::any(static_cast<int>(space_remaining[idx[0]]));
    case kFidAnimalScores:       return std::any(animal_scores[idx[0]]);
    case kFidLandscapeScores:    return std::any(landscape_scores[idx[0]]);
    case kFidCompletedCards:     return std::any(static_cast<int>(completed_cards[idx[0]]));
  }
  return {};
}

template <int NPlayers>
void HarmoniesMixState<NPlayers>::write_field_slot(
    viz::FieldId fid, const std::vector<int>& idx, const std::any& value) {
  auto as_int = [&]() -> int {
    if (value.type() == typeid(int)) return std::any_cast<int>(value);
    if (value.type() == typeid(bool)) return std::any_cast<bool>(value) ? 1 : 0;
    if (value.type() == typeid(std::string)) {
      const auto& str = std::any_cast<const std::string&>(value);
      if (str == "A" || str == "a" || str == "0") return kSideA;
      if (str == "B" || str == "b" || str == "1") return kSideB;
    }
    return 0;
  };
  auto as_bool = [&]() -> bool {
    if (value.type() == typeid(bool)) return std::any_cast<bool>(value);
    if (value.type() == typeid(int)) return std::any_cast<int>(value) != 0;
    return false;
  };
  switch (fid) {
    case kFidBoardSide:
      board_side = (as_int() == kSideA) ? kSideA : kSideB;
      return;
    case kFidPulseEnabled:       pulse_enabled = as_bool(); return;
    case kFidCurrentPlayer:      current_player_ = as_int(); return;
    case kFidGameFirstPlayer:    game_first_player_ = as_int(); return;
    case kFidWinner:             winner_ = as_int(); return;
    case kFidTerminal:           terminal = as_bool(); return;
    case kFidEndTriggered:       end_triggered = as_bool(); return;
    case kFidTurnStarted:        turn_started = as_bool(); return;
    case kFidTookCardThisTurn:   took_card_this_turn = as_bool(); return;
    case kFidSelectedTokens:
      selected_tokens[idx[0]] = static_cast<std::int8_t>(as_int()); return;
    case kFidCentralBoardCounts:
      central_board_counts[idx[0]][idx[1]] = as_int(); return;
    case kFidAnimalMarket:
      animal_market[idx[0]] = static_cast<std::int8_t>(as_int()); return;
    case kFidAnimalDeck:
      animal_deck[idx[0]] = static_cast<std::int8_t>(as_int()); return;
    case kFidAnimalDeckCount:
      animal_deck_count = as_int(); return;
    case kFidPouchCounts:
      pouch_counts[idx[0]] = as_int(); return;
    case kFidTowerType:
      tower_type[idx[0]][idx[1]] = static_cast<std::int8_t>(as_int()); return;
    case kFidHasAnimal:
      has_animal[idx[0]][idx[1]] = static_cast<std::int8_t>(as_int()); return;
    case kFidHeldCards:
      held_cards[idx[0]][idx[1]] = static_cast<std::int8_t>(as_int()); return;
    case kFidCubeRemaining:
      cube_remaining[idx[0]][idx[1]] = static_cast<std::int8_t>(as_int()); return;
    case kFidCubeInitial:
      cube_initial[idx[0]][idx[1]] = static_cast<std::int8_t>(as_int()); return;
    case kFidSpaceRemaining:
      space_remaining[idx[0]] = static_cast<std::int8_t>(as_int()); return;
    case kFidAnimalScores:
      animal_scores[idx[0]] = as_int(); return;
    case kFidLandscapeScores:
      landscape_scores[idx[0]] = as_int(); return;
    case kFidCompletedCards:
      completed_cards[idx[0]] = static_cast<std::int8_t>(as_int()); return;
  }
}

// ---- HarmoniesMixBeliefTracker ----

template <int NPlayers>
void HarmoniesMixBeliefTracker<NPlayers>::init(
    IGameState& /*state*/, int /*perspective*/, const AnyMap& /*payload*/) {}

template <int NPlayers>
void HarmoniesMixBeliefTracker<NPlayers>::observe_public_event(
    int /*actor*/, ActionId /*action*/,
    const std::vector<PublicEvent>& /*events*/) {}

template <int NPlayers>
void HarmoniesMixBeliefTracker<NPlayers>::randomize_unseen(
    IGameState& state, int /*observer*/, std::mt19937_64& rng) const {
  auto& s = checked_cast<HarmoniesMixState<NPlayers>>(state);
  const int n_cards = s.num_active_cards();

  std::vector<int> unseen;
  unseen.reserve(n_cards);
  std::array<bool, kNumAllCards> in_market_or_hand{};
  for (int c = 0; c < n_cards; ++c) {
    if (s.completed_cards[c]) in_market_or_hand[c] = true;
  }
  for (int slot = 0; slot < kSlots; ++slot) {
    const int cid = s.animal_market[slot];
    if (cid > 0 && cid <= kNumAllCards) in_market_or_hand[cid - 1] = true;
  }
  for (int p = 0; p < NPlayers; ++p) {
    for (int i = 0; i < kHandSize; ++i) {
      const int cid = s.held_cards[p][i];
      if (cid > 0 && cid <= kNumAllCards) in_market_or_hand[cid - 1] = true;
    }
  }
  for (int c = 0; c < n_cards; ++c) {
    if (!in_market_or_hand[c]) unseen.push_back(c);
  }

  for (int i = static_cast<int>(unseen.size()) - 1; i > 0; --i) {
    const int j = static_cast<int>(rng() % static_cast<std::uint64_t>(i + 1));
    std::swap(unseen[i], unseen[j]);
  }

  if (static_cast<int>(unseen.size()) != s.animal_deck_count) {
    throw std::runtime_error(
        "HarmoniesMixBeliefTracker::randomize_unseen: " +
        std::to_string(unseen.size()) + " cards are unaccounted for but the "
        "public deck count is " + std::to_string(s.animal_deck_count));
  }
  s.animal_deck.fill(0);
  for (int i = 0; i < s.animal_deck_count; ++i) {
    s.animal_deck[unseen[i]] = 1;
  }
}

template <int NPlayers>
std::unique_ptr<IBeliefTracker> HarmoniesMixBeliefTracker<NPlayers>::clone() const {
  return std::make_unique<HarmoniesMixBeliefTracker<NPlayers>>(*this);
}

template <int NPlayers>
AnyMap HarmoniesMixBeliefTracker<NPlayers>::serialize() const {
  return {};
}

// ---- Serialization, action description & public-state snapshot hydration ----

template <int NPlayers>
AnyMap serialize_harmonies_mix(const IGameState& state) {
  const auto& s = checked_cast<HarmoniesMixState<NPlayers>>(state);
  const int n_hexes = s.num_hexes();

  AnyMap m;
  m["current_player"] = std::any(s.current_player());
  m["is_terminal"] = std::any(s.is_terminal());
  m["winner"] = std::any(s.winner());
  m["num_players"] = std::any(NPlayers);
  m["first_player"] = std::any(s.first_player());
  m["turn_started"] = std::any(s.turn_started);
  m["took_card_this_turn"] = std::any(s.took_card_this_turn);
  m["end_triggered"] = std::any(s.end_triggered);
  m["board_side"] = std::any(std::string(s.board_side == kSideB ? "B" : "A"));
  m["pulse_enabled"] = std::any(s.pulse_enabled);
  m["num_active_cards"] = std::any(s.num_active_cards());

  std::vector<std::any> columns;
  if (s.board_side == kSideB) {
    using Geo = Board<kSideB>;
    for (int q = 0; q < Geo::kColumns; ++q) {
      std::vector<int> col;
      for (int i = 0; i < Geo::kColumnHeight[q]; ++i) col.push_back(Geo::kColumnStart[q] + i);
      columns.push_back(std::any(std::move(col)));
    }
  } else {
    using Geo = Board<kSideA>;
    for (int q = 0; q < Geo::kColumns; ++q) {
      std::vector<int> col;
      for (int i = 0; i < Geo::kColumnHeight[q]; ++i) col.push_back(Geo::kColumnStart[q] + i);
      columns.push_back(std::any(std::move(col)));
    }
  }
  m["board_columns"] = std::any(columns);

  AnyMap layout;
  layout["select_slot"] = std::any(kMixActSelectSlotBase);
  layout["take_card"] = std::any(kMixActTakeBaseCardBase);
  layout["place_token"] = std::any(kMixActPlaceTokenBase);
  layout["place_cube"] = std::any(kMixActPlaceBaseCubeBase);
  layout["end_turn"] = std::any(kMixActEndTurn);
  layout["take_pulse_card"] = std::any(kMixActTakePulseCardBase);
  layout["place_pulse_cube"] = std::any(kMixActPlacePulseCubeBase);
  layout["max_hexes"] = std::any(kMaxHexes);
  layout["action_space"] = std::any(kMixActionSpace);
  m["action_layout"] = std::any(layout);

  std::vector<int> selected(kColors);
  for (int c = 0; c < kColors; ++c) selected[c] = static_cast<int>(s.selected_tokens[c]);
  m["selected_tokens"] = std::any(selected);

  std::vector<std::any> central_any;
  for (int slot = 0; slot < kSlots; ++slot) {
    std::vector<int> row(kColors);
    for (int c = 0; c < kColors; ++c) row[c] = s.central_board_counts[slot][c];
    central_any.push_back(std::any(std::move(row)));
  }
  m["central_board_counts"] = std::any(central_any);

  std::vector<int> market(kSlots);
  for (int sl = 0; sl < kSlots; ++sl) market[sl] = static_cast<int>(s.animal_market[sl]);
  m["animal_market"] = std::any(market);

  std::vector<int> deck(kNumAllCards), completed(kNumAllCards);
  for (int i = 0; i < kNumAllCards; ++i) {
    deck[i] = static_cast<int>(s.animal_deck[i]);
    completed[i] = static_cast<int>(s.completed_cards[i]);
  }
  m["animal_deck"] = std::any(deck);
  m["animal_deck_count"] = std::any(s.animal_deck_count);
  m["completed_cards"] = std::any(completed);

  std::vector<int> pouch(kColors);
  for (int c = 0; c < kColors; ++c) pouch[c] = s.pouch_counts[c];
  m["pouch_counts"] = std::any(pouch);

  std::vector<std::any> players_any;
  for (int p = 0; p < NPlayers; ++p) {
    AnyMap pm;
    std::vector<int> tt(n_hexes), ha(n_hexes);
    for (int h = 0; h < n_hexes; ++h) {
      tt[h] = static_cast<int>(s.tower_type[p][h]);
      ha[h] = static_cast<int>(s.has_animal[p][h]);
    }
    pm["tower_type"] = std::any(tt);
    pm["has_animal"] = std::any(ha);
    std::vector<int> hc(kHandSize), cr(kHandSize), ci(kHandSize);
    for (int i = 0; i < kHandSize; ++i) {
      hc[i] = static_cast<int>(s.held_cards[p][i]);
      cr[i] = static_cast<int>(s.cube_remaining[p][i]);
      ci[i] = static_cast<int>(s.cube_initial[p][i]);
    }
    pm["held_cards"] = std::any(hc);
    pm["cube_remaining"] = std::any(cr);
    pm["cube_initial"] = std::any(ci);
    pm["space_remaining"] = std::any(static_cast<int>(s.space_remaining[p]));
    pm["animal_score"] = std::any(s.animal_scores[p]);
    pm["landscape_score"] = std::any(s.landscape_scores[p]);
    pm["score"] = std::any(s.animal_scores[p] + s.landscape_scores[p]);
    players_any.push_back(std::any(std::move(pm)));
  }
  m["players"] = std::any(players_any);
  return m;
}

AnyMap describe_harmonies_mix(ActionId action) {
  const int a = static_cast<int>(action);
  AnyMap m;
  m["action_id"] = std::any(a);
  if (a >= kMixActSelectSlotBase && a < kMixActTakeBaseCardBase) {
    m["type"] = std::any(std::string("select_slot"));
    m["slot"] = std::any(a - kMixActSelectSlotBase);
  } else if (a >= kMixActTakeBaseCardBase && a < kMixActPlaceTokenBase) {
    m["type"] = std::any(std::string("take_card"));
    m["card_id"] = std::any(a - kMixActTakeBaseCardBase + 1);
  } else if (a >= kMixActPlaceTokenBase && a < kMixActPlaceBaseCubeBase) {
    const int rel = a - kMixActPlaceTokenBase;
    m["type"] = std::any(std::string("place_token"));
    m["hex"] = std::any(rel / kColors);
    m["color"] = std::any(rel % kColors + 1);
  } else if (a >= kMixActPlaceBaseCubeBase && a < kMixActEndTurn) {
    const int rel = a - kMixActPlaceBaseCubeBase;
    m["type"] = std::any(std::string("place_cube"));
    m["hex"] = std::any(rel / kNumBaseCards);
    m["card_id"] = std::any(rel % kNumBaseCards + 1);
  } else if (a == kMixActEndTurn) {
    m["type"] = std::any(std::string("end_turn"));
  } else if (a >= kMixActTakePulseCardBase && a < kMixActPlacePulseCubeBase) {
    m["type"] = std::any(std::string("take_card"));
    m["card_id"] = std::any(kNumBaseCards + 1 + (a - kMixActTakePulseCardBase));
  } else if (a >= kMixActPlacePulseCubeBase && a < kMixActionSpace) {
    const int rel = a - kMixActPlacePulseCubeBase;
    m["type"] = std::any(std::string("place_cube"));
    m["hex"] = std::any(rel / kNumPulseCards);
    m["card_id"] = std::any(kNumBaseCards + 1 + (rel % kNumPulseCards));
  } else {
    m["type"] = std::any(std::string("invalid"));
  }
  return m;
}

std::vector<PublicEvent> extract_harmonies_mix_events(
    const IGameState& /*before*/, ActionId /*action*/,
    const IGameState& /*after*/, int /*perspective*/) {
  return {};
}

template <int NPlayers>
void apply_harmonies_mix_public_state(
    IGameState& state, const AnyMap& snap, int receiver_seat) {
  auto& s = checked_cast<HarmoniesMixState<NPlayers>>(state);
  if (snap.count(viz::kVizSliceKey)) {
    viz::apply_public_snapshot(state, HarmoniesMixState<NPlayers>::schema(),
                               receiver_seat, snap);
    if (s.board_side == kSideA) {
      for (int p = 0; p < NPlayers; ++p) {
        for (int h = Board<kSideA>::kHexes; h < kMaxHexes; ++h) {
          s.tower_type[p][h] = 0;
          s.has_animal[p][h] = 0;
        }
      }
    }
    return;
  }

  // Flat-dict snapshot hydration (e.g., external BGA / bridge snapshot).
  auto get_int = [](const AnyMap& m, const char* k, int def) -> int {
    auto it = m.find(k);
    if (it == m.end()) return def;
    if (it->second.type() == typeid(int)) return std::any_cast<int>(it->second);
    if (it->second.type() == typeid(bool)) return std::any_cast<bool>(it->second) ? 1 : 0;
    if (it->second.type() == typeid(std::string)) {
      const auto& str = std::any_cast<const std::string&>(it->second);
      if (str == "A" || str == "a" || str == "0") return kSideA;
      if (str == "B" || str == "b" || str == "1") return kSideB;
    }
    return def;
  };
  auto get_bool = [](const AnyMap& m, const char* k, bool def) -> bool {
    auto it = m.find(k);
    if (it == m.end()) return def;
    if (it->second.type() == typeid(bool)) return std::any_cast<bool>(it->second);
    if (it->second.type() == typeid(int)) return std::any_cast<int>(it->second) != 0;
    return def;
  };
  auto get_vec = [](const AnyMap& m, const char* k) -> std::vector<int> {
    auto it = m.find(k);
    if (it == m.end()) return {};
    return viz::detail::any_to_int_vec(it->second, k);
  };

  s.board_side = (get_int(snap, "board_side", s.board_side) == kSideA) ? kSideA : kSideB;
  s.pulse_enabled = get_bool(snap, "pulse_enabled", s.pulse_enabled);
  s.current_player_ = get_int(snap, "current_player", s.current_player_);
  s.game_first_player_ = get_int(snap, "game_first_player",
                                 get_int(snap, "first_player", s.game_first_player_));
  s.winner_ = get_int(snap, "winner", s.winner_);
  s.terminal = get_bool(snap, "terminal", get_bool(snap, "is_terminal", s.terminal));
  s.end_triggered = get_bool(snap, "end_triggered", s.end_triggered);
  s.turn_started = get_bool(snap, "turn_started", s.turn_started);
  s.took_card_this_turn = get_bool(snap, "took_card_this_turn", s.took_card_this_turn);
  s.animal_deck_count = get_int(snap, "animal_deck_count", s.animal_deck_count);

  if (auto v = get_vec(snap, "selected_tokens"); !v.empty()) {
    for (int c = 0; c < kColors && c < static_cast<int>(v.size()); ++c)
      s.selected_tokens[c] = static_cast<std::int8_t>(v[c]);
  }
  if (auto it = snap.find("central_board_counts");
      it != snap.end() && it->second.type() == typeid(std::vector<std::any>)) {
    const auto& rows = std::any_cast<const std::vector<std::any>&>(it->second);
    for (int sl = 0; sl < kSlots && sl < static_cast<int>(rows.size()); ++sl) {
      const auto row = viz::detail::any_to_int_vec(rows[sl], "central_board_counts");
      for (int c = 0; c < kColors && c < static_cast<int>(row.size()); ++c)
        s.central_board_counts[sl][c] = row[c];
    }
  }
  if (auto v = get_vec(snap, "animal_market"); !v.empty()) {
    s.animal_market.fill(0);
    for (int sl = 0; sl < kSlots && sl < static_cast<int>(v.size()); ++sl)
      s.animal_market[sl] = static_cast<std::int8_t>(v[sl]);
  }
  if (auto v = get_vec(snap, "completed_cards"); !v.empty()) {
    s.completed_cards.fill(0);
    for (int i = 0; i < kNumAllCards && i < static_cast<int>(v.size()); ++i)
      s.completed_cards[i] = static_cast<std::int8_t>(v[i]);
  }
  if (auto v = get_vec(snap, "pouch_counts"); !v.empty()) {
    for (int c = 0; c < kColors && c < static_cast<int>(v.size()); ++c)
      s.pouch_counts[c] = v[c];
  }
  if (auto it = snap.find("players");
      it != snap.end() && it->second.type() == typeid(std::vector<std::any>)) {
    const auto& pls = std::any_cast<const std::vector<std::any>&>(it->second);
    const int n_hexes = s.num_hexes();
    for (int p = 0; p < NPlayers && p < static_cast<int>(pls.size()); ++p) {
      if (pls[p].type() != typeid(AnyMap)) continue;
      const auto& pm = std::any_cast<const AnyMap&>(pls[p]);
      s.tower_type[p].fill(0);
      s.has_animal[p].fill(0);
      const auto tt = get_vec(pm, "tower_type");
      const auto ha = get_vec(pm, "has_animal");
      int empty_cnt = 0;
      for (int h = 0; h < n_hexes; ++h) {
        if (h < static_cast<int>(tt.size())) s.tower_type[p][h] = static_cast<std::int8_t>(tt[h]);
        if (h < static_cast<int>(ha.size())) s.has_animal[p][h] = static_cast<std::int8_t>(ha[h]);
        if (s.tower_type[p][h] == 0) ++empty_cnt;
      }
      s.held_cards[p].fill(0);
      s.cube_remaining[p].fill(0);
      s.cube_initial[p].fill(0);
      const auto hc = get_vec(pm, "held_cards");
      const auto cr = get_vec(pm, "cube_remaining");
      const auto ci = get_vec(pm, "cube_initial");
      for (int i = 0; i < kHandSize; ++i) {
        if (i < static_cast<int>(hc.size())) s.held_cards[p][i] = static_cast<std::int8_t>(hc[i]);
        if (i < static_cast<int>(cr.size())) s.cube_remaining[p][i] = static_cast<std::int8_t>(cr[i]);
        if (i < static_cast<int>(ci.size())) s.cube_initial[p][i] = static_cast<std::int8_t>(ci[i]);
      }
      s.space_remaining[p] = static_cast<std::int8_t>(
          get_int(pm, "space_remaining", empty_cnt));
      s.animal_scores[p] = get_int(pm, "animal_score", s.animal_scores[p]);
      s.landscape_scores[p] = get_int(
          pm, "landscape_score",
          HarmoniesMixRules<NPlayers>::landscape_breakdown(s.board_side, s.tower_type[p])
              .total());
    }
  }
  if (s.viz_.empty()) {
    viz::init_viz(s, HarmoniesMixState<NPlayers>::schema());
  }
}

template class HarmoniesMixState<2>;
template class HarmoniesMixBeliefTracker<2>;
template AnyMap serialize_harmonies_mix<2>(const IGameState& state);
template void apply_harmonies_mix_public_state<2>(
    IGameState& state, const AnyMap& snap, int receiver_seat);

}  // namespace board_ai::harmonies
