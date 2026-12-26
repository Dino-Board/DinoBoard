#include "castlecombo_state.h"

#include <algorithm>
#include <stdexcept>
#include <string>

#include "../../engine/core/masked_state.h"
#include "../../engine/core/rng_salt.h"
#include "../../engine/core/schema_hash.h"
#include "../../engine/core/viz_runtime.h"

namespace board_ai::castlecombo {

namespace {

enum : viz::FieldId {
  kFidHasExpansion = 0,
  kFidCurrentPlayer,
  kFidGameFirstPlayer,
  kFidTerminal,
  kFidWinner,
  kFidPhase,
  kFidMessenger,
  kFidKeySpentThisTurn,
  kFidLockUsedThisTurn,
  kFidActiveSourceCard,
  kFidActiveCell,
  kFidBoughtCell,
  kFidReturnStep,
  kFidCastleRiverLen,
  kFidVillageRiverLen,
  kFidCastleDeckLen,
  kFidVillageDeckLen,
  kFidCastleDiscardLen,
  kFidVillageDiscardLen,
  kFidCastleRiver,
  kFidVillageRiver,
  kFidCastleDiscard,
  kFidVillageDiscard,
  kFidGold,
  kFidKeys,
  kFidTableauCount,
  kFidGridH,
  kFidGridW,
  kFidFinalVp,
  kFidLeftoverGold,
  kFidGridState,
  kFidGridCard,
  kFidGridPurseGold,
  kFidGridLockKey,
  kFidGridOrder,
  kFidKnownBuriedLen,
  kFidKnownBuriedCards,
  kFidCastleDeck,
  kFidVillageDeck,
  kFidCount
};

static_assert(kFidCount == CastleComboState::kNumSchemaFields,
              "FieldId enum must match CastleComboState::kNumSchemaFields");

viz::VisibilitySchema build_schema(int n_players) {
  viz::VisibilitySchema schema;
  schema.n_players = n_players;

  viz::declare_field(schema, "has_expansion",       viz::all_public({}, n_players));
  viz::declare_field(schema, "current_player",      viz::all_public({}, n_players));
  viz::declare_field(schema, "game_first_player",   viz::all_public({}, n_players));
  viz::declare_field(schema, "terminal",            viz::all_public({}, n_players));
  viz::declare_field(schema, "winner",              viz::all_public({}, n_players));
  viz::declare_field(schema, "phase",               viz::all_public({}, n_players));
  viz::declare_field(schema, "messenger",           viz::all_public({}, n_players));
  viz::declare_field(schema, "key_spent_this_turn", viz::all_public({}, n_players));
  viz::declare_field(schema, "lock_used_this_turn", viz::all_public({}, n_players));
  viz::declare_field(schema, "active_source_card",  viz::all_public({}, n_players));
  viz::declare_field(schema, "active_cell",         viz::all_public({}, n_players));
  viz::declare_field(schema, "bought_cell",         viz::all_public({}, n_players));
  viz::declare_field(schema, "return_step",         viz::all_public({}, n_players));
  viz::declare_field(schema, "castle_river_len",    viz::all_public({}, n_players));
  viz::declare_field(schema, "village_river_len",   viz::all_public({}, n_players));
  viz::declare_field(schema, "castle_deck_len",     viz::all_public({}, n_players));
  viz::declare_field(schema, "village_deck_len",    viz::all_public({}, n_players));
  viz::declare_field(schema, "castle_discard_len",  viz::all_public({}, n_players));
  viz::declare_field(schema, "village_discard_len", viz::all_public({}, n_players));

  viz::declare_field(schema, "castle_river",    viz::all_public({kRiverSize}, n_players));
  viz::declare_field(schema, "village_river",   viz::all_public({kRiverSize}, n_players));
  viz::declare_field(schema, "castle_discard",  viz::all_public({kMaxDeckSize}, n_players));
  viz::declare_field(schema, "village_discard", viz::all_public({kMaxDeckSize}, n_players));

  viz::declare_field(schema, "gold",          viz::all_public({n_players}, n_players));
  viz::declare_field(schema, "keys",          viz::all_public({n_players}, n_players));
  viz::declare_field(schema, "tableau_count", viz::all_public({n_players}, n_players));
  viz::declare_field(schema, "grid_h",        viz::all_public({n_players}, n_players));
  viz::declare_field(schema, "grid_w",        viz::all_public({n_players}, n_players));
  viz::declare_field(schema, "final_vp",      viz::all_public({n_players}, n_players));
  viz::declare_field(schema, "leftover_gold", viz::all_public({n_players}, n_players));

  viz::declare_field(schema, "grid_state",      viz::all_public({n_players, kGridCells}, n_players));
  viz::declare_field(schema, "grid_card",       viz::all_public({n_players, kGridCells}, n_players));
  viz::declare_field(schema, "grid_purse_gold", viz::all_public({n_players, kGridCells}, n_players));
  viz::declare_field(schema, "grid_lock_key",   viz::all_public({n_players, kGridCells}, n_players));
  viz::declare_field(schema, "grid_order",      viz::all_public({n_players, kGridCells}, n_players));

  viz::declare_field(schema, "known_buried_len",   viz::all_public({}, n_players));
  viz::declare_field(schema, "known_buried_cards", viz::all_public({CastleComboState::kMaxFaceDownCards}, n_players));

  viz::declare_field(schema, "castle_deck",  viz::all_hidden({kMaxDeckSize}, n_players));
  viz::declare_field(schema, "village_deck", viz::all_hidden({kMaxDeckSize}, n_players));

  if (static_cast<int>(schema.fields.size()) != CastleComboState::kNumSchemaFields) {
    throw std::logic_error("CastleComboState::build_schema: field count mismatch");
  }
  return schema;
}

template <typename Vec>
void fisher_yates_shuffle(Vec& v, int count, std::mt19937_64& rng) {
  for (int i = count - 1; i > 0; --i) {
    const int j = static_cast<int>(rng() % static_cast<std::uint64_t>(i + 1));
    std::swap(v[static_cast<std::size_t>(i)], v[static_cast<std::size_t>(j)]);
  }
}

void validate_card_for_deck(int cid, DeckType expected_deck, bool use_expansion,
                            const char* ctx) {
  const CardDef& def = card_def(cid);
  if (def.deck != expected_deck) {
    throw std::invalid_argument(std::string(ctx) + ": card " + std::to_string(cid) +
                                " belongs to wrong deck");
  }
  if (def.is_expansion && !use_expansion) {
    throw std::invalid_argument(std::string(ctx) + ": expansion card " +
                                std::to_string(cid) + " used in base mode");
  }
}

std::int8_t face_down_sentinel_for_card(int card_id) {
  if (card_id >= 0) {
    return card_def(card_id).deck == DeckType::kCastle ? kFaceDownCastle : kFaceDownVillage;
  }
  if (card_id == kFaceDownCastle || card_id == kFaceDownVillage ||
      card_id == kFaceDownUnknownDeck) {
    return static_cast<std::int8_t>(card_id);
  }
  return kFaceDownUnknownDeck;
}

}  // namespace

const viz::VisibilitySchema& CastleComboState::schema_for_players(int num_players) {
  static const std::array<viz::VisibilitySchema, 4> kSchemas = {
      build_schema(2),
      build_schema(3),
      build_schema(4),
      build_schema(5),
  };
  if (num_players < kMinPlayers || num_players > kMaxPlayers) {
    throw std::invalid_argument(
        "CastleComboState::schema_for_players: num_players out of [2, 5]: " +
        std::to_string(num_players));
  }
  return kSchemas[static_cast<std::size_t>(num_players - kMinPlayers)];
}

CastleComboState::CastleComboState(MixMode mode, int num_players)
    : mix_mode_(mode), num_players_(num_players) {
  if (num_players_ < kMinPlayers || num_players_ > kMaxPlayers) {
    throw std::invalid_argument(
        "CastleComboState: num_players must be in [2, 5], got " +
        std::to_string(num_players_));
  }
  reset_with_seed(0xC0FFEEu);
}

void CastleComboState::reset_with_seed(std::uint64_t seed) {
  IGameState::reset_step_count_base();

  bool use_exp = false;
  switch (mix_mode_) {
    case MixMode::kMixAll:
      use_exp =
          (board_ai::rng::derive_subseed(seed, "castlecombo.mix_mode") & 1ULL) != 0ULL;
      break;
    case MixMode::kFixedBase:
      use_exp = false;
      break;
    case MixMode::kFixedExp:
      use_exp = true;
      break;
  }

  std::mt19937_64 rng(seed);

  std::vector<int> castle_cards;
  std::vector<int> village_cards;
  castle_cards.reserve(kMaxDeckSize);
  village_cards.reserve(kMaxDeckSize);

  for (int cid = kBaseCastleFirst; cid <= kBaseCastleLast; ++cid) {
    castle_cards.push_back(cid);
  }
  for (int cid = kBaseVillageFirst; cid <= kBaseVillageLast; ++cid) {
    village_cards.push_back(cid);
  }
  if (use_exp) {
    for (int cid = kExpCastleFirst; cid <= kExpCastleLast; ++cid) {
      castle_cards.push_back(cid);
    }
    for (int cid = kExpVillageFirst; cid <= kExpVillageLast; ++cid) {
      village_cards.push_back(cid);
    }
  }

  fisher_yates_shuffle(castle_cards, static_cast<int>(castle_cards.size()), rng);
  fisher_yates_shuffle(village_cards, static_cast<int>(village_cards.size()), rng);

  init_with_decks(use_exp, castle_cards, village_cards);
}

void CastleComboState::init_with_decks(
    bool use_expansion,
    const std::vector<int>& castle_deck_top_first,
    const std::vector<int>& village_deck_top_first) {
  IGameState::reset_step_count_base();
  undo_stack.clear();
  clear_injected_reshuffles();

  if (static_cast<int>(castle_deck_top_first.size()) > kMaxDeckSize ||
      static_cast<int>(village_deck_top_first.size()) > kMaxDeckSize) {
    throw std::invalid_argument("CastleComboState::init_with_decks: deck exceeds 45 cards");
  }
  for (int cid : castle_deck_top_first) {
    validate_card_for_deck(cid, DeckType::kCastle, use_expansion, "init_with_decks(castle)");
  }
  for (int cid : village_deck_top_first) {
    validate_card_for_deck(cid, DeckType::kVillage, use_expansion, "init_with_decks(village)");
  }

  has_expansion = use_expansion ? 1 : 0;
  current_player_ = 0;
  game_first_player_ = 0;
  terminal_ = false;
  winner_ = -1;
  phase = Phase::kPhaseTurn;
  messenger = DeckType::kVillage;
  key_spent_this_turn = 0;
  lock_used_this_turn = 0;
  active_source_card = kEmptyCard;
  active_cell = -1;
  bought_cell = -1;
  return_step = ReturnStep::kRetToTurn;

  castle_river.fill(kEmptyCard);
  village_river.fill(kEmptyCard);
  castle_deck.fill(kEmptyCard);
  village_deck.fill(kEmptyCard);
  castle_discard.fill(kEmptyCard);
  village_discard.fill(kEmptyCard);
  castle_discard_len = 0;
  village_discard_len = 0;

  castle_river_len = std::min(kRiverSize, static_cast<int>(castle_deck_top_first.size()));
  for (int i = 0; i < castle_river_len; ++i) {
    castle_river[static_cast<std::size_t>(i)] =
        static_cast<std::int8_t>(castle_deck_top_first[static_cast<std::size_t>(i)]);
  }
  castle_deck_len = static_cast<int>(castle_deck_top_first.size()) - castle_river_len;
  for (int i = 0; i < castle_deck_len; ++i) {
    castle_deck[static_cast<std::size_t>(i)] = static_cast<std::int8_t>(
        castle_deck_top_first[static_cast<std::size_t>(castle_river_len + i)]);
  }

  village_river_len = std::min(kRiverSize, static_cast<int>(village_deck_top_first.size()));
  for (int i = 0; i < village_river_len; ++i) {
    village_river[static_cast<std::size_t>(i)] =
        static_cast<std::int8_t>(village_deck_top_first[static_cast<std::size_t>(i)]);
  }
  village_deck_len = static_cast<int>(village_deck_top_first.size()) - village_river_len;
  for (int i = 0; i < village_deck_len; ++i) {
    village_deck[static_cast<std::size_t>(i)] = static_cast<std::int8_t>(
        village_deck_top_first[static_cast<std::size_t>(village_river_len + i)]);
  }

  if (village_river_len == 0 && castle_river_len > 0) {
    messenger = DeckType::kCastle;
  }

  gold.fill(0);
  keys.fill(0);
  tableau_count.fill(0);
  grid_h.fill(0);
  grid_w.fill(0);
  final_vp.fill(0);
  leftover_gold.fill(0);
  origin_x_.fill(0);
  origin_y_.fill(0);
  known_buried_cards.fill(kEmptyCard);
  known_buried_len = 0;

  for (int p = 0; p < kMaxPlayers; ++p) {
    const auto pu = static_cast<std::size_t>(p);
    if (p < num_players_) {
      gold[pu] = kStartGold;
      keys[pu] = kStartKeys;
    }
    grid_state[pu].fill(static_cast<std::int8_t>(CellState::kCellEmpty));
    grid_card[pu].fill(kEmptyCard);
    grid_purse_gold[pu].fill(0);
    grid_lock_key[pu].fill(0);
    grid_order[pu].fill(-1);
  }

  viz::init_viz(*this, schema_ref());
}

void CastleComboState::push_undo() {
  UndoRecord rec;
  rec.has_expansion = has_expansion;
  rec.current_player = current_player_;
  rec.game_first_player = game_first_player_;
  rec.terminal = terminal_;
  rec.winner = winner_;
  rec.phase = phase;
  rec.messenger = messenger;
  rec.key_spent_this_turn = key_spent_this_turn;
  rec.lock_used_this_turn = lock_used_this_turn;
  rec.active_source_card = active_source_card;
  rec.active_cell = active_cell;
  rec.bought_cell = bought_cell;
  rec.return_step = return_step;
  rec.castle_river_len = castle_river_len;
  rec.village_river_len = village_river_len;
  rec.castle_deck_len = castle_deck_len;
  rec.village_deck_len = village_deck_len;
  rec.castle_discard_len = castle_discard_len;
  rec.village_discard_len = village_discard_len;
  rec.castle_river = castle_river;
  rec.village_river = village_river;
  rec.castle_discard = castle_discard;
  rec.village_discard = village_discard;
  rec.gold = gold;
  rec.keys = keys;
  rec.tableau_count = tableau_count;
  rec.grid_h = grid_h;
  rec.grid_w = grid_w;
  rec.final_vp = final_vp;
  rec.leftover_gold = leftover_gold;
  rec.grid_state = grid_state;
  rec.grid_card = grid_card;
  rec.grid_purse_gold = grid_purse_gold;
  rec.grid_lock_key = grid_lock_key;
  rec.grid_order = grid_order;
  rec.castle_deck = castle_deck;
  rec.village_deck = village_deck;
  rec.origin_x = origin_x_;
  rec.origin_y = origin_y_;
  rec.known_buried_len = known_buried_len;
  rec.known_buried_cards = known_buried_cards;
  undo_stack.push_back(rec);
}

void CastleComboState::pop_undo() {
  if (undo_stack.empty()) {
    throw std::runtime_error("CastleComboState::pop_undo: empty undo_stack");
  }
  const UndoRecord& rec = undo_stack.back();
  has_expansion = rec.has_expansion;
  current_player_ = rec.current_player;
  game_first_player_ = rec.game_first_player;
  terminal_ = rec.terminal;
  winner_ = rec.winner;
  phase = rec.phase;
  messenger = rec.messenger;
  key_spent_this_turn = rec.key_spent_this_turn;
  lock_used_this_turn = rec.lock_used_this_turn;
  active_source_card = rec.active_source_card;
  active_cell = rec.active_cell;
  bought_cell = rec.bought_cell;
  return_step = rec.return_step;
  castle_river_len = rec.castle_river_len;
  village_river_len = rec.village_river_len;
  castle_deck_len = rec.castle_deck_len;
  village_deck_len = rec.village_deck_len;
  castle_discard_len = rec.castle_discard_len;
  village_discard_len = rec.village_discard_len;
  castle_river = rec.castle_river;
  village_river = rec.village_river;
  castle_discard = rec.castle_discard;
  village_discard = rec.village_discard;
  gold = rec.gold;
  keys = rec.keys;
  tableau_count = rec.tableau_count;
  grid_h = rec.grid_h;
  grid_w = rec.grid_w;
  final_vp = rec.final_vp;
  leftover_gold = rec.leftover_gold;
  grid_state = rec.grid_state;
  grid_card = rec.grid_card;
  grid_purse_gold = rec.grid_purse_gold;
  grid_lock_key = rec.grid_lock_key;
  grid_order = rec.grid_order;
  castle_deck = rec.castle_deck;
  village_deck = rec.village_deck;
  origin_x_ = rec.origin_x;
  origin_y_ = rec.origin_y;
  known_buried_len = rec.known_buried_len;
  known_buried_cards = rec.known_buried_cards;
  undo_stack.pop_back();
}

void CastleComboState::inject_reshuffle_deck(DeckType deck,
                                             const std::vector<int>& order_top_first) {
  const std::size_t d = static_cast<std::size_t>(deck);
  injected_reshuffles_[d].push_back(order_top_first);
}

void CastleComboState::clear_injected_reshuffles() noexcept {
  injected_reshuffles_[0].clear();
  injected_reshuffles_[1].clear();
}

bool CastleComboState::has_injected_reshuffle(DeckType deck) const noexcept {
  return !injected_reshuffles_[static_cast<std::size_t>(deck)].empty();
}

void CastleComboState::record_face_down_card(int card_id) noexcept {
  if (card_id < 0 || card_id >= kNumTotalCards) return;
  int len = std::clamp(known_buried_len, 0, kMaxFaceDownCards);
  for (int i = 0; i < len; ++i) {
    if (known_buried_cards[static_cast<std::size_t>(i)] == card_id) return;
  }
  if (len >= kMaxFaceDownCards) return;
  int ins = len;
  while (ins > 0 && known_buried_cards[static_cast<std::size_t>(ins - 1)] > card_id) {
    known_buried_cards[static_cast<std::size_t>(ins)] =
        known_buried_cards[static_cast<std::size_t>(ins - 1)];
    --ins;
  }
  known_buried_cards[static_cast<std::size_t>(ins)] = static_cast<std::int8_t>(card_id);
  known_buried_len = len + 1;
}

void CastleComboState::set_deck_top_first(DeckType deck,
                                          const std::vector<int>& cards_top_first) {
  if (static_cast<int>(cards_top_first.size()) > kMaxDeckSize) {
    throw std::invalid_argument("CastleComboState::set_deck_top_first: exceeds 45 cards");
  }
  auto& arr = (deck == DeckType::kCastle) ? castle_deck : village_deck;
  int& len = (deck == DeckType::kCastle) ? castle_deck_len : village_deck_len;
  arr.fill(kEmptyCard);
  len = static_cast<int>(cards_top_first.size());
  for (int i = 0; i < len; ++i) {
    const int cid = cards_top_first[static_cast<std::size_t>(i)];
    validate_card_for_deck(cid, deck, is_expansion(), "set_deck_top_first");
    arr[static_cast<std::size_t>(i)] = static_cast<std::int8_t>(cid);
  }
}

void CastleComboState::set_river_cards(DeckType deck, const std::vector<int>& cards) {
  if (cards.size() > static_cast<std::size_t>(kRiverSize)) {
    throw std::invalid_argument("CastleComboState::set_river_cards: exceeds 3 cards");
  }
  auto& arr = (deck == DeckType::kCastle) ? castle_river : village_river;
  int& len = (deck == DeckType::kCastle) ? castle_river_len : village_river_len;
  arr.fill(kEmptyCard);
  const std::size_t n = std::min(cards.size(), arr.size());
  len = static_cast<int>(n);
  for (std::size_t i = 0; i < n; ++i) {
    const int cid = cards[i];
    validate_card_for_deck(cid, deck, is_expansion(), "set_river_cards");
    arr[i] = static_cast<std::int8_t>(cid);
  }
}

void CastleComboState::set_discard_cards(DeckType deck, const std::vector<int>& cards) {
  if (static_cast<int>(cards.size()) > kMaxDeckSize) {
    throw std::invalid_argument("CastleComboState::set_discard_cards: exceeds 45 cards");
  }
  auto& arr = (deck == DeckType::kCastle) ? castle_discard : village_discard;
  int& len = (deck == DeckType::kCastle) ? castle_discard_len : village_discard_len;
  arr.fill(kEmptyCard);
  len = static_cast<int>(cards.size());
  for (int i = 0; i < len; ++i) {
    const int cid = cards[static_cast<std::size_t>(i)];
    validate_card_for_deck(cid, deck, is_expansion(), "set_discard_cards");
    arr[static_cast<std::size_t>(i)] = static_cast<std::int8_t>(cid);
  }
}

void CastleComboState::set_player_tableau_from_world_coords(
    int player, const std::vector<WorldCardInit>& cards) {
  if (player < 0 || player >= num_players_) {
    throw std::out_of_range("CastleComboState::set_player_tableau_from_world_coords: bad seat");
  }
  if (static_cast<int>(cards.size()) > kGridCells) {
    throw std::invalid_argument("CastleComboState::set_player_tableau_from_world_coords: >9 cards");
  }
  const auto pu = static_cast<std::size_t>(player);
  grid_state[pu].fill(static_cast<std::int8_t>(CellState::kCellEmpty));
  grid_card[pu].fill(kEmptyCard);
  grid_purse_gold[pu].fill(0);
  grid_lock_key[pu].fill(0);
  grid_order[pu].fill(-1);
  tableau_count[pu] = 0;
  grid_h[pu] = 0;
  grid_w[pu] = 0;
  origin_x_[pu] = 0;
  origin_y_[pu] = 0;
  if (cards.empty()) return;

  int min_x = cards[0].x;
  int max_x = cards[0].x;
  int min_y = cards[0].y;
  int max_y = cards[0].y;
  for (const auto& c : cards) {
    min_x = std::min(min_x, c.x);
    max_x = std::max(max_x, c.x);
    min_y = std::min(min_y, c.y);
    max_y = std::max(max_y, c.y);
  }
  if (max_x - min_x >= kGridCols || max_y - min_y >= kGridRows) {
    throw std::invalid_argument("CastleComboState::set_player_tableau_from_world_coords: >3x3 span");
  }

  origin_x_[pu] = static_cast<std::int8_t>(min_x);
  origin_y_[pu] = static_cast<std::int8_t>(min_y);
  grid_w[pu] = static_cast<std::int8_t>(max_x - min_x + 1);
  grid_h[pu] = static_cast<std::int8_t>(max_y - min_y + 1);

  for (std::size_t idx = 0; idx < cards.size(); ++idx) {
    const auto& item = cards[idx];
    const int r = item.y - min_y;
    const int col = item.x - min_x;
    const auto cell = static_cast<std::size_t>(r * kGridCols + col);
    if (grid_state[pu][cell] != static_cast<std::int8_t>(CellState::kCellEmpty)) {
      throw std::invalid_argument("CastleComboState::set_player_tableau_from_world_coords: duplicate cell");
    }
    if (item.state == CellState::kCellFaceUp) {
      (void)card_def(item.card_id);
      grid_card[pu][cell] = static_cast<std::int8_t>(item.card_id);
    } else if (item.state == CellState::kCellFaceDown) {
      if (item.card_id >= 0) {
        (void)card_def(item.card_id);
        record_face_down_card(item.card_id);
      }
      grid_card[pu][cell] = face_down_sentinel_for_card(item.card_id);
    } else {
      continue;
    }
    grid_state[pu][cell] = static_cast<std::int8_t>(item.state);
    grid_purse_gold[pu][cell] = static_cast<std::int8_t>(item.purse_gold);
    grid_lock_key[pu][cell] = static_cast<std::int8_t>(item.lock_key);
    grid_order[pu][cell] = static_cast<std::int8_t>(item.order >= 0 ? item.order : static_cast<int>(idx));
    ++tableau_count[pu];
  }
}

bool CastleComboState::is_pos_slot_legal(int player, int pos_slot) const noexcept {
  if (player < 0 || player >= num_players_ || pos_slot < 0 || pos_slot >= kNumPosSlots) {
    return false;
  }
  const auto pu = static_cast<std::size_t>(player);
  const int cnt = tableau_count[pu];
  if (cnt >= kGridCells) return false;
  if (cnt == 0) return pos_slot == 0;

  const int h = grid_h[pu];
  const int w = grid_w[pu];
  const auto& gs = grid_state[pu];
  constexpr std::int8_t kEmpty = static_cast<std::int8_t>(CellState::kCellEmpty);

  if (pos_slot < kGridCells) {
    const int dr = pos_slot / kGridCols;
    const int dc = pos_slot % kGridCols;
    if (dr > h || dc > w) return false;
    if (gs[static_cast<std::size_t>(pos_slot)] != kEmpty) return false;
    const bool adj_up = (dr > 0) && (gs[static_cast<std::size_t>((dr - 1) * kGridCols + dc)] != kEmpty);
    const bool adj_dn = (dr + 1 < kGridRows) && (gs[static_cast<std::size_t>((dr + 1) * kGridCols + dc)] != kEmpty);
    const bool adj_lt = (dc > 0) && (gs[static_cast<std::size_t>(dr * kGridCols + (dc - 1))] != kEmpty);
    const bool adj_rt = (dc + 1 < kGridCols) && (gs[static_cast<std::size_t>(dr * kGridCols + (dc + 1))] != kEmpty);
    return adj_up || adj_dn || adj_lt || adj_rt;
  }
  if (pos_slot < kPosPushLeftBase) {
    const int dc = pos_slot - kPosPushTopBase;
    return h < kGridRows && dc < w && gs[static_cast<std::size_t>(dc)] != kEmpty;
  }
  const int dr = pos_slot - kPosPushLeftBase;
  return w < kGridCols && dr < h && gs[static_cast<std::size_t>(dr * kGridCols)] != kEmpty;
}

std::pair<int, int> CastleComboState::pos_slot_to_world_coord(int player,
                                                              int pos_slot) const {
  if (player < 0 || player >= num_players_ || pos_slot < 0 || pos_slot >= kNumPosSlots) {
    throw std::out_of_range("CastleComboState::pos_slot_to_world_coord: out of range");
  }
  const int ox = origin_x(player);
  const int oy = origin_y(player);
  if (pos_slot < kGridCells) {
    return {ox + (pos_slot % kGridCols), oy + (pos_slot / kGridCols)};
  }
  if (pos_slot < kPosPushLeftBase) {
    return {ox + (pos_slot - kPosPushTopBase), oy - 1};
  }
  return {ox - 1, oy + (pos_slot - kPosPushLeftBase)};
}

int CastleComboState::world_coord_to_pos_slot(int player, int x_ext, int y_ext) const noexcept {
  if (player < 0 || player >= num_players_) return -1;
  const int dc = x_ext - origin_x(player);
  const int dr = y_ext - origin_y(player);
  if (dr >= 0 && dr < kGridRows && dc >= 0 && dc < kGridCols) {
    return dr * kGridCols + dc;
  }
  if (dr == -1 && dc >= 0 && dc < kGridCols) {
    return kPosPushTopBase + dc;
  }
  if (dc == -1 && dr >= 0 && dr < kGridRows) {
    return kPosPushLeftBase + dr;
  }
  return -1;
}

int CastleComboState::place_card_on_grid(int player, int pos_slot,
                                         int card_id, CellState state) {
  if (!is_pos_slot_legal(player, pos_slot)) {
    throw std::invalid_argument("CastleComboState::place_card_on_grid: illegal pos_slot " +
                                std::to_string(pos_slot));
  }
  if (state == CellState::kCellEmpty) {
    throw std::invalid_argument("CastleComboState::place_card_on_grid: state cannot be empty");
  }
  if (state == CellState::kCellFaceUp || card_id >= 0) {
    (void)card_def(card_id);
  }

  const auto pu = static_cast<std::size_t>(player);
  int target_cell = 0;

  if (pos_slot < kGridCells) {
    const int dr = pos_slot / kGridCols;
    const int dc = pos_slot % kGridCols;
    target_cell = pos_slot;
    grid_h[pu] = static_cast<std::int8_t>(std::max<int>(grid_h[pu], dr + 1));
    grid_w[pu] = static_cast<std::int8_t>(std::max<int>(grid_w[pu], dc + 1));
  } else if (pos_slot < kPosPushLeftBase) {
    const int dc = pos_slot - kPosPushTopBase;
    for (int r = kGridRows - 1; r >= 1; --r) {
      for (int c = 0; c < kGridCols; ++c) {
        const auto dst = static_cast<std::size_t>(r * kGridCols + c);
        const auto src = static_cast<std::size_t>((r - 1) * kGridCols + c);
        grid_state[pu][dst] = grid_state[pu][src];
        grid_card[pu][dst] = grid_card[pu][src];
        grid_purse_gold[pu][dst] = grid_purse_gold[pu][src];
        grid_lock_key[pu][dst] = grid_lock_key[pu][src];
        grid_order[pu][dst] = grid_order[pu][src];
      }
    }
    for (int c = 0; c < kGridCols; ++c) {
      const auto cu = static_cast<std::size_t>(c);
      grid_state[pu][cu] = static_cast<std::int8_t>(CellState::kCellEmpty);
      grid_card[pu][cu] = kEmptyCard;
      grid_purse_gold[pu][cu] = 0;
      grid_lock_key[pu][cu] = 0;
      grid_order[pu][cu] = -1;
    }
    target_cell = dc;
    ++grid_h[pu];
    --origin_y_[pu];
  } else {
    const int dr = pos_slot - kPosPushLeftBase;
    for (int r = 0; r < kGridRows; ++r) {
      for (int c = kGridCols - 1; c >= 1; --c) {
        const auto dst = static_cast<std::size_t>(r * kGridCols + c);
        const auto src = static_cast<std::size_t>(r * kGridCols + (c - 1));
        grid_state[pu][dst] = grid_state[pu][src];
        grid_card[pu][dst] = grid_card[pu][src];
        grid_purse_gold[pu][dst] = grid_purse_gold[pu][src];
        grid_lock_key[pu][dst] = grid_lock_key[pu][src];
        grid_order[pu][dst] = grid_order[pu][src];
      }
      const auto col0 = static_cast<std::size_t>(r * kGridCols);
      grid_state[pu][col0] = static_cast<std::int8_t>(CellState::kCellEmpty);
      grid_card[pu][col0] = kEmptyCard;
      grid_purse_gold[pu][col0] = 0;
      grid_lock_key[pu][col0] = 0;
      grid_order[pu][col0] = -1;
    }
    target_cell = dr * kGridCols;
    ++grid_w[pu];
    --origin_x_[pu];
  }

  const auto tcu = static_cast<std::size_t>(target_cell);
  grid_state[pu][tcu] = static_cast<std::int8_t>(state);
  if (state == CellState::kCellFaceDown) {
    if (card_id >= 0) {
      record_face_down_card(card_id);
    }
    grid_card[pu][tcu] = face_down_sentinel_for_card(card_id);
  } else {
    grid_card[pu][tcu] = static_cast<std::int8_t>(card_id);
  }
  grid_purse_gold[pu][tcu] = 0;
  grid_lock_key[pu][tcu] = 0;
  grid_order[pu][tcu] = tableau_count[pu];
  ++tableau_count[pu];
  return target_cell;
}

int CastleComboState::recruitment_discount(int player, DeckType deck) const {
  if (player < 0 || player >= num_players_) {
    throw std::out_of_range("CastleComboState::recruitment_discount: bad player");
  }
  int disc = 0;
  for (int cell = 0; cell < kGridCells; ++cell) {
    const int cid = face_up_card(player, cell);
    if (cid >= 0) {
      const CardDef& def = card_def(cid);
      disc += (deck == DeckType::kCastle) ? def.discount_castle : def.discount_village;
    }
  }
  return disc;
}

int CastleComboState::discounted_cost(int player, int card_id) const {
  const CardDef& def = card_def(card_id);
  return std::max(0, static_cast<int>(def.cost) - recruitment_discount(player, def.deck));
}

int CastleComboState::river_card(DeckType deck, int slot) const {
  const int len = river_len(deck);
  if (slot < 0 || slot >= len) {
    throw std::out_of_range("CastleComboState::river_card: slot out of range");
  }
  const auto& arr = (deck == DeckType::kCastle) ? castle_river : village_river;
  return arr[static_cast<std::size_t>(slot)];
}

int CastleComboState::remove_river_slot(DeckType deck, int slot) {
  auto& arr = (deck == DeckType::kCastle) ? castle_river : village_river;
  int& len = (deck == DeckType::kCastle) ? castle_river_len : village_river_len;
  if (slot < 0 || slot >= len) {
    throw std::out_of_range("CastleComboState::remove_river_slot: slot out of range");
  }
  const int cid = arr[static_cast<std::size_t>(slot)];
  for (int i = slot; i + 1 < len; ++i) {
    arr[static_cast<std::size_t>(i)] = arr[static_cast<std::size_t>(i + 1)];
  }
  --len;
  arr[static_cast<std::size_t>(len)] = kEmptyCard;
  return cid;
}

void CastleComboState::push_discard(DeckType deck, int card_id) {
  validate_card_for_deck(card_id, deck, is_expansion(), "push_discard");
  auto& arr = (deck == DeckType::kCastle) ? castle_discard : village_discard;
  int& len = (deck == DeckType::kCastle) ? castle_discard_len : village_discard_len;
  if (len >= kMaxDeckSize) {
    throw std::runtime_error("CastleComboState::push_discard: discard pile overflow");
  }
  arr[static_cast<std::size_t>(len++)] = static_cast<std::int8_t>(card_id);
}

int CastleComboState::discard_entire_river(DeckType deck) {
  auto& r_arr = (deck == DeckType::kCastle) ? castle_river : village_river;
  int& r_len = (deck == DeckType::kCastle) ? castle_river_len : village_river_len;
  const int count = r_len;
  for (int i = 0; i < count; ++i) {
    push_discard(deck, r_arr[static_cast<std::size_t>(i)]);
    r_arr[static_cast<std::size_t>(i)] = kEmptyCard;
  }
  r_len = 0;
  return count;
}

int CastleComboState::draw_from_deck(DeckType deck) {
  auto& arr = (deck == DeckType::kCastle) ? castle_deck : village_deck;
  int& len = (deck == DeckType::kCastle) ? castle_deck_len : village_deck_len;
  if (len <= 0) {
    throw std::runtime_error("CastleComboState::draw_from_deck: deck is empty");
  }
  const int cid = arr[0];
  if (cid < 0) {
    throw std::runtime_error(
        "CastleComboState::draw_from_deck: attempted to draw masked/placeholder card");
  }
  for (int i = 0; i + 1 < len; ++i) {
    arr[static_cast<std::size_t>(i)] = arr[static_cast<std::size_t>(i + 1)];
  }
  --len;
  arr[static_cast<std::size_t>(len)] = kEmptyCard;
  return cid;
}

void CastleComboState::reshuffle_discard_into_deck(DeckType deck,
                                                   std::mt19937_64* rng) {
  auto& d_arr = (deck == DeckType::kCastle) ? castle_deck : village_deck;
  int& d_len = (deck == DeckType::kCastle) ? castle_deck_len : village_deck_len;
  auto& disc_arr = (deck == DeckType::kCastle) ? castle_discard : village_discard;
  int& disc_len = (deck == DeckType::kCastle) ? castle_discard_len : village_discard_len;

  if (d_len != 0) {
    throw std::logic_error(
        "CastleComboState::reshuffle_discard_into_deck: deck is not empty");
  }
  if (disc_len <= 0) return;

  auto& queue = injected_reshuffles_[static_cast<std::size_t>(deck)];
  if (!queue.empty()) {
    const std::vector<int> injected = std::move(queue.front());
    queue.erase(queue.begin());
    if (static_cast<int>(injected.size()) != disc_len) {
      throw std::invalid_argument(
          "CastleComboState::reshuffle_discard_into_deck: injected size mismatch");
    }
    std::array<int, kNumTotalCards> counts{};
    for (int i = 0; i < disc_len; ++i) {
      ++counts[static_cast<std::size_t>(disc_arr[static_cast<std::size_t>(i)])];
    }
    for (int cid : injected) {
      if (cid < 0 || cid >= kNumTotalCards ||
          --counts[static_cast<std::size_t>(cid)] < 0) {
        throw std::invalid_argument(
            "CastleComboState::reshuffle_discard_into_deck: injected multiset mismatch");
      }
    }
    d_arr.fill(kEmptyCard);
    for (int i = 0; i < disc_len; ++i) {
      d_arr[static_cast<std::size_t>(i)] =
          static_cast<std::int8_t>(injected[static_cast<std::size_t>(i)]);
    }
    d_len = disc_len;
    disc_arr.fill(kEmptyCard);
    disc_len = 0;
    return;
  }

  if (rng == nullptr) {
    throw std::runtime_error(
        "CastleComboState::reshuffle_discard_into_deck: null rng without injected deck");
  }

  d_arr.fill(kEmptyCard);
  for (int i = 0; i < disc_len; ++i) {
    d_arr[static_cast<std::size_t>(i)] = disc_arr[static_cast<std::size_t>(i)];
  }
  fisher_yates_shuffle(d_arr, disc_len, *rng);
  d_len = disc_len;
  disc_arr.fill(kEmptyCard);
  disc_len = 0;
}

void CastleComboState::refill_river(DeckType deck, std::mt19937_64* rng) {
  auto& r_arr = (deck == DeckType::kCastle) ? castle_river : village_river;
  int& r_len = (deck == DeckType::kCastle) ? castle_river_len : village_river_len;
  auto& d_arr = (deck == DeckType::kCastle) ? castle_deck : village_deck;
  int& d_len = (deck == DeckType::kCastle) ? castle_deck_len : village_deck_len;
  auto& disc_arr = (deck == DeckType::kCastle) ? castle_discard : village_discard;
  int& disc_len = (deck == DeckType::kCastle) ? castle_discard_len : village_discard_len;

  if (r_len >= kRiverSize) return;

  // Official Empty Location Rule: if total cards across river + deck + discard < 3,
  // remove all remaining cards of this location from the game and move Messenger.
  if (r_len + d_len + disc_len < kRiverSize) {
    r_arr.fill(kEmptyCard);
    r_len = 0;
    d_arr.fill(kEmptyCard);
    d_len = 0;
    disc_arr.fill(kEmptyCard);
    disc_len = 0;
    messenger = opposite_deck(deck);
    return;
  }

  while (r_len < kRiverSize) {
    if (d_len == 0) {
      if (rng == nullptr && !has_injected_reshuffle(deck)) {
        break;
      }
      reshuffle_discard_into_deck(deck, rng);
    }
    if (d_arr[0] < 0) {
      // Deterministic path on a perspective-masked state: suppress hidden draw.
      break;
    }
    r_arr[static_cast<std::size_t>(r_len++)] =
        static_cast<std::int8_t>(draw_from_deck(deck));
  }
}

void CastleComboState::randomize_unseen(int /*observer*/, std::mt19937_64& rng) {
  std::array<bool, kNumTotalCards> seen{};
  auto mark_seen = [&](int cid) {
    if (cid >= 0 && cid < kNumTotalCards) {
      seen[static_cast<std::size_t>(cid)] = true;
    }
  };

  for (int i = 0; i < castle_river_len; ++i) {
    mark_seen(castle_river[static_cast<std::size_t>(i)]);
  }
  for (int i = 0; i < village_river_len; ++i) {
    mark_seen(village_river[static_cast<std::size_t>(i)]);
  }
  for (int i = 0; i < castle_discard_len; ++i) {
    mark_seen(castle_discard[static_cast<std::size_t>(i)]);
  }
  for (int i = 0; i < village_discard_len; ++i) {
    mark_seen(village_discard[static_cast<std::size_t>(i)]);
  }
  for (int p = 0; p < num_players_; ++p) {
    const auto pu = static_cast<std::size_t>(p);
    for (int cell = 0; cell < kGridCells; ++cell) {
      const auto cu = static_cast<std::size_t>(cell);
      if (grid_state[pu][cu] != static_cast<std::int8_t>(CellState::kCellEmpty)) {
        mark_seen(grid_card[pu][cu]);
      }
    }
  }
  const int blen = std::clamp(known_buried_len, 0, kMaxFaceDownCards);
  for (int i = 0; i < blen; ++i) {
    mark_seen(known_buried_cards[static_cast<std::size_t>(i)]);
  }

  std::vector<int> unseen_castle;
  std::vector<int> unseen_village;
  unseen_castle.reserve(kMaxDeckSize);
  unseen_village.reserve(kMaxDeckSize);

  for (int cid = kBaseCastleFirst; cid <= kBaseCastleLast; ++cid) {
    if (!seen[static_cast<std::size_t>(cid)]) unseen_castle.push_back(cid);
  }
  for (int cid = kBaseVillageFirst; cid <= kBaseVillageLast; ++cid) {
    if (!seen[static_cast<std::size_t>(cid)]) unseen_village.push_back(cid);
  }
  if (is_expansion()) {
    for (int cid = kExpCastleFirst; cid <= kExpCastleLast; ++cid) {
      if (!seen[static_cast<std::size_t>(cid)]) unseen_castle.push_back(cid);
    }
    for (int cid = kExpVillageFirst; cid <= kExpVillageLast; ++cid) {
      if (!seen[static_cast<std::size_t>(cid)]) unseen_village.push_back(cid);
    }
  }

  if (static_cast<int>(unseen_castle.size()) < castle_deck_len ||
      static_cast<int>(unseen_village.size()) < village_deck_len) {
    throw std::runtime_error(
        "CastleComboState::randomize_unseen: unseen card pool (" +
        std::to_string(unseen_castle.size()) + "C, " +
        std::to_string(unseen_village.size()) + "V) smaller than public deck lengths (" +
        std::to_string(castle_deck_len) + "C, " +
        std::to_string(village_deck_len) + "V)");
  }

  fisher_yates_shuffle(unseen_castle, static_cast<int>(unseen_castle.size()), rng);
  fisher_yates_shuffle(unseen_village, static_cast<int>(unseen_village.size()), rng);

  castle_deck.fill(kEmptyCard);
  for (int i = 0; i < castle_deck_len; ++i) {
    castle_deck[static_cast<std::size_t>(i)] =
        static_cast<std::int8_t>(unseen_castle[static_cast<std::size_t>(i)]);
  }

  village_deck.fill(kEmptyCard);
  for (int i = 0; i < village_deck_len; ++i) {
    village_deck[static_cast<std::size_t>(i)] =
        static_cast<std::int8_t>(unseen_village[static_cast<std::size_t>(i)]);
  }
}

void CastleComboState::randomize_unseen(int observer, std::uint64_t seed) {
  std::mt19937_64 rng(seed);
  randomize_unseen(observer, rng);
}

std::vector<int> CastleComboState::first_place() const {
  if (!terminal_) return {};
  int best_vp = final_vp[0];
  int best_gold = leftover_gold[0];
  for (int p = 1; p < num_players_; ++p) {
    const auto pu = static_cast<std::size_t>(p);
    if (final_vp[pu] > best_vp ||
        (final_vp[pu] == best_vp && leftover_gold[pu] > best_gold)) {
      best_vp = final_vp[pu];
      best_gold = leftover_gold[pu];
    }
  }
  std::vector<int> out;
  for (int p = 0; p < num_players_; ++p) {
    const auto pu = static_cast<std::size_t>(p);
    if (final_vp[pu] == best_vp && leftover_gold[pu] == best_gold) {
      out.push_back(p);
    }
  }
  return out;
}

std::vector<int> CastleComboState::winners() const {
  if (!terminal_) return {};
  return first_place();
}

std::vector<int> CastleComboState::losers() const {
  if (!terminal_) return {};
  const std::vector<int> w = first_place();
  if (static_cast<int>(w.size()) == num_players_) return {};
  std::vector<int> out;
  for (int p = 0; p < num_players_; ++p) {
    if (std::find(w.begin(), w.end(), p) == w.end()) {
      out.push_back(p);
    }
  }
  return out;
}

StateHash64 CastleComboState::state_hash() const {
  Hasher h;
  h.add(static_cast<int>(has_expansion));
  h.add(current_player_);
  h.add(game_first_player_);
  h.add(terminal_ ? 1 : 0);
  h.add(winner_);
  h.add(static_cast<int>(phase));
  h.add(static_cast<int>(messenger));
  h.add(static_cast<int>(key_spent_this_turn));
  h.add(static_cast<int>(lock_used_this_turn));
  h.add(static_cast<int>(active_source_card));
  h.add(static_cast<int>(active_cell));
  h.add(static_cast<int>(bought_cell));
  h.add(static_cast<int>(return_step));
  h.add(castle_river_len);
  h.add(village_river_len);
  h.add(castle_deck_len);
  h.add(village_deck_len);
  h.add(castle_discard_len);
  h.add(village_discard_len);
  h.add_pod_array(castle_river.data(), castle_river.size());
  h.add_pod_array(village_river.data(), village_river.size());
  h.add_pod_array(castle_discard.data(), castle_discard.size());
  h.add_pod_array(village_discard.data(), village_discard.size());
  h.add(known_buried_len);
  h.add_pod_array(known_buried_cards.data(), known_buried_cards.size());
  h.add_pod_array(castle_deck.data(), castle_deck.size());
  h.add_pod_array(village_deck.data(), village_deck.size());
  for (int p = 0; p < num_players_; ++p) {
    const auto pu = static_cast<std::size_t>(p);
    h.add(gold[pu]);
    h.add(keys[pu]);
    h.add(static_cast<int>(tableau_count[pu]));
    h.add(static_cast<int>(grid_h[pu]));
    h.add(static_cast<int>(grid_w[pu]));
    h.add(final_vp[pu]);
    h.add(leftover_gold[pu]);
    h.add_pod_array(grid_state[pu].data(), grid_state[pu].size());
    h.add_pod_array(grid_card[pu].data(), grid_card[pu].size());
    h.add_pod_array(grid_purse_gold[pu].data(), grid_purse_gold[pu].size());
    h.add_pod_array(grid_lock_key[pu].data(), grid_lock_key[pu].size());
    h.add_pod_array(grid_order[pu].data(), grid_order[pu].size());
  }
  return h.finalize();
}

void CastleComboState::hash_field_slot(
    Hasher& h, viz::FieldId fid, const std::vector<int>& idx) const {
  switch (fid) {
    case kFidHasExpansion:       h.add(static_cast<int>(has_expansion)); return;
    case kFidCurrentPlayer:      h.add(current_player_); return;
    case kFidGameFirstPlayer:    h.add(game_first_player_); return;
    case kFidTerminal:           h.add(terminal_ ? 1 : 0); return;
    case kFidWinner:             h.add(winner_); return;
    case kFidPhase:              h.add(static_cast<int>(phase)); return;
    case kFidMessenger:          h.add(static_cast<int>(messenger)); return;
    case kFidKeySpentThisTurn:   h.add(static_cast<int>(key_spent_this_turn)); return;
    case kFidLockUsedThisTurn:   h.add(static_cast<int>(lock_used_this_turn)); return;
    case kFidActiveSourceCard:   h.add(static_cast<int>(active_source_card)); return;
    case kFidActiveCell:         h.add(static_cast<int>(active_cell)); return;
    case kFidBoughtCell:         h.add(static_cast<int>(bought_cell)); return;
    case kFidReturnStep:         h.add(static_cast<int>(return_step)); return;
    case kFidCastleRiverLen:     h.add(castle_river_len); return;
    case kFidVillageRiverLen:    h.add(village_river_len); return;
    case kFidCastleDeckLen:      h.add(castle_deck_len); return;
    case kFidVillageDeckLen:     h.add(village_deck_len); return;
    case kFidCastleDiscardLen:   h.add(castle_discard_len); return;
    case kFidVillageDiscardLen:  h.add(village_discard_len); return;
    case kFidCastleRiver:        h.add(static_cast<int>(castle_river[static_cast<std::size_t>(idx[0])])); return;
    case kFidVillageRiver:       h.add(static_cast<int>(village_river[static_cast<std::size_t>(idx[0])])); return;
    case kFidCastleDiscard:      h.add(static_cast<int>(castle_discard[static_cast<std::size_t>(idx[0])])); return;
    case kFidVillageDiscard:     h.add(static_cast<int>(village_discard[static_cast<std::size_t>(idx[0])])); return;
    case kFidGold:               h.add(gold[static_cast<std::size_t>(idx[0])]); return;
    case kFidKeys:               h.add(keys[static_cast<std::size_t>(idx[0])]); return;
    case kFidTableauCount:       h.add(static_cast<int>(tableau_count[static_cast<std::size_t>(idx[0])])); return;
    case kFidGridH:              h.add(static_cast<int>(grid_h[static_cast<std::size_t>(idx[0])])); return;
    case kFidGridW:              h.add(static_cast<int>(grid_w[static_cast<std::size_t>(idx[0])])); return;
    case kFidFinalVp:            h.add(final_vp[static_cast<std::size_t>(idx[0])]); return;
    case kFidLeftoverGold:       h.add(leftover_gold[static_cast<std::size_t>(idx[0])]); return;
    case kFidGridState:          h.add(static_cast<int>(grid_state[static_cast<std::size_t>(idx[0])][static_cast<std::size_t>(idx[1])])); return;
    case kFidGridCard:           h.add(static_cast<int>(grid_card[static_cast<std::size_t>(idx[0])][static_cast<std::size_t>(idx[1])])); return;
    case kFidGridPurseGold:      h.add(static_cast<int>(grid_purse_gold[static_cast<std::size_t>(idx[0])][static_cast<std::size_t>(idx[1])])); return;
    case kFidGridLockKey:        h.add(static_cast<int>(grid_lock_key[static_cast<std::size_t>(idx[0])][static_cast<std::size_t>(idx[1])])); return;
    case kFidGridOrder:          h.add(static_cast<int>(grid_order[static_cast<std::size_t>(idx[0])][static_cast<std::size_t>(idx[1])])); return;
    case kFidKnownBuriedLen:     h.add(known_buried_len); return;
    case kFidKnownBuriedCards:   h.add(static_cast<int>(known_buried_cards[static_cast<std::size_t>(idx[0])])); return;
    case kFidCastleDeck:         h.add(static_cast<int>(castle_deck[static_cast<std::size_t>(idx[0])])); return;
    case kFidVillageDeck:        h.add(static_cast<int>(village_deck[static_cast<std::size_t>(idx[0])])); return;
  }
}

void CastleComboState::hash_field_bulk(
    Hasher& h, viz::FieldId fid, const viz::VizTensor& v, int perspective) const {
  if (!v.is_all_visible_for(perspective)) {
    IGameState::hash_field_bulk(h, fid, v, perspective);
    return;
  }
  const std::uint64_t fid_hi = static_cast<std::uint64_t>(fid) << 32;
  auto hash_1d_i8 = [&](const auto& arr, int len) {
    for (int i = 0; i < len; ++i) {
      h.combine(fid_hi | static_cast<std::uint64_t>(i));
      h.add(static_cast<int>(arr[static_cast<std::size_t>(i)]));
    }
  };
  auto hash_grid_i8 = [&](const auto& mat) {
    std::uint64_t slot_k = 0;
    for (int p = 0; p < num_players_; ++p) {
      const auto pu = static_cast<std::size_t>(p);
      for (int c = 0; c < kGridCells; ++c) {
        h.combine(fid_hi | slot_k++);
        h.add(static_cast<int>(mat[pu][static_cast<std::size_t>(c)]));
      }
    }
  };
  switch (fid) {
    case kFidCastleDiscard:  hash_1d_i8(castle_discard, kMaxDeckSize); return;
    case kFidVillageDiscard: hash_1d_i8(village_discard, kMaxDeckSize); return;
    case kFidGridState:      hash_grid_i8(grid_state); return;
    case kFidGridCard:       hash_grid_i8(grid_card); return;
    case kFidGridPurseGold:  hash_grid_i8(grid_purse_gold); return;
    case kFidGridLockKey:    hash_grid_i8(grid_lock_key); return;
    case kFidGridOrder:      hash_grid_i8(grid_order); return;
    case kFidKnownBuriedCards: hash_1d_i8(known_buried_cards, kMaxFaceDownCards); return;
    default:
      IGameState::hash_field_bulk(h, fid, v, perspective);
      return;
  }
}

void CastleComboState::mask_field_slot(
    viz::FieldId fid, const std::vector<int>& idx) {
  if (idx.empty()) return;
  const auto i = static_cast<std::size_t>(idx[0]);
  if (fid == kFidCastleDeck && i < castle_deck.size()) {
    castle_deck[i] = kPlaceholderInt8;
  } else if (fid == kFidVillageDeck && i < village_deck.size()) {
    village_deck[i] = kPlaceholderInt8;
  }
}

void CastleComboState::mask_field_bulk(
    viz::FieldId fid, const viz::VizTensor& v, int perspective) {
  if (v.is_all_hidden_for(perspective)) {
    if (fid == kFidCastleDeck) {
      castle_deck.fill(kPlaceholderInt8);
      return;
    }
    if (fid == kFidVillageDeck) {
      village_deck.fill(kPlaceholderInt8);
      return;
    }
  }
  IGameState::mask_field_bulk(fid, v, perspective);
}

std::any CastleComboState::read_field_slot(
    viz::FieldId fid, const std::vector<int>& idx) const {
  switch (fid) {
    case kFidHasExpansion:       return std::any(static_cast<int>(has_expansion));
    case kFidCurrentPlayer:      return std::any(current_player_);
    case kFidGameFirstPlayer:    return std::any(game_first_player_);
    case kFidTerminal:           return std::any(terminal_);
    case kFidWinner:             return std::any(winner_);
    case kFidPhase:              return std::any(static_cast<int>(phase));
    case kFidMessenger:          return std::any(static_cast<int>(messenger));
    case kFidKeySpentThisTurn:   return std::any(static_cast<int>(key_spent_this_turn));
    case kFidLockUsedThisTurn:   return std::any(static_cast<int>(lock_used_this_turn));
    case kFidActiveSourceCard:   return std::any(static_cast<int>(active_source_card));
    case kFidActiveCell:         return std::any(static_cast<int>(active_cell));
    case kFidBoughtCell:         return std::any(static_cast<int>(bought_cell));
    case kFidReturnStep:         return std::any(static_cast<int>(return_step));
    case kFidCastleRiverLen:     return std::any(castle_river_len);
    case kFidVillageRiverLen:    return std::any(village_river_len);
    case kFidCastleDeckLen:      return std::any(castle_deck_len);
    case kFidVillageDeckLen:     return std::any(village_deck_len);
    case kFidCastleDiscardLen:   return std::any(castle_discard_len);
    case kFidVillageDiscardLen:  return std::any(village_discard_len);
    case kFidCastleRiver:        return std::any(static_cast<int>(castle_river[static_cast<std::size_t>(idx[0])]));
    case kFidVillageRiver:       return std::any(static_cast<int>(village_river[static_cast<std::size_t>(idx[0])]));
    case kFidCastleDiscard:      return std::any(static_cast<int>(castle_discard[static_cast<std::size_t>(idx[0])]));
    case kFidVillageDiscard:     return std::any(static_cast<int>(village_discard[static_cast<std::size_t>(idx[0])]));
    case kFidGold:               return std::any(gold[static_cast<std::size_t>(idx[0])]);
    case kFidKeys:               return std::any(keys[static_cast<std::size_t>(idx[0])]);
    case kFidTableauCount:       return std::any(static_cast<int>(tableau_count[static_cast<std::size_t>(idx[0])]));
    case kFidGridH:              return std::any(static_cast<int>(grid_h[static_cast<std::size_t>(idx[0])]));
    case kFidGridW:              return std::any(static_cast<int>(grid_w[static_cast<std::size_t>(idx[0])]));
    case kFidFinalVp:            return std::any(final_vp[static_cast<std::size_t>(idx[0])]);
    case kFidLeftoverGold:       return std::any(leftover_gold[static_cast<std::size_t>(idx[0])]);
    case kFidGridState:          return std::any(static_cast<int>(grid_state[static_cast<std::size_t>(idx[0])][static_cast<std::size_t>(idx[1])]));
    case kFidGridCard:           return std::any(static_cast<int>(grid_card[static_cast<std::size_t>(idx[0])][static_cast<std::size_t>(idx[1])]));
    case kFidGridPurseGold:      return std::any(static_cast<int>(grid_purse_gold[static_cast<std::size_t>(idx[0])][static_cast<std::size_t>(idx[1])]));
    case kFidGridLockKey:        return std::any(static_cast<int>(grid_lock_key[static_cast<std::size_t>(idx[0])][static_cast<std::size_t>(idx[1])]));
    case kFidGridOrder:          return std::any(static_cast<int>(grid_order[static_cast<std::size_t>(idx[0])][static_cast<std::size_t>(idx[1])]));
    case kFidKnownBuriedLen:     return std::any(known_buried_len);
    case kFidKnownBuriedCards:   return std::any(static_cast<int>(known_buried_cards[static_cast<std::size_t>(idx[0])]));
    case kFidCastleDeck:         return std::any(static_cast<int>(castle_deck[static_cast<std::size_t>(idx[0])]));
    case kFidVillageDeck:        return std::any(static_cast<int>(village_deck[static_cast<std::size_t>(idx[0])]));
  }
  return {};
}

void CastleComboState::write_field_slot(
    viz::FieldId fid, const std::vector<int>& idx, const std::any& value) {
  auto as_int = [&]() -> int {
    if (value.type() == typeid(int)) return std::any_cast<int>(value);
    if (value.type() == typeid(bool)) return std::any_cast<bool>(value) ? 1 : 0;
    if (value.type() == typeid(std::int8_t)) return std::any_cast<std::int8_t>(value);
    throw std::invalid_argument("CastleComboState::write_field_slot: expected int/bool");
  };
  auto as_bool = [&]() -> bool {
    if (value.type() == typeid(bool)) return std::any_cast<bool>(value);
    if (value.type() == typeid(int)) return std::any_cast<int>(value) != 0;
    throw std::invalid_argument("CastleComboState::write_field_slot: expected bool/int");
  };
  switch (fid) {
    case kFidHasExpansion:       has_expansion = static_cast<std::int8_t>(as_int() != 0 ? 1 : 0); return;
    case kFidCurrentPlayer:      current_player_ = as_int(); return;
    case kFidGameFirstPlayer:    game_first_player_ = as_int(); return;
    case kFidTerminal:           terminal_ = as_bool(); return;
    case kFidWinner:             winner_ = as_int(); return;
    case kFidPhase:              phase = static_cast<Phase>(as_int()); return;
    case kFidMessenger:          messenger = static_cast<DeckType>(as_int()); return;
    case kFidKeySpentThisTurn:   key_spent_this_turn = static_cast<std::int8_t>(as_int()); return;
    case kFidLockUsedThisTurn:   lock_used_this_turn = static_cast<std::int8_t>(as_int()); return;
    case kFidActiveSourceCard:   active_source_card = static_cast<std::int8_t>(as_int()); return;
    case kFidActiveCell:         active_cell = static_cast<std::int8_t>(as_int()); return;
    case kFidBoughtCell:         bought_cell = static_cast<std::int8_t>(as_int()); return;
    case kFidReturnStep:         return_step = static_cast<ReturnStep>(as_int()); return;
    case kFidCastleRiverLen:     castle_river_len = as_int(); return;
    case kFidVillageRiverLen:    village_river_len = as_int(); return;
    case kFidCastleDeckLen:      castle_deck_len = as_int(); return;
    case kFidVillageDeckLen:     village_deck_len = as_int(); return;
    case kFidCastleDiscardLen:   castle_discard_len = as_int(); return;
    case kFidVillageDiscardLen:  village_discard_len = as_int(); return;
    case kFidCastleRiver:        castle_river[static_cast<std::size_t>(idx[0])] = static_cast<std::int8_t>(as_int()); return;
    case kFidVillageRiver:       village_river[static_cast<std::size_t>(idx[0])] = static_cast<std::int8_t>(as_int()); return;
    case kFidCastleDiscard:      castle_discard[static_cast<std::size_t>(idx[0])] = static_cast<std::int8_t>(as_int()); return;
    case kFidVillageDiscard:     village_discard[static_cast<std::size_t>(idx[0])] = static_cast<std::int8_t>(as_int()); return;
    case kFidGold:               gold[static_cast<std::size_t>(idx[0])] = as_int(); return;
    case kFidKeys:               keys[static_cast<std::size_t>(idx[0])] = as_int(); return;
    case kFidTableauCount:       tableau_count[static_cast<std::size_t>(idx[0])] = static_cast<std::int8_t>(as_int()); return;
    case kFidGridH:              grid_h[static_cast<std::size_t>(idx[0])] = static_cast<std::int8_t>(as_int()); return;
    case kFidGridW:              grid_w[static_cast<std::size_t>(idx[0])] = static_cast<std::int8_t>(as_int()); return;
    case kFidFinalVp:            final_vp[static_cast<std::size_t>(idx[0])] = as_int(); return;
    case kFidLeftoverGold:       leftover_gold[static_cast<std::size_t>(idx[0])] = as_int(); return;
    case kFidGridState:          grid_state[static_cast<std::size_t>(idx[0])][static_cast<std::size_t>(idx[1])] = static_cast<std::int8_t>(as_int()); return;
    case kFidGridCard:           grid_card[static_cast<std::size_t>(idx[0])][static_cast<std::size_t>(idx[1])] = static_cast<std::int8_t>(as_int()); return;
    case kFidGridPurseGold:      grid_purse_gold[static_cast<std::size_t>(idx[0])][static_cast<std::size_t>(idx[1])] = static_cast<std::int8_t>(as_int()); return;
    case kFidGridLockKey:        grid_lock_key[static_cast<std::size_t>(idx[0])][static_cast<std::size_t>(idx[1])] = static_cast<std::int8_t>(as_int()); return;
    case kFidGridOrder:          grid_order[static_cast<std::size_t>(idx[0])][static_cast<std::size_t>(idx[1])] = static_cast<std::int8_t>(as_int()); return;
    case kFidKnownBuriedLen:     known_buried_len = as_int(); return;
    case kFidKnownBuriedCards:   known_buried_cards[static_cast<std::size_t>(idx[0])] = static_cast<std::int8_t>(as_int()); return;
    case kFidCastleDeck:         castle_deck[static_cast<std::size_t>(idx[0])] = static_cast<std::int8_t>(as_int()); return;
    case kFidVillageDeck:        village_deck[static_cast<std::size_t>(idx[0])] = static_cast<std::int8_t>(as_int()); return;
  }
}

void CastleComboBeliefTracker::init(IGameState& /*state*/, int /*perspective*/,
                                    const AnyMap& /*payload*/) {}

void CastleComboBeliefTracker::observe_public_event(
    int /*actor*/, ActionId /*action*/,
    const std::vector<PublicEvent>& /*events*/) {}

void CastleComboBeliefTracker::randomize_unseen(IGameState& state, int observer,
                                                std::mt19937_64& rng) const {
  checked_cast<CastleComboState>(state).randomize_unseen(observer, rng);
}

std::unique_ptr<IBeliefTracker> CastleComboBeliefTracker::clone() const {
  return std::make_unique<CastleComboBeliefTracker>(*this);
}

AnyMap CastleComboBeliefTracker::serialize() const {
  return {};
}

}  // namespace board_ai::castlecombo
