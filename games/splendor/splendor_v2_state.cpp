#include "splendor_v2_state.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>

#include "splendor_v2_rules.h"
#include "../../engine/core/masked_state.h"
#include "../../engine/core/schema_hash.h"
#include "../../engine/core/viz_runtime.h"
#include "../../engine/core/viz_walker.h"

namespace board_ai::splendor_v2 {

namespace {

template <typename T>
T take_random_from_vector(std::vector<T>& deck, std::mt19937_64& rng) {
  if (deck.empty()) return T{};
  const size_t idx = static_cast<size_t>(rng() % deck.size());
  const T picked = deck[idx];
  if (idx + 1 < deck.size()) {
    deck[idx] = deck.back();
  }
  deck.pop_back();
  return picked;
}

}  // namespace

const std::array<std::array<int, 2>, kReturn2CombosCount>& return_two_combos() {
  static const auto combos = []() {
    std::array<std::array<int, 2>, kReturn2CombosCount> arr{};
    int idx = 0;
    for (int a = 0; a < kTokenTypes; ++a) {
      for (int b = a; b < kTokenTypes; ++b) {
        arr[static_cast<size_t>(idx++)] = {{a, b}};
      }
    }
    return arr;
  }();
  return combos;
}

const std::array<std::array<int, 3>, kReturn3CombosCount>& return_three_combos() {
  static const auto combos = []() {
    std::array<std::array<int, 3>, kReturn3CombosCount> arr{};
    int idx = 0;
    for (int a = 0; a < kTokenTypes; ++a) {
      for (int b = a; b < kTokenTypes; ++b) {
        for (int c = b; c < kTokenTypes; ++c) {
          arr[static_cast<size_t>(idx++)] = {{a, b, c}};
        }
      }
    }
    return arr;
  }();
  return combos;
}

template <int NPlayers>
SplendorV2PersistentState<NPlayers>::SplendorV2PersistentState(
    std::shared_ptr<const SplendorV2PersistentNode<NPlayers>> node)
    : node_(std::move(node)) {}

template <int NPlayers>
SplendorV2PersistentState<NPlayers> SplendorV2PersistentState<NPlayers>::root_from_state(
    std::mt19937_64& rng, bool team_2v2) {
  using Cfg = SplendorV2Config<NPlayers>;
  auto data = std::make_shared<SplendorV2Data<NPlayers>>();
  data->current_player = 0;
  data->first_player = 0;
  data->plies = 0;
  data->final_round_remaining = -1;
  data->stage = static_cast<std::int8_t>(SplendorV2TurnStage::kNormal);
  data->pending_returns = 0;
  data->pending_noble_slots.fill(-1);
  data->pending_nobles_size = 0;
  data->pending_buy_source = -1;
  data->pending_buy_cid = -1;
  data->winner = -1;
  data->terminal = false;
  data->shared_victory = false;
  data->team_2v2 = (NPlayers == 4) && team_2v2;
  data->scores = {};
  for (int c = 0; c < kColorCount; ++c) {
    data->bank[static_cast<size_t>(c)] = static_cast<std::int8_t>(Cfg::kGemCount);
  }
  data->bank[5] = static_cast<std::int8_t>(Cfg::kGoldCount);
  for (int p = 0; p < Cfg::kPlayers; ++p) {
    data->player_gems[p].fill(0);
    data->player_bonuses[p].fill(0);
    data->player_points[p] = 0;
    data->player_cards_count[p] = 0;
    data->player_nobles_count[p] = 0;
    data->reserved[p] = {{-1, -1, -1}};
    data->reserved_visible[p] = {{0, 0, 0}};
    data->reserved_tier[p] = {{-1, -1, -1}};
    data->reserved_size[p] = 0;
  }
  for (int t = 0; t < 3; ++t) {
    data->tableau[t] = {{-1, -1, -1, -1}};
    data->tableau_size[t] = 0;
  }

  const auto& cards = splendor_card_pool();
  for (int id = 0; id < static_cast<int>(cards.size()); ++id) {
    const int tier = static_cast<int>(cards[static_cast<size_t>(id)].tier);
    if (tier >= 1 && tier <= 3) {
      data->decks[static_cast<size_t>(tier - 1)].push_back(static_cast<std::int16_t>(id));
    }
  }
  for (int t = 0; t < 3; ++t) {
    auto& deck = data->decks[static_cast<size_t>(t)];
    for (int k = 0; k < 4 && !deck.empty(); ++k) {
      data->tableau[static_cast<size_t>(t)][static_cast<size_t>(k)] =
          take_random_from_vector(deck, rng);
      data->tableau_size[static_cast<size_t>(t)] += 1;
    }
    data->deck_sizes[static_cast<size_t>(t)] =
        static_cast<std::int16_t>(deck.size());
  }

  std::vector<int> noble_ids(12);
  for (int i = 0; i < 12; ++i) noble_ids[static_cast<size_t>(i)] = i;
  data->nobles_size = static_cast<std::int8_t>(Cfg::kNobleCount);
  data->nobles.fill(-1);
  for (int i = 0; i < Cfg::kNobleCount; ++i) {
    data->nobles[static_cast<size_t>(i)] = static_cast<std::int16_t>(
        take_random_from_vector(noble_ids, rng));
  }

  auto node = std::make_shared<SplendorV2PersistentNode<NPlayers>>();
  node->action_from_parent = -1;
  node->materialized = std::move(data);
  return SplendorV2PersistentState<NPlayers>(std::move(node));
}

template <int NPlayers>
const SplendorV2Data<NPlayers>& SplendorV2PersistentState<NPlayers>::data() const {
  if (!node_ || !node_->materialized) {
    throw std::runtime_error("SplendorV2PersistentState is not initialized");
  }
  return *node_->materialized;
}

template <int NPlayers>
SplendorV2PersistentState<NPlayers> SplendorV2PersistentState<NPlayers>::advance(
    ActionId action, std::mt19937_64& rng) const {
  const SplendorV2Data<NPlayers>& parent_data = data();
  auto child = std::make_shared<SplendorV2Data<NPlayers>>(
      SplendorV2Rules<NPlayers>::apply_action_copy(parent_data, action, rng));
  auto node = std::make_shared<SplendorV2PersistentNode<NPlayers>>();
  node->parent = node_;
  node->action_from_parent = action;
  node->materialized = std::move(child);
  return SplendorV2PersistentState<NPlayers>(std::move(node));
}

template <int NPlayers>
StateHash64 SplendorV2PersistentState<NPlayers>::state_hash() const {
  using Cfg = SplendorV2Config<NPlayers>;
  const SplendorV2Data<NPlayers>& d = data();
  std::size_t h = 0;
  hash_combine(h, static_cast<std::size_t>(d.current_player + 3));
  hash_combine(h, static_cast<std::size_t>(d.first_player + 5));
  hash_combine(h, static_cast<std::size_t>(d.plies + 17));
  hash_combine(h, static_cast<std::size_t>(d.final_round_remaining + 9));
  hash_combine(h, static_cast<std::size_t>(d.stage + 21));
  hash_combine(h, static_cast<std::size_t>(d.pending_returns + 25));
  hash_combine(h, static_cast<std::size_t>(d.pending_nobles_size + 27));
  hash_combine(h, static_cast<std::size_t>(d.pending_buy_source + 79));
  hash_combine(h, static_cast<std::size_t>(d.pending_buy_cid + 83));
  for (auto slot : d.pending_noble_slots) hash_combine(h, static_cast<std::size_t>(slot + 29));
  hash_combine(h, static_cast<std::size_t>(d.winner + 11));
  hash_combine(h, static_cast<std::size_t>(d.terminal ? 1 : 0));
  hash_combine(h, static_cast<std::size_t>(d.team_2v2 ? 1 : 0));
  for (int v : d.scores) hash_combine(h, static_cast<std::size_t>(v + 101));
  for (auto v : d.bank) hash_combine(h, static_cast<std::size_t>(v + 7));
  const int actor = d.current_player;
  for (int p = 0; p < Cfg::kPlayers; ++p) {
    for (auto v : d.player_gems[p]) hash_combine(h, static_cast<std::size_t>(v + 13));
    for (auto v : d.player_bonuses[p]) hash_combine(h, static_cast<std::size_t>(v + 19));
    hash_combine(h, static_cast<std::size_t>(d.player_points[p] + 23));
    hash_combine(h, static_cast<std::size_t>(d.player_cards_count[p] + 29));
    hash_combine(h, static_cast<std::size_t>(d.player_nobles_count[p] + 31));
    hash_combine(h, static_cast<std::size_t>(d.reserved_size[p] + 37));
    for (int i = 0; i < 3; ++i) {
      const std::int16_t cid = d.reserved[p][static_cast<size_t>(i)];
      const bool visible_to_actor = d.reserved_visible[p][static_cast<size_t>(i)] != 0;
      if (p == actor || visible_to_actor) {
        hash_combine(h, static_cast<std::size_t>(cid + 41));
      } else {
        hash_combine(h, static_cast<std::size_t>(-1 + 41));
      }
      hash_combine(h, static_cast<std::size_t>((visible_to_actor ? 1 : 0) + 43));
      hash_combine(h, static_cast<std::size_t>(d.reserved_tier[p][static_cast<size_t>(i)] + 45));
    }
  }
  for (int t = 0; t < 3; ++t) {
    hash_combine(h, static_cast<std::size_t>(d.tableau_size[t] + 47));
    for (auto cid : d.tableau[t]) hash_combine(h, static_cast<std::size_t>(cid + 53));
    hash_combine(h, static_cast<std::size_t>(d.decks[t].size() + 59));
  }
  hash_combine(h, static_cast<std::size_t>(d.nobles_size + 67));
  for (int i = 0; i < Cfg::kNobleCount; ++i) {
    hash_combine(h, static_cast<std::size_t>(d.nobles[static_cast<size_t>(i)] + 71));
  }
  return static_cast<StateHash64>(h);
}

template <int NPlayers>
SplendorV2State<NPlayers>::SplendorV2State(bool team_2v2_mode)
    : team_2v2((NPlayers == 4) && team_2v2_mode) {
  reset_with_seed(0xC0FFEEu);
}

template <int NPlayers>
const viz::VisibilitySchema& SplendorV2State<NPlayers>::schema() {
  static const viz::VisibilitySchema s = []() {
    viz::VisibilitySchema schema;
    schema.n_players = Cfg::kPlayers;

    // ---- public scalars ----
    viz::declare_field(schema, "current_player",
                       viz::all_public({}, Cfg::kPlayers));
    viz::declare_field(schema, "first_player",
                       viz::all_public({}, Cfg::kPlayers));
    viz::declare_field(schema, "plies", viz::all_public({}, Cfg::kPlayers));
    viz::declare_field(schema, "final_round_remaining",
                       viz::all_public({}, Cfg::kPlayers));
    viz::declare_field(schema, "stage", viz::all_public({}, Cfg::kPlayers));
    viz::declare_field(schema, "pending_returns",
                       viz::all_public({}, Cfg::kPlayers));
    viz::declare_field(schema, "pending_nobles_size",
                       viz::all_public({}, Cfg::kPlayers));
    viz::declare_field(schema, "pending_buy_source",
                       viz::all_public({}, Cfg::kPlayers));
    viz::declare_field(schema, "pending_buy_cid",
                       viz::all_public({}, Cfg::kPlayers));
    viz::declare_field(schema, "winner", viz::all_public({}, Cfg::kPlayers));
    viz::declare_field(schema, "terminal", viz::all_public({}, Cfg::kPlayers));
    viz::declare_field(schema, "shared_victory",
                       viz::all_public({}, Cfg::kPlayers));
    viz::declare_field(schema, "nobles_size",
                       viz::all_public({}, Cfg::kPlayers));

    // ---- public 1D ----
    viz::declare_field(
        schema, "pending_noble_slots",
        viz::all_public({Cfg::kNobleCount}, Cfg::kPlayers));
    viz::declare_field(schema, "scores",
                       viz::all_public({Cfg::kPlayers}, Cfg::kPlayers));
    viz::declare_field(schema, "bank",
                       viz::all_public({kTokenTypes}, Cfg::kPlayers));
    viz::declare_field(schema, "player_points",
                       viz::all_public({Cfg::kPlayers}, Cfg::kPlayers));
    viz::declare_field(schema, "player_cards_count",
                       viz::all_public({Cfg::kPlayers}, Cfg::kPlayers));
    viz::declare_field(schema, "player_nobles_count",
                       viz::all_public({Cfg::kPlayers}, Cfg::kPlayers));
    viz::declare_field(schema, "reserved_size",
                       viz::all_public({Cfg::kPlayers}, Cfg::kPlayers));
    viz::declare_field(schema, "tableau_size",
                       viz::all_public({3}, Cfg::kPlayers));
    viz::declare_field(schema, "deck_sizes",
                       viz::all_public({3}, Cfg::kPlayers));
    viz::declare_field(schema, "nobles",
                       viz::all_public({Cfg::kNobleCount}, Cfg::kPlayers));

    // ---- public 2D ----
    viz::declare_field(
        schema, "player_gems",
        viz::all_public({Cfg::kPlayers, kTokenTypes}, Cfg::kPlayers));
    viz::declare_field(
        schema, "player_bonuses",
        viz::all_public({Cfg::kPlayers, kColorCount}, Cfg::kPlayers));
    viz::declare_field(schema, "tableau",
                       viz::all_public({3, 4}, Cfg::kPlayers));
    viz::declare_field(schema, "reserved_visible",
                       viz::all_public({Cfg::kPlayers, 3}, Cfg::kPlayers));
    viz::declare_field(schema, "reserved_tier",
                       viz::all_public({Cfg::kPlayers, 3}, Cfg::kPlayers));

    // ---- private (per-owner) ----
    viz::declare_field(
        schema, "reserved",
        viz::owner_only_first_axis({Cfg::kPlayers, 3}, Cfg::kPlayers),
        viz::VizSync::kAllViewers);

    return schema;
  }();
  return s;
}

template <int NPlayers>
void SplendorV2State<NPlayers>::reset_with_seed(std::uint64_t seed) {
  IGameState::reset_step_count_base();
  std::mt19937_64 init_rng(seed);
  persistent = SplendorV2PersistentState<NPlayers>::root_from_state(init_rng, team_2v2);
  undo_stack.clear();
  viz::init_viz(*this, schema());
}

template <int NPlayers>
StateHash64 SplendorV2State<NPlayers>::state_hash() const {
  return persistent.state_hash();
}

namespace {
enum : viz::FieldId {
  kCurrentPlayer = 0,
  kFirstPlayer,
  kPlies,
  kFinalRoundRemaining,
  kStage,
  kPendingReturns,
  kPendingNoblesSize,
  kPendingBuySource,
  kPendingBuyCid,
  kWinner,
  kTerminal,
  kSharedVictory,
  kNoblesSize,
  kPendingNobleSlots,
  kScores,
  kBank,
  kPlayerPoints,
  kPlayerCardsCount,
  kPlayerNoblesCount,
  kReservedSize,
  kTableauSize,
  kDeckSizes,
  kNobles,
  kPlayerGems,
  kPlayerBonuses,
  kTableau,
  kReservedVisible,
  kReservedTier,
  kReserved,
};
}  // namespace

template <int NPlayers>
void SplendorV2State<NPlayers>::hash_field_bulk(
    Hasher& h, viz::FieldId fid,
    const viz::VizTensor& v, int perspective) const {
  const SplendorV2Data<NPlayers>& d = persistent.data();
  switch (fid) {
    case kPlayerGems: {
      for (int p = 0; p < Cfg::kPlayers; ++p) {
        for (int t = 0; t < kTokenTypes; ++t) {
          h.add(static_cast<std::size_t>(fid));
          h.add(p);
          h.add(t);
          h.add(d.player_gems[static_cast<size_t>(p)][static_cast<size_t>(t)] + 13);
        }
      }
      return;
    }
    case kPlayerBonuses: {
      for (int p = 0; p < Cfg::kPlayers; ++p) {
        for (int c = 0; c < kColorCount; ++c) {
          h.add(static_cast<std::size_t>(fid));
          h.add(p);
          h.add(c);
          h.add(d.player_bonuses[static_cast<size_t>(p)][static_cast<size_t>(c)] + 19);
        }
      }
      return;
    }
    case kTableau: {
      for (int t = 0; t < 3; ++t) {
        for (int s = 0; s < 4; ++s) {
          h.add(static_cast<std::size_t>(fid));
          h.add(t);
          h.add(s);
          h.add(d.tableau[static_cast<size_t>(t)][static_cast<size_t>(s)] + 53);
        }
      }
      return;
    }
    case kReservedVisible: {
      for (int p = 0; p < Cfg::kPlayers; ++p) {
        for (int i = 0; i < 3; ++i) {
          h.add(static_cast<std::size_t>(fid));
          h.add(p);
          h.add(i);
          const std::int8_t rv = d.reserved_visible[static_cast<size_t>(p)][static_cast<size_t>(i)];
          h.add((rv != 0 ? 1 : 0) + 43);
        }
      }
      return;
    }
    case kReservedTier: {
      for (int p = 0; p < Cfg::kPlayers; ++p) {
        for (int i = 0; i < 3; ++i) {
          h.add(static_cast<std::size_t>(fid));
          h.add(p);
          h.add(i);
          h.add(d.reserved_tier[static_cast<size_t>(p)][static_cast<size_t>(i)] + 45);
        }
      }
      return;
    }
    case kReserved: {
      for (int p = 0; p < Cfg::kPlayers; ++p) {
        for (int i = 0; i < 3; ++i) {
          h.add(static_cast<std::size_t>(fid));
          h.add(p);
          h.add(i);
          const std::size_t flat =
              (static_cast<std::size_t>(p) * 3 + static_cast<std::size_t>(i)) *
                  static_cast<std::size_t>(Cfg::kPlayers) +
              static_cast<std::size_t>(perspective);
          if (v.data[flat]) {
            h.add(d.reserved[static_cast<size_t>(p)][static_cast<size_t>(i)] + 41);
          } else {
            h.combine(kHiddenHashSentinel);
          }
        }
      }
      return;
    }
    case kNobles: {
      for (int i = 0; i < Cfg::kNobleCount; ++i) {
        h.add(static_cast<std::size_t>(fid));
        h.add(i);
        h.add(d.nobles[static_cast<size_t>(i)] + 71);
      }
      return;
    }
    case kScores: {
      for (int p = 0; p < Cfg::kPlayers; ++p) {
        h.add(static_cast<std::size_t>(fid));
        h.add(p);
        h.add(d.scores[static_cast<size_t>(p)] + 101);
      }
      return;
    }
    case kBank: {
      for (int t = 0; t < kTokenTypes; ++t) {
        h.add(static_cast<std::size_t>(fid));
        h.add(t);
        h.add(d.bank[static_cast<size_t>(t)] + 7);
      }
      return;
    }
    case kPendingNobleSlots: {
      for (int i = 0; i < Cfg::kNobleCount; ++i) {
        h.add(static_cast<std::size_t>(fid));
        h.add(i);
        h.add(d.pending_noble_slots[static_cast<size_t>(i)] + 29);
      }
      return;
    }
    default:
      IGameState::hash_field_bulk(h, fid, v, perspective);
      return;
  }
}

template <int NPlayers>
void SplendorV2State<NPlayers>::hash_field_slot(
    Hasher& h, viz::FieldId fid,
    const std::vector<int>& idx) const {
  const SplendorV2Data<NPlayers>& d = persistent.data();
  switch (fid) {
    case kCurrentPlayer:        h.add(d.current_player + 3); return;
    case kFirstPlayer:          h.add(d.first_player + 5); return;
    case kPlies:                h.add(d.plies + 17); return;
    case kFinalRoundRemaining:  h.add(d.final_round_remaining + 9); return;
    case kStage:                h.add(d.stage + 21); return;
    case kPendingReturns:       h.add(d.pending_returns + 25); return;
    case kPendingNoblesSize:    h.add(d.pending_nobles_size + 27); return;
    case kPendingBuySource:     h.add(d.pending_buy_source + 79); return;
    case kPendingBuyCid:        h.add(d.pending_buy_cid + 83); return;
    case kWinner:               h.add(d.winner + 11); return;
    case kTerminal:             h.add(d.terminal ? 1 : 0); return;
    case kSharedVictory:        h.add(d.shared_victory ? 1 : 0); return;
    case kNoblesSize:           h.add(d.nobles_size + 67); return;
    case kPendingNobleSlots:
      h.add(d.pending_noble_slots[static_cast<size_t>(idx[0])] + 29); return;
    case kScores:
      h.add(d.scores[static_cast<size_t>(idx[0])] + 101); return;
    case kBank:
      h.add(d.bank[static_cast<size_t>(idx[0])] + 7); return;
    case kPlayerPoints:
      h.add(d.player_points[static_cast<size_t>(idx[0])] + 23); return;
    case kPlayerCardsCount:
      h.add(d.player_cards_count[static_cast<size_t>(idx[0])] + 29); return;
    case kPlayerNoblesCount:
      h.add(d.player_nobles_count[static_cast<size_t>(idx[0])] + 31); return;
    case kReservedSize:
      h.add(d.reserved_size[static_cast<size_t>(idx[0])] + 37); return;
    case kTableauSize:
      h.add(d.tableau_size[static_cast<size_t>(idx[0])] + 47); return;
    case kDeckSizes:
      h.add(static_cast<std::int64_t>(d.deck_sizes[static_cast<size_t>(idx[0])]) + 59);
      return;
    case kNobles:
      h.add(d.nobles[static_cast<size_t>(idx[0])] + 71); return;
    case kPlayerGems:
      h.add(d.player_gems[static_cast<size_t>(idx[0])][static_cast<size_t>(idx[1])] + 13);
      return;
    case kPlayerBonuses:
      h.add(d.player_bonuses[static_cast<size_t>(idx[0])][static_cast<size_t>(idx[1])] + 19);
      return;
    case kTableau:
      h.add(d.tableau[static_cast<size_t>(idx[0])][static_cast<size_t>(idx[1])] + 53);
      return;
    case kReservedVisible: {
      const std::int8_t v =
          d.reserved_visible[static_cast<size_t>(idx[0])][static_cast<size_t>(idx[1])];
      h.add((v != 0 ? 1 : 0) + 43);
      return;
    }
    case kReservedTier:
      h.add(d.reserved_tier[static_cast<size_t>(idx[0])][static_cast<size_t>(idx[1])] + 45);
      return;
    case kReserved:
      h.add(d.reserved[static_cast<size_t>(idx[0])][static_cast<size_t>(idx[1])] + 41);
      return;
  }
}

template <int NPlayers>
std::any SplendorV2State<NPlayers>::read_field_slot(
    viz::FieldId fid, const std::vector<int>& idx) const {
  const SplendorV2Data<NPlayers>& d = persistent.data();
  switch (fid) {
    case kCurrentPlayer:        return std::any(static_cast<int>(d.current_player));
    case kFirstPlayer:          return std::any(static_cast<int>(d.first_player));
    case kPlies:                return std::any(static_cast<int>(d.plies));
    case kFinalRoundRemaining:  return std::any(static_cast<int>(d.final_round_remaining));
    case kStage:                return std::any(static_cast<int>(d.stage));
    case kPendingReturns:       return std::any(static_cast<int>(d.pending_returns));
    case kPendingNoblesSize:    return std::any(static_cast<int>(d.pending_nobles_size));
    case kPendingBuySource:     return std::any(static_cast<int>(d.pending_buy_source));
    case kPendingBuyCid:        return std::any(static_cast<int>(d.pending_buy_cid));
    case kWinner:               return std::any(static_cast<int>(d.winner));
    case kTerminal:             return std::any(static_cast<bool>(d.terminal));
    case kSharedVictory:        return std::any(static_cast<bool>(d.shared_victory));
    case kNoblesSize:           return std::any(static_cast<int>(d.nobles_size));
    case kPendingNobleSlots:
      return std::any(static_cast<int>(d.pending_noble_slots[static_cast<size_t>(idx[0])]));
    case kScores:
      return std::any(static_cast<int>(d.scores[static_cast<size_t>(idx[0])]));
    case kBank:
      return std::any(static_cast<int>(d.bank[static_cast<size_t>(idx[0])]));
    case kPlayerPoints:
      return std::any(static_cast<int>(d.player_points[static_cast<size_t>(idx[0])]));
    case kPlayerCardsCount:
      return std::any(static_cast<int>(d.player_cards_count[static_cast<size_t>(idx[0])]));
    case kPlayerNoblesCount:
      return std::any(static_cast<int>(d.player_nobles_count[static_cast<size_t>(idx[0])]));
    case kReservedSize:
      return std::any(static_cast<int>(d.reserved_size[static_cast<size_t>(idx[0])]));
    case kTableauSize:
      return std::any(static_cast<int>(d.tableau_size[static_cast<size_t>(idx[0])]));
    case kDeckSizes:
      return std::any(static_cast<int>(d.deck_sizes[static_cast<size_t>(idx[0])]));
    case kNobles:
      return std::any(static_cast<int>(d.nobles[static_cast<size_t>(idx[0])]));
    case kPlayerGems:
      return std::any(static_cast<int>(
          d.player_gems[static_cast<size_t>(idx[0])][static_cast<size_t>(idx[1])]));
    case kPlayerBonuses:
      return std::any(static_cast<int>(
          d.player_bonuses[static_cast<size_t>(idx[0])][static_cast<size_t>(idx[1])]));
    case kTableau:
      return std::any(static_cast<int>(
          d.tableau[static_cast<size_t>(idx[0])][static_cast<size_t>(idx[1])]));
    case kReservedVisible:
      return std::any(
          d.reserved_visible[static_cast<size_t>(idx[0])][static_cast<size_t>(idx[1])] != 0
              ? 1 : 0);
    case kReservedTier:
      return std::any(static_cast<int>(
          d.reserved_tier[static_cast<size_t>(idx[0])][static_cast<size_t>(idx[1])]));
    case kReserved:
      return std::any(static_cast<int>(
          d.reserved[static_cast<size_t>(idx[0])][static_cast<size_t>(idx[1])]));
  }
  return {};
}

template <int NPlayers>
void SplendorV2State<NPlayers>::write_field_slot(
    viz::FieldId fid, const std::vector<int>& idx,
    const std::any& value) {
  auto as_int = [&]() -> int {
    if (value.type() == typeid(int)) return std::any_cast<int>(value);
    if (value.type() == typeid(bool)) return std::any_cast<bool>(value) ? 1 : 0;
    return 0;
  };
  auto as_bool = [&]() -> bool {
    if (value.type() == typeid(bool)) return std::any_cast<bool>(value);
    if (value.type() == typeid(int)) return std::any_cast<int>(value) != 0;
    return false;
  };

  SplendorV2Data<NPlayers> data = persistent.data();
  auto& d = data;

  bool handled = true;
  switch (fid) {
    case kCurrentPlayer:        d.current_player = static_cast<int>(as_int()); break;
    case kFirstPlayer:          d.first_player = static_cast<std::int8_t>(as_int()); break;
    case kPlies:                d.plies = static_cast<int>(as_int()); break;
    case kFinalRoundRemaining:  d.final_round_remaining = static_cast<int>(as_int()); break;
    case kStage:                d.stage = static_cast<std::int8_t>(as_int()); break;
    case kPendingReturns:       d.pending_returns = static_cast<int>(as_int()); break;
    case kPendingNoblesSize:    d.pending_nobles_size = static_cast<std::int8_t>(as_int()); break;
    case kPendingBuySource:     d.pending_buy_source = static_cast<std::int8_t>(as_int()); break;
    case kPendingBuyCid:        d.pending_buy_cid = static_cast<std::int16_t>(as_int()); break;
    case kWinner:               d.winner = static_cast<int>(as_int()); break;
    case kTerminal:             d.terminal = as_bool(); break;
    case kSharedVictory:        d.shared_victory = as_bool(); break;
    case kNoblesSize:           d.nobles_size = static_cast<std::int8_t>(as_int()); break;
    case kPendingNobleSlots:
      d.pending_noble_slots[static_cast<size_t>(idx[0])] = static_cast<std::int8_t>(as_int());
      break;
    case kScores:
      d.scores[static_cast<size_t>(idx[0])] = as_int(); break;
    case kBank:
      d.bank[static_cast<size_t>(idx[0])] = static_cast<std::int8_t>(as_int()); break;
    case kPlayerPoints:
      d.player_points[static_cast<size_t>(idx[0])] = static_cast<std::int16_t>(as_int());
      break;
    case kPlayerCardsCount:
      d.player_cards_count[static_cast<size_t>(idx[0])] = static_cast<std::int16_t>(as_int());
      break;
    case kPlayerNoblesCount:
      d.player_nobles_count[static_cast<size_t>(idx[0])] = static_cast<std::int16_t>(as_int());
      break;
    case kReservedSize:
      d.reserved_size[static_cast<size_t>(idx[0])] = static_cast<std::int8_t>(as_int());
      break;
    case kTableauSize:
      d.tableau_size[static_cast<size_t>(idx[0])] = static_cast<std::int8_t>(as_int());
      break;
    case kDeckSizes: {
      const int target = as_int();
      if (target >= 0) {
        d.deck_sizes[static_cast<size_t>(idx[0])] =
            static_cast<std::int16_t>(target);
        auto& deck = d.decks[static_cast<size_t>(idx[0])];
        if (static_cast<int>(deck.size()) > target) {
          deck.resize(static_cast<size_t>(target));
        } else {
          while (static_cast<int>(deck.size()) < target) {
            deck.push_back(-1);
          }
        }
      }
      break;
    }
    case kNobles:
      d.nobles[static_cast<size_t>(idx[0])] = static_cast<std::int16_t>(as_int()); break;
    case kPlayerGems:
      d.player_gems[static_cast<size_t>(idx[0])][static_cast<size_t>(idx[1])] =
          static_cast<std::int8_t>(as_int());
      break;
    case kPlayerBonuses:
      d.player_bonuses[static_cast<size_t>(idx[0])][static_cast<size_t>(idx[1])] =
          static_cast<std::int8_t>(as_int());
      break;
    case kTableau:
      d.tableau[static_cast<size_t>(idx[0])][static_cast<size_t>(idx[1])] =
          static_cast<std::int16_t>(as_int());
      break;
    case kReservedVisible:
      d.reserved_visible[static_cast<size_t>(idx[0])][static_cast<size_t>(idx[1])] =
          static_cast<std::int8_t>(as_int());
      break;
    case kReservedTier:
      d.reserved_tier[static_cast<size_t>(idx[0])][static_cast<size_t>(idx[1])] =
          static_cast<std::int8_t>(as_int());
      break;
    case kReserved:
      d.reserved[static_cast<size_t>(idx[0])][static_cast<size_t>(idx[1])] =
          static_cast<std::int16_t>(as_int());
      break;
    default:
      handled = false;
      break;
  }

  if (!handled) return;
  auto node = std::make_shared<SplendorV2PersistentNode<NPlayers>>();
  node->action_from_parent = -1;
  node->materialized = std::make_shared<const SplendorV2Data<NPlayers>>(std::move(data));
  persistent = SplendorV2PersistentState<NPlayers>(std::move(node));
  undo_stack.clear();
}

template <int NPlayers>
void SplendorV2State<NPlayers>::mask_field_slot(
    viz::FieldId fid, const std::vector<int>& idx) {
  if (fid != kReserved) return;
  SplendorV2Data<NPlayers> data = persistent.data();
  data.reserved[static_cast<size_t>(idx[0])][static_cast<size_t>(idx[1])] =
      kHiddenCardId;
  auto node = std::make_shared<SplendorV2PersistentNode<NPlayers>>();
  node->action_from_parent = -1;
  node->materialized = std::make_shared<const SplendorV2Data<NPlayers>>(std::move(data));
  persistent = SplendorV2PersistentState<NPlayers>(std::move(node));
  undo_stack.clear();
}

template <int NPlayers>
void SplendorV2State<NPlayers>::mask_all_hidden_slots(
    const viz::VisibilitySchema& schema, int perspective) {
  SplendorV2Data<NPlayers> data = persistent.data();
  viz::for_each_hidden_slot(
      *this, schema, perspective,
      [&](viz::FieldId fid, const std::vector<int>& idx,
          const viz::VizTensor& /*v*/) {
        if (fid == kReserved) {
          data.reserved[static_cast<size_t>(idx[0])][static_cast<size_t>(idx[1])] =
              kHiddenCardId;
        }
      });
  for (int t = 0; t < 3; ++t) {
    auto& deck = data.decks[static_cast<size_t>(t)];
    const int sz = static_cast<int>(deck.size());
    deck.assign(static_cast<size_t>(sz), kHiddenCardId);
  }
  auto node = std::make_shared<SplendorV2PersistentNode<NPlayers>>();
  node->action_from_parent = -1;
  node->materialized = std::make_shared<const SplendorV2Data<NPlayers>>(std::move(data));
  persistent = SplendorV2PersistentState<NPlayers>(std::move(node));
  undo_stack.clear();
}

template <int NPlayers>
int SplendorV2State<NPlayers>::current_player() const {
  return persistent.data().current_player;
}

template <int NPlayers>
int SplendorV2State<NPlayers>::first_player() const {
  return persistent.data().first_player;
}

template <int NPlayers>
bool SplendorV2State<NPlayers>::is_terminal() const {
  return persistent.data().terminal;
}

template <int NPlayers>
bool SplendorV2State<NPlayers>::is_turn_start() const {
  return static_cast<SplendorV2TurnStage>(persistent.data().stage) ==
         SplendorV2TurnStage::kNormal;
}

template <int NPlayers>
int SplendorV2State<NPlayers>::winner() const {
  if constexpr (NPlayers == 4) {
    if (team_2v2 || persistent.data().team_2v2) return -1;
  }
  return persistent.data().winner;
}

template <int NPlayers>
std::vector<int> SplendorV2State<NPlayers>::winners() const {
  const auto& d = persistent.data();
  if (!d.terminal) return {};
  if constexpr (NPlayers == 4) {
    if (team_2v2 || d.team_2v2) {
      int best_pts = -1;
      int best_cards = kMaxPlies;
      for (int p = 0; p < 4; ++p) {
        const int pts = d.player_points[static_cast<size_t>(p)];
        const int cards = d.player_cards_count[static_cast<size_t>(p)];
        if (pts > best_pts || (pts == best_pts && cards < best_cards)) {
          best_pts = pts;
          best_cards = cards;
        }
      }
      bool team0_top = false;
      bool team1_top = false;
      for (int p = 0; p < 4; ++p) {
        if (d.player_points[static_cast<size_t>(p)] == best_pts &&
            d.player_cards_count[static_cast<size_t>(p)] == best_cards) {
          if ((p & 1) == 0) {
            team0_top = true;
          } else {
            team1_top = true;
          }
        }
      }
      if (team0_top && !team1_top) return {0, 2};
      if (team1_top && !team0_top) return {1, 3};
      return {};
    }
  }
  if (d.winner >= 0) return {d.winner};
  if (!d.shared_victory) return {};
  int best_pts = -1;
  int best_cards = 0;
  for (int p = 0; p < Cfg::kPlayers; ++p) {
    const int pts = d.player_points[static_cast<size_t>(p)];
    const int cards = d.player_cards_count[static_cast<size_t>(p)];
    if (pts > best_pts || (pts == best_pts && cards < best_cards)) {
      best_pts = pts;
      best_cards = cards;
    }
  }
  std::vector<int> out;
  for (int p = 0; p < Cfg::kPlayers; ++p) {
    if (d.player_points[static_cast<size_t>(p)] == best_pts &&
        d.player_cards_count[static_cast<size_t>(p)] == best_cards) {
      out.push_back(p);
    }
  }
  if (static_cast<int>(out.size()) == Cfg::kPlayers) return {};
  return out;
}

template <int NPlayers>
std::vector<int> SplendorV2State<NPlayers>::losers() const {
  const std::vector<int> w = winners();
  if (w.empty()) return {};
  std::vector<int> out;
  for (int p = 0; p < Cfg::kPlayers; ++p) {
    if (std::find(w.begin(), w.end(), p) == w.end()) out.push_back(p);
  }
  return out;
}

template struct SplendorV2Data<2>;
template struct SplendorV2Data<3>;
template struct SplendorV2Data<4>;
template class SplendorV2PersistentState<2>;
template class SplendorV2PersistentState<3>;
template class SplendorV2PersistentState<4>;
template struct SplendorV2State<2>;
template struct SplendorV2State<3>;
template struct SplendorV2State<4>;

}  // namespace board_ai::splendor_v2
