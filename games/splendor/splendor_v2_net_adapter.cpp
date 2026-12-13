#include "splendor_v2_net_adapter.h"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

#include "../../engine/core/masked_state.h"
#include "../../engine/core/viz_runtime.h"

namespace board_ai::splendor_v2 {

namespace {

void encode_card(const SplendorCard* card, std::vector<float>* out) {
  if (!card) {
    out->insert(out->end(), 13, 0.0f);
    return;
  }
  out->push_back(1.0f);
  out->push_back(static_cast<float>(card->tier) / 3.0f);
  out->push_back(static_cast<float>(card->points) / 5.0f);
  for (int c = 0; c < kColorCount; ++c) {
    out->push_back(card->bonus == c ? 1.0f : 0.0f);
  }
  for (int c = 0; c < kColorCount; ++c) {
    out->push_back(static_cast<float>(card->cost[static_cast<size_t>(c)]) / 7.0f);
  }
}

void encode_hidden_reserved_placeholder(std::vector<float>* out) {
  out->push_back(1.0f);
  out->insert(out->end(), 12, 0.0f);
}

}  // namespace

template <int NPlayers>
void SplendorV2FeatureEncoder<NPlayers>::encode_features(
    const IGameState& state,
    int perspective_player,
    const IBeliefTracker* /*tracker*/,
    std::vector<float>* out) const {
  const auto* s = dynamic_cast<const SplendorV2State<NPlayers>*>(&state);
  if (!s || !out || perspective_player < 0 || perspective_player >= Cfg::kPlayers) return;
  const SplendorV2Data<NPlayers>& d = s->persistent.data();
  const auto& cards = splendor_card_pool();
  const auto& nobles = splendor_nobles();

  for (int i = 0; i < kTokenTypes; ++i) {
    const float denom = (i == 5) ? 5.0f : static_cast<float>(Cfg::kGemCount);
    out->push_back(static_cast<float>(d.bank[static_cast<size_t>(i)]) / denom);
  }

  for (int pi = 0; pi < Cfg::kPlayers; ++pi) {
    const int pid = (perspective_player + pi) % Cfg::kPlayers;
    for (int i = 0; i < kTokenTypes; ++i) {
      out->push_back(static_cast<float>(d.player_gems[pid][static_cast<size_t>(i)]) / 10.0f);
    }
    for (int i = 0; i < kColorCount; ++i) {
      out->push_back(static_cast<float>(d.player_bonuses[pid][static_cast<size_t>(i)]) / 7.0f);
    }
    out->push_back(static_cast<float>(d.player_points[pid]) / 20.0f);
    out->push_back(static_cast<float>(d.reserved_size[pid]) / 3.0f);
    out->push_back(static_cast<float>(d.player_cards_count[pid]) / 20.0f);
    out->push_back(static_cast<float>(d.player_nobles_count[pid]) / 3.0f);
  }

  for (int i = 0; i < Cfg::kNobleCount; ++i) {
    if (i < d.nobles_size) {
      const int nid = d.nobles[static_cast<size_t>(i)];
      if (nid >= 0 && nid < static_cast<int>(nobles.size())) {
        for (int c = 0; c < kColorCount; ++c) {
          out->push_back(
              static_cast<float>(nobles[static_cast<size_t>(nid)][static_cast<size_t>(c)]) / 4.0f);
        }
        out->push_back(1.0f);
      } else {
        out->insert(out->end(), 6, 0.0f);
      }
    } else {
      out->insert(out->end(), 6, 0.0f);
    }
  }

  for (int tier = 0; tier < 3; ++tier) {
    for (int slot = 0; slot < 4; ++slot) {
      const bool exists = slot < d.tableau_size[static_cast<size_t>(tier)];
      if (!exists) {
        out->insert(out->end(), 13, 0.0f);
        continue;
      }
      const int cid = d.tableau[static_cast<size_t>(tier)][static_cast<size_t>(slot)];
      if (cid < 0 || cid >= static_cast<int>(cards.size())) {
        out->insert(out->end(), 13, 0.0f);
      } else {
        encode_card(&cards[static_cast<size_t>(cid)], out);
      }
    }
  }

  for (int pi = 1; pi < Cfg::kPlayers; ++pi) {
    const int pid = (perspective_player + pi) % Cfg::kPlayers;
    for (int slot = 0; slot < 3; ++slot) {
      const bool exists = slot < d.reserved_size[pid];
      if (!exists) {
        out->insert(out->end(), 13, 0.0f);
        continue;
      }
      const int cid = d.reserved[pid][static_cast<size_t>(slot)];
      if (cid == kHiddenCardId) {
        encode_hidden_reserved_placeholder(out);
        continue;
      }
      if (cid < 0 || cid >= static_cast<int>(cards.size())) {
        out->insert(out->end(), 13, 0.0f);
      } else {
        encode_card(&cards[static_cast<size_t>(cid)], out);
      }
    }
  }

  out->push_back(static_cast<float>(std::min(d.plies, kMaxPlies)) /
                 static_cast<float>(kMaxPlies));
  out->push_back(d.current_player == perspective_player ? 1.0f : 0.0f);
  out->push_back(static_cast<float>(std::max(0, d.pending_returns)) / 5.0f);
  const SplendorV2TurnStage stage = static_cast<SplendorV2TurnStage>(d.stage);
  out->push_back(stage == SplendorV2TurnStage::kNormal ? 1.0f : 0.0f);
  out->push_back(stage == SplendorV2TurnStage::kReturnTokens ? 1.0f : 0.0f);
  out->push_back(stage == SplendorV2TurnStage::kChooseNoble ? 1.0f : 0.0f);
  out->push_back(d.first_player == perspective_player ? 1.0f : 0.0f);

  for (int slot = 0; slot < 3; ++slot) {
    const bool exists = slot < d.reserved_size[perspective_player];
    if (!exists) {
      out->insert(out->end(), 13, 0.0f);
      continue;
    }
    const int cid = d.reserved[perspective_player][static_cast<size_t>(slot)];
    if (cid < 0 || cid >= static_cast<int>(cards.size())) {
      out->insert(out->end(), 13, 0.0f);
    } else {
      encode_card(&cards[static_cast<size_t>(cid)], out);
    }
  }

  // Appended 15 dims for Step-2 payment selection:
  //   [0]     : stage == kChoosePayment
  //   [1]     : from_reserve (pending_buy_source >= 12)
  //   [2..14] : encode_card(&pending_card) (13 dims)
  const bool is_choose_payment = (stage == SplendorV2TurnStage::kChoosePayment);
  out->push_back(is_choose_payment ? 1.0f : 0.0f);
  if (is_choose_payment && d.pending_buy_cid >= 0 &&
      d.pending_buy_cid < static_cast<int>(cards.size())) {
    out->push_back(d.pending_buy_source >= 12 ? 1.0f : 0.0f);
    encode_card(&cards[static_cast<size_t>(d.pending_buy_cid)], out);
  } else {
    out->insert(out->end(), 14, 0.0f);
  }
}

template <int NPlayers>
SplendorV2TokenEncoder<NPlayers>::SplendorV2TokenEncoder() {
  static_assert(Cfg::kBuyFaceupCount == 12 && Cfg::kReserveFaceupCount == 12);
  static_assert(Cfg::kReserveDeckCount == 3 && Cfg::kBuyReservedCount == 3);
  static_assert(Cfg::kPlayers <= kSeatSlots);
  static_assert(kGlobalFeatures <= kCardFeatures && kPlayerFeatures <= kCardFeatures &&
                kNobleFeatures <= kCardFeatures && kDeckFeatures <= kCardFeatures);
  layout_.num_tokens = kNumTokens;
  layout_.token_dim = kTokenDim;
  layout_.num_token_types = kTokenTypeCount;
  layout_.num_entity_ids = 1 + static_cast<int>(splendor_card_pool().size()) +
                           static_cast<int>(splendor_nobles().size());
  layout_.num_pointer_heads = kPointerHeadCount;

  layout_.token_types.assign(kNumTokens, kCardToken);
  layout_.token_types[0] = kGlobalToken;
  for (int p = 0; p < Cfg::kPlayers; ++p) layout_.token_types[kPlayerBase + p] = kPlayerToken;
  for (int i = 0; i < Cfg::kNobleCount; ++i) layout_.token_types[kNobleBase + i] = kNobleToken;
  for (int t = 0; t < 3; ++t) layout_.token_types[kDeckBase + t] = kDeckToken;

  // All kPay*, kReturn*, and kPassAction remain global actions (-1, -1).
  layout_.action_token.assign(Cfg::kActionSpace, -1);
  layout_.action_head.assign(Cfg::kActionSpace, -1);
  auto bind = [this](int action, int token, int head) {
    layout_.action_token[static_cast<size_t>(action)] = token;
    layout_.action_head[static_cast<size_t>(action)] = head;
  };
  for (int i = 0; i < 12; ++i) {
    bind(Cfg::kBuyFaceupOffset + i, kTableauBase + i, kBuyHead);
    bind(Cfg::kReserveFaceupOffset + i, kTableauBase + i, kReserveFaceupHead);
  }
  for (int t = 0; t < 3; ++t) bind(Cfg::kReserveDeckOffset + t, kDeckBase + t, kReserveDeckHead);
  for (int s = 0; s < 3; ++s) bind(Cfg::kBuyReservedOffset + s, kReservedBase + s, kBuyHead);
  for (int i = 0; i < Cfg::kChooseNobleCount; ++i) {
    bind(Cfg::kChooseNobleOffset + i, kNobleBase + i, kChooseNobleHead);
  }
}

template <int NPlayers>
void SplendorV2TokenEncoder<NPlayers>::encode_features(
    const IGameState& state,
    int perspective_player,
    const IBeliefTracker* /*tracker*/,
    std::vector<float>* out) const {
  const auto* s = dynamic_cast<const SplendorV2State<NPlayers>*>(&state);
  if (!s) throw std::runtime_error("SplendorV2TokenEncoder: state is not a SplendorV2State");
  if (!out) throw std::runtime_error("SplendorV2TokenEncoder: out is null");
  if (perspective_player < 0 || perspective_player >= Cfg::kPlayers) {
    throw std::runtime_error("SplendorV2TokenEncoder: perspective_player out of range");
  }
  const SplendorV2Data<NPlayers>& d = s->persistent.data();
  const auto& cards = splendor_card_pool();
  const auto& nobles = splendor_nobles();
  const int num_cards = static_cast<int>(cards.size());
  const int me = perspective_player;
  auto rel = [me](int pid) { return (pid - me + Cfg::kPlayers) % Cfg::kPlayers; };

  const std::size_t base = out->size();
  out->resize(base + static_cast<std::size_t>(kFeatureDim), 0.0f);
  auto token = [&](int i) {
    return out->data() + base + static_cast<std::size_t>(i) * kTokenDim;
  };

  {
    float* t = token(0);
    t[0] = 1.0f;
    float* f = t + 2;
    for (int i = 0; i < kTokenTypes; ++i) {
      const float denom = (i == 5) ? 5.0f : static_cast<float>(Cfg::kGemCount);
      f[i] = static_cast<float>(d.bank[static_cast<size_t>(i)]) / denom;
    }
    f[6] = static_cast<float>(std::min(d.plies, kMaxPlies)) / static_cast<float>(kMaxPlies);
    f[7] = static_cast<float>(std::max(0, d.pending_returns)) / 5.0f;
    const auto stage = static_cast<SplendorV2TurnStage>(d.stage);
    f[8] = stage == SplendorV2TurnStage::kNormal ? 1.0f : 0.0f;
    f[9] = stage == SplendorV2TurnStage::kReturnTokens ? 1.0f : 0.0f;
    f[10] = stage == SplendorV2TurnStage::kChooseNoble ? 1.0f : 0.0f;
    f[11] = d.final_round_remaining >= 0 ? 1.0f : 0.0f;
    f[12] = d.current_player == me ? 1.0f : 0.0f;
    f[13] = stage == SplendorV2TurnStage::kChoosePayment ? 1.0f : 0.0f;
    if (stage == SplendorV2TurnStage::kChoosePayment && d.pending_buy_cid >= 0 &&
        d.pending_buy_cid < num_cards && d.current_player >= 0 &&
        d.current_player < Cfg::kPlayers) {
      const SplendorCard& pcard = cards[static_cast<size_t>(d.pending_buy_cid)];
      const int buyer = d.current_player;
      for (int c = 0; c < kColorCount; ++c) {
        const int net_cost =
            std::max(0, static_cast<int>(pcard.cost[static_cast<size_t>(c)]) -
                            static_cast<int>(d.player_bonuses[buyer][static_cast<size_t>(c)]));
        f[14 + c] = static_cast<float>(net_cost) / 7.0f;
        f[19 + c] = (pcard.bonus == c) ? 1.0f : 0.0f;
      }
      f[24] = static_cast<float>(pcard.points) / 5.0f;
      f[25] = static_cast<float>(pcard.tier) / 3.0f;
      f[26] = (d.pending_buy_source >= 12) ? 1.0f : 0.0f;
    }
  }

  for (int pid = 0; pid < Cfg::kPlayers; ++pid) {
    float* t = token(kPlayerBase + rel(pid));
    t[0] = 1.0f;
    float* f = t + 2;
    f[rel(pid)] = 1.0f;
    f[4] = d.current_player == pid ? 1.0f : 0.0f;
    f[5] = d.first_player == pid ? 1.0f : 0.0f;
    for (int i = 0; i < kTokenTypes; ++i) {
      f[6 + i] = static_cast<float>(d.player_gems[pid][static_cast<size_t>(i)]) / 10.0f;
    }
    for (int c = 0; c < kColorCount; ++c) {
      f[12 + c] = static_cast<float>(d.player_bonuses[pid][static_cast<size_t>(c)]) / 7.0f;
    }
    f[17] = static_cast<float>(d.player_points[pid]) / 20.0f;
    f[18] = static_cast<float>(d.reserved_size[pid]) / 3.0f;
    f[19] = static_cast<float>(d.player_cards_count[pid]) / 20.0f;
    f[20] = static_cast<float>(d.player_nobles_count[pid]) / 3.0f;
  }

  auto write_card = [&](float* t, int cid, int owner_rel, bool face_down, int buyer) {
    if (cid < 0 || cid >= num_cards) {
      throw std::runtime_error("SplendorV2TokenEncoder: card id " + std::to_string(cid) +
                               " out of range");
    }
    const SplendorCard& card = cards[static_cast<size_t>(cid)];
    t[0] = 1.0f;
    t[1] = static_cast<float>(1 + cid);
    float* f = t + 2;
    f[0] = owner_rel < 0 ? 1.0f : 0.0f;
    if (owner_rel >= 0) f[1 + owner_rel] = 1.0f;
    f[5] = face_down ? 1.0f : 0.0f;
    f[7 + card.tier - 1] = 1.0f;
    f[10] = static_cast<float>(card.points) / 5.0f;
    f[11 + card.bonus] = 1.0f;
    int shortfall = 0;
    for (int c = 0; c < kColorCount; ++c) {
      const int cost = card.cost[static_cast<size_t>(c)];
      f[16 + c] = static_cast<float>(cost) / 7.0f;
      const int need =
          std::max(0, cost - static_cast<int>(d.player_bonuses[buyer][static_cast<size_t>(c)]));
      const int miss =
          std::max(0, need - static_cast<int>(d.player_gems[buyer][static_cast<size_t>(c)]));
      f[21 + c] = static_cast<float>(miss) / 7.0f;
      shortfall += miss;
    }
    const int after_gold = std::max(0, shortfall - static_cast<int>(d.player_gems[buyer][5]));
    f[26] = static_cast<float>(after_gold) / 10.0f;
    f[27] = after_gold == 0 ? 1.0f : 0.0f;
  };

  for (int tier = 0; tier < 3; ++tier) {
    for (int slot = 0; slot < d.tableau_size[static_cast<size_t>(tier)]; ++slot) {
      write_card(token(kTableauBase + tier * 4 + slot),
                 d.tableau[static_cast<size_t>(tier)][static_cast<size_t>(slot)],
                 /*owner_rel=*/-1, /*face_down=*/false, /*buyer=*/me);
    }
  }

  for (int pid = 0; pid < Cfg::kPlayers; ++pid) {
    const int r = rel(pid);
    for (int slot = 0; slot < d.reserved_size[pid]; ++slot) {
      float* t = token(kReservedBase + r * 3 + slot);
      const int cid = d.reserved[pid][static_cast<size_t>(slot)];
      const bool face_down = d.reserved_visible[pid][static_cast<size_t>(slot)] == 0;
      if (cid != kHiddenCardId) {
        write_card(t, cid, r, face_down, /*buyer=*/pid);
        continue;
      }
      const int tier_idx = d.reserved_tier[pid][static_cast<size_t>(slot)];
      if (tier_idx < 0 || tier_idx >= 3) {
        throw std::runtime_error("SplendorV2TokenEncoder: hidden reserve without a tier");
      }
      t[0] = 1.0f;
      float* f = t + 2;
      f[1 + r] = 1.0f;
      f[5] = 1.0f;
      f[6] = 1.0f;
      f[7 + tier_idx] = 1.0f;
    }
  }

  for (int i = 0; i < d.nobles_size; ++i) {
    const int nid = d.nobles[static_cast<size_t>(i)];
    if (nid < 0 || nid >= static_cast<int>(nobles.size())) {
      throw std::runtime_error("SplendorV2TokenEncoder: noble id " + std::to_string(nid) +
                               " out of range");
    }
    float* t = token(kNobleBase + i);
    t[0] = 1.0f;
    t[1] = static_cast<float>(1 + num_cards + nid);
    float* f = t + 2;
    for (int c = 0; c < kColorCount; ++c) {
      const int req = nobles[static_cast<size_t>(nid)][static_cast<size_t>(c)];
      f[c] = static_cast<float>(req) / 4.0f;
      f[5 + c] = static_cast<float>(
                     std::max(0, req - static_cast<int>(
                                           d.player_bonuses[me][static_cast<size_t>(c)]))) /
                 4.0f;
    }
  }

  for (int tier = 0; tier < 3; ++tier) {
    float* t = token(kDeckBase + tier);
    t[0] = 1.0f;
    float* f = t + 2;
    f[tier] = 1.0f;
    f[3] = static_cast<float>(d.deck_sizes[static_cast<size_t>(tier)]) / 40.0f;
  }
}

template <int NPlayers>
void SplendorV2BeliefTracker<NPlayers>::init(
    IGameState& state, int /*perspective*/, const AnyMap& payload) {
  if (initialized_) return;
  seen_cards_.clear();
  initialized_ = true;

  auto seen_it = payload.find("seen_cards");
  if (seen_it != payload.end()) {
    for (int cid :
         any_int_list(seen_it->second, "SplendorV2BeliefTracker::init seen_cards")) {
      if (cid >= 0) seen_cards_.insert(cid);
    }
    return;
  }

  const viz::FieldId fid_tableau_size =
      viz::schema_lookup(state.schema_ref(), "tableau_size");
  const viz::FieldId fid_tableau =
      viz::schema_lookup(state.schema_ref(), "tableau");
  for (int t = 0; t < 3; ++t) {
    const int size = std::any_cast<int>(
        state.read_field_slot(fid_tableau_size, {t}));
    for (int slot = 0; slot < size; ++slot) {
      const int cid = std::any_cast<int>(
          state.read_field_slot(fid_tableau, {t, slot}));
      if (cid >= 0) seen_cards_.insert(cid);
    }
  }
}

template <int NPlayers>
AnyMap SplendorV2BeliefTracker<NPlayers>::pack_init_payload(
    const IGameState& gt_state, int perspective) const {
  const auto* s = dynamic_cast<const SplendorV2State<NPlayers>*>(&gt_state);
  if (!s || perspective < 0 || perspective >= NPlayers) return {};
  const auto& d = s->persistent.data();
  const auto& cards = splendor_card_pool();
  const int total = static_cast<int>(cards.size());

  std::vector<char> unseen(static_cast<size_t>(total), 0);
  for (int t = 0; t < 3; ++t) {
    for (int cid : d.decks[static_cast<size_t>(t)]) {
      if (cid >= 0 && cid < total) unseen[static_cast<size_t>(cid)] = 1;
    }
  }

  for (int p = 0; p < NPlayers; ++p) {
    for (int slot = 0; slot < d.reserved_size[static_cast<size_t>(p)]; ++slot) {
      if (d.reserved_visible[static_cast<size_t>(p)][static_cast<size_t>(slot)] != 0) {
        continue;
      }
      const int cid = d.reserved[static_cast<size_t>(p)][static_cast<size_t>(slot)];
      if (cid >= 0 && cid < total) unseen[static_cast<size_t>(cid)] = 1;
    }
  }

  std::vector<int> seen;
  seen.reserve(static_cast<size_t>(total));
  for (int cid = 0; cid < total; ++cid) {
    if (!unseen[static_cast<size_t>(cid)]) seen.push_back(cid);
  }
  AnyMap out;
  out["seen_cards"] = std::any(std::move(seen));
  return out;
}

template <int NPlayers>
void SplendorV2BeliefTracker<NPlayers>::observe_public_event(
    int /*actor*/,
    ActionId /*action*/,
    const std::vector<PublicEvent>& events) {
  for (const auto& ev : events) {
    if (ev.first == "deck_flip" || ev.first == "reserved_card_bought") {
      const int cid = std::any_cast<int>(ev.second.at("card_id"));
      if (cid >= 0) seen_cards_.insert(cid);
    }
  }
}

template <int NPlayers>
void SplendorV2BeliefTracker<NPlayers>::randomize_unseen(
    IGameState& state, int observer, std::mt19937_64& rng) const {
  auto* s = dynamic_cast<SplendorV2State<NPlayers>*>(&state);
  if (!s) return;

  SplendorV2Data<NPlayers> data = s->persistent.data();
  const auto& cards = splendor_card_pool();
  const int total_cards = static_cast<int>(cards.size());

  static const std::string kReservedField("reserved");
  const auto& reserved_viz = viz::viz_get(state, kReservedField);
  std::unordered_set<int> observer_known;
  observer_known.reserve(static_cast<size_t>(Cfg::kPlayers * 3));
  auto is_visible_to_observer = [&](int p, int slot) -> bool {
    const std::vector<int> idx_slot{p, slot};
    const std::size_t base = viz::flat_offset_data_only(reserved_viz.shape, idx_slot);
    return reserved_viz.data[base + static_cast<std::size_t>(observer)] != 0;
  };
  for (int p = 0; p < Cfg::kPlayers; ++p) {
    for (int slot = 0; slot < data.reserved_size[p]; ++slot) {
      if (is_visible_to_observer(p, slot)) {
        const int cid = data.reserved[p][static_cast<size_t>(slot)];
        if (cid >= 0 && cid < total_cards) observer_known.insert(cid);
      }
    }
  }

  std::array<std::vector<int>, 3> unseen_by_tier{};
  for (int cid = 0; cid < total_cards; ++cid) {
    if (seen_cards_.count(cid) != 0) continue;
    if (observer_known.count(cid) != 0) continue;
    const int tier_idx = cards[static_cast<size_t>(cid)].tier - 1;
    if (tier_idx >= 0 && tier_idx < 3) {
      unseen_by_tier[static_cast<size_t>(tier_idx)].push_back(cid);
    }
  }

  for (int t = 0; t < 3; ++t) {
    std::shuffle(unseen_by_tier[static_cast<size_t>(t)].begin(),
                 unseen_by_tier[static_cast<size_t>(t)].end(), rng);
  }

  std::array<size_t, 3> idx{0, 0, 0};
  for (int p = 0; p < Cfg::kPlayers; ++p) {
    for (int slot = 0; slot < data.reserved_size[p]; ++slot) {
      if (is_visible_to_observer(p, slot)) continue;
      const int tier_idx = data.reserved_tier[p][static_cast<size_t>(slot)];
      if (tier_idx < 0 || tier_idx >= 3) continue;
      auto& pool = unseen_by_tier[static_cast<size_t>(tier_idx)];
      auto& i = idx[static_cast<size_t>(tier_idx)];
      if (i >= pool.size()) {
        throw std::runtime_error(
            "SplendorV2BeliefTracker::randomize_unseen: unseen tier-" +
            std::to_string(tier_idx + 1) +
            " pool exhausted while dealing hidden reserves "
            "(tracker accounting disagrees with state)");
      }
      data.reserved[p][static_cast<size_t>(slot)] =
          static_cast<std::int16_t>(pool[i++]);
    }
  }

  for (int t = 0; t < 3; ++t) {
    auto& pool = unseen_by_tier[static_cast<size_t>(t)];
    auto& i = idx[static_cast<size_t>(t)];
    auto& deck = data.decks[static_cast<size_t>(t)];
    deck.clear();
    deck.reserve(pool.size() - i);
    for (; i < pool.size(); ++i) {
      deck.push_back(static_cast<std::int16_t>(pool[i]));
    }
    if (static_cast<int>(deck.size()) != data.deck_sizes[static_cast<size_t>(t)]) {
      throw std::runtime_error(
          "SplendorV2BeliefTracker::randomize_unseen: sampled tier-" +
          std::to_string(t + 1) + " deck has " + std::to_string(deck.size()) +
          " cards but public deck_sizes says " +
          std::to_string(data.deck_sizes[static_cast<size_t>(t)]));
    }
  }

  (void)rng;

  auto node = std::make_shared<SplendorV2PersistentNode<NPlayers>>();
  node->action_from_parent = -1;
  node->materialized = std::make_shared<const SplendorV2Data<NPlayers>>(std::move(data));
  s->persistent = SplendorV2PersistentState<NPlayers>(node);
  s->undo_stack.clear();
}

template <int NPlayers>
AnyMap SplendorV2BeliefTracker<NPlayers>::serialize() const {
  AnyMap out;
  std::vector<int> seen(seen_cards_.begin(), seen_cards_.end());
  std::sort(seen.begin(), seen.end());
  out["seen_cards"] = seen;
  out["initialized"] = initialized_;
  return out;
}

template class SplendorV2FeatureEncoder<2>;
template class SplendorV2FeatureEncoder<3>;
template class SplendorV2FeatureEncoder<4>;
template class SplendorV2TokenEncoder<2>;
template class SplendorV2TokenEncoder<3>;
template class SplendorV2TokenEncoder<4>;
template class SplendorV2BeliefTracker<2>;
template class SplendorV2BeliefTracker<3>;
template class SplendorV2BeliefTracker<4>;

}  // namespace board_ai::splendor_v2
