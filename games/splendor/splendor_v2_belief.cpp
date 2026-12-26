#include "splendor_v2_belief.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../../engine/core/belief_sequence.h"
#include "../../engine/core/masked_state.h"
#include "../../engine/core/viz_runtime.h"
#include "splendor_v2_net_adapter.h"

namespace board_ai::splendor_v2 {

namespace {

int any_int(const std::any& a, const char* ctx) {
  if (a.type() == typeid(int)) return std::any_cast<int>(a);
  if (a.type() == typeid(std::int64_t)) {
    return static_cast<int>(std::any_cast<std::int64_t>(a));
  }
  throw std::invalid_argument(std::string(ctx) + ": expected int");
}

constexpr int kSlotMetaInts = 1 + 1 + 1 + 1 + 1 + kTokenTypes + kTokenTypes +
                              kColorCount + kColorCount + kColorCount;  // 32
constexpr int kTurnRecordInts = 1 + 1 + kTokenTypes + kColorCount + kTokenTypes +
                                1 + 1 + 1 + 1 + 1;  // 24

template <int NPlayers>
std::vector<int> pack_slot_meta(
    const std::array<std::array<SplendorV2ReserveSlotMeta, 3>, NPlayers>& sm) {
  std::vector<int> out;
  out.reserve(static_cast<std::size_t>(NPlayers * 3 * kSlotMetaInts));
  for (int p = 0; p < NPlayers; ++p) {
    for (int s = 0; s < 3; ++s) {
      const auto& m = sm[static_cast<std::size_t>(p)][static_cast<size_t>(s)];
      out.push_back(m.active);
      out.push_back(m.is_blind);
      out.push_back(m.tier);
      out.push_back(m.turn_reserved);
      out.push_back(m.turns_since_reserved);
      for (int v : m.gems_taken_after) out.push_back(v);
      for (int v : m.gems_returned_after) out.push_back(v);
      for (int v : m.bank_passed_after) out.push_back(v);
      for (int v : m.bonuses_bought_after) out.push_back(v);
      for (int v : m.gold_saved_color_after) out.push_back(v);
    }
  }
  return out;
}

template <int NPlayers>
void unpack_slot_meta(
    const std::vector<int>& flat,
    std::array<std::array<SplendorV2ReserveSlotMeta, 3>, NPlayers>& sm) {
  if (flat.size() != static_cast<std::size_t>(NPlayers * 3 * kSlotMetaInts)) {
    throw std::invalid_argument("SplendorV2BeliefTracker: slot_meta wrong size");
  }
  std::size_t at = 0;
  for (int p = 0; p < NPlayers; ++p) {
    for (int s = 0; s < 3; ++s) {
      auto& m = sm[static_cast<std::size_t>(p)][static_cast<size_t>(s)];
      m.active = flat[at++];
      m.is_blind = flat[at++];
      m.tier = flat[at++];
      m.turn_reserved = flat[at++];
      m.turns_since_reserved = flat[at++];
      for (int& v : m.gems_taken_after) v = flat[at++];
      for (int& v : m.gems_returned_after) v = flat[at++];
      for (int& v : m.bank_passed_after) v = flat[at++];
      for (int& v : m.bonuses_bought_after) v = flat[at++];
      for (int& v : m.gold_saved_color_after) v = flat[at++];
    }
  }
}

template <int NPlayers>
std::vector<int> pack_turn_history(
    const std::array<std::deque<SplendorV2TurnRecord>, NPlayers>& hist) {
  std::vector<int> out;
  for (int p = 0; p < NPlayers; ++p) {
    const auto& dq = hist[static_cast<std::size_t>(p)];
    out.push_back(static_cast<int>(dq.size()));
    for (const auto& r : dq) {
      out.push_back(r.turn_idx);
      out.push_back(r.action_kind);
      for (int v : r.gems_taken) out.push_back(v);
      for (int v : r.bank_passed) out.push_back(v);
      for (int v : r.gems_returned) out.push_back(v);
      out.push_back(r.bought_bonus);
      out.push_back(r.tier);
      out.push_back(r.bought_from_reserve);
      out.push_back(r.voluntary_gold_saved_color);
      out.push_back(r.claimed_noble);
    }
  }
  return out;
}

template <int NPlayers>
void unpack_turn_history(
    const std::vector<int>& flat,
    std::array<std::deque<SplendorV2TurnRecord>, NPlayers>& hist) {
  std::size_t at = 0;
  for (int p = 0; p < NPlayers; ++p) {
    auto& dq = hist[static_cast<std::size_t>(p)];
    dq.clear();
    if (at >= flat.size()) {
      throw std::invalid_argument("SplendorV2BeliefTracker: turn_history truncated");
    }
    const int count = flat[at++];
    if (count < 0 || count > kSplendorV2MaxTurnHistory ||
        at + static_cast<std::size_t>(count * kTurnRecordInts) > flat.size()) {
      throw std::invalid_argument("SplendorV2BeliefTracker: turn_history bad count");
    }
    for (int i = 0; i < count; ++i) {
      SplendorV2TurnRecord r{};
      r.turn_idx = flat[at++];
      r.action_kind = flat[at++];
      for (int& v : r.gems_taken) v = flat[at++];
      for (int& v : r.bank_passed) v = flat[at++];
      for (int& v : r.gems_returned) v = flat[at++];
      r.bought_bonus = flat[at++];
      r.tier = flat[at++];
      r.bought_from_reserve = flat[at++];
      r.voluntary_gold_saved_color = flat[at++];
      r.claimed_noble = flat[at++];
      dq.push_back(r);
    }
  }
  if (at != flat.size()) {
    throw std::invalid_argument("SplendorV2BeliefTracker: turn_history trailing ints");
  }
}

class TierPoolEvaluator final : public IBeliefEvaluator {
 public:
  TierPoolEvaluator(const IBeliefEvaluator& inner,
                    const BeliefSequenceLayout& layout,
                    const std::array<std::vector<int>, 3>& unseen_by_tier,
                    std::vector<int> need_by_seg)
      : inner_(inner),
        classes_(layout.classes),
        segments_(layout.segments),
        pdim_(belief_sequence::prefix_dim(layout)),
        need_by_seg_(std::move(need_by_seg)) {
    for (int t = 0; t < 3; ++t) {
      in_tier_[static_cast<std::size_t>(t)].assign(
          static_cast<std::size_t>(classes_), 0);
      for (int c : unseen_by_tier[static_cast<std::size_t>(t)]) {
        if (c >= 0 && c < classes_) {
          in_tier_[static_cast<std::size_t>(t)][static_cast<std::size_t>(c)] = 1;
        }
      }
    }
  }

  bool evaluate(const std::vector<float>& features,
                std::vector<float>* logits) const override {
    return inner_.evaluate(features, logits);
  }

  void evaluate_steps(const std::vector<float>& features,
                      const std::vector<float>& prefixes,
                      int rows,
                      std::vector<float>* logits) const override {
    inner_.evaluate_steps(features, prefixes, rows, logits);
    if (static_cast<int>(logits->size()) != rows * classes_) return;
    constexpr float kNegInf = -std::numeric_limits<float>::infinity();
    for (int r = 0; r < rows; ++r) {
      const float* pref = prefixes.data() + static_cast<std::size_t>(r) * pdim_;
      int seg = segments_ - 1;
      for (int s = 0; s < segments_; ++s) {
        if (pref[segments_ * classes_ + s] > 0.5f) {
          seg = s;
          break;
        }
      }
      const int tier = seg % 3;
      const float* seg_chosen = pref + seg * classes_;
      const auto& pool_mask = in_tier_[static_cast<std::size_t>(tier)];
      int chosen = 0;
      int last = -1;
      for (int c = 0; c < classes_; ++c) {
        if (seg_chosen[c] > 0.5f) {
          ++chosen;
          last = c;
        }
      }
      const int need = need_by_seg_[static_cast<std::size_t>(seg)] - chosen;
      float* z = logits->data() + static_cast<std::size_t>(r) * classes_;
      int above = 0;
      for (int c = classes_ - 1; c >= 0; --c) {
        bool taken_other = false;
        for (int s = 0; s < segments_; ++s) {
          if (s != seg && pref[s * classes_ + c] > 0.5f) {
            taken_other = true;
            break;
          }
        }
        const bool in_seg =
            (pool_mask[static_cast<std::size_t>(c)] != 0) && !taken_other;
        if (c <= last || !in_seg || above < need - 1) z[c] = kNegInf;
        if (in_seg) ++above;
      }
    }
  }

 private:
  const IBeliefEvaluator& inner_;
  int classes_;
  int segments_;
  int pdim_;
  std::array<std::vector<std::uint8_t>, 3> in_tier_{};
  std::vector<int> need_by_seg_{};
};

}  // namespace

template <int NPlayers>
int compute_voluntary_gold_saved_color(
    const SplendorV2Data<NPlayers>& db, int player, int cid, int pay_mode) {
  if (pay_mode < 1 || pay_mode > kColorCount) return -1;
  if (player < 0 || player >= NPlayers) return -1;
  const auto& cards = splendor_card_pool();
  if (cid < 0 || cid >= static_cast<int>(cards.size())) return -1;
  const auto& card = cards[static_cast<std::size_t>(cid)];

  std::array<int, kColorCount> use_gem{};
  int mandatory_gold = 0;
  for (int c = 0; c < kColorCount; ++c) {
    const int need =
        std::max(0, static_cast<int>(card.cost[static_cast<std::size_t>(c)]) -
                        static_cast<int>(db.player_bonuses[player][c]));
    use_gem[static_cast<std::size_t>(c)] =
        std::min(need, static_cast<int>(db.player_gems[player][c]));
    mandatory_gold += need - use_gem[static_cast<std::size_t>(c)];
  }
  const int spare_gold = static_cast<int>(db.player_gems[player][5]) - mandatory_gold;
  const int cand = pay_mode - 1;
  if (spare_gold >= 1 && use_gem[static_cast<std::size_t>(cand)] >= 1) {
    return cand;
  }
  return -1;
}

template <int NPlayers>
std::array<std::vector<int>, 3> compute_unseen_by_tier(
    const SplendorV2State<NPlayers>& st,
    int observer,
    const std::unordered_set<int>* tracker_seen,
    bool by_truth) {
  const auto& d = st.persistent.data();
  const auto& cards = splendor_card_pool();
  const int total_cards = static_cast<int>(cards.size());
  std::array<std::vector<int>, 3> unseen_by_tier{};

  if (by_truth) {
    std::vector<std::uint8_t> in_unseen(static_cast<std::size_t>(total_cards), 0);
    for (int t = 0; t < 3; ++t) {
      for (int cid : d.decks[static_cast<std::size_t>(t)]) {
        if (cid >= 0 && cid < total_cards) {
          in_unseen[static_cast<std::size_t>(cid)] = 1;
        }
      }
    }
    static const std::string kReservedField("reserved");
    const auto& reserved_viz = viz::viz_get(st, kReservedField);
    auto is_visible_to_observer = [&](int p, int slot) -> bool {
      const std::vector<int> idx_slot{p, slot};
      const std::size_t base = viz::flat_offset_data_only(reserved_viz.shape, idx_slot);
      return reserved_viz.data[base + static_cast<std::size_t>(observer)] != 0;
    };
    for (int p = 0; p < NPlayers; ++p) {
      for (int slot = 0; slot < d.reserved_size[p]; ++slot) {
        if (is_visible_to_observer(p, slot)) continue;
        const int cid = d.reserved[p][static_cast<size_t>(slot)];
        if (cid >= 0 && cid < total_cards) {
          in_unseen[static_cast<std::size_t>(cid)] = 1;
        }
      }
    }
    for (int cid = 0; cid < total_cards; ++cid) {
      if (!in_unseen[static_cast<std::size_t>(cid)]) continue;
      const int tier_idx = cards[static_cast<std::size_t>(cid)].tier - 1;
      if (tier_idx >= 0 && tier_idx < 3) {
        unseen_by_tier[static_cast<std::size_t>(tier_idx)].push_back(cid);
      }
    }
    return unseen_by_tier;
  }

  std::vector<std::uint8_t> known(static_cast<std::size_t>(total_cards), 0);
  if (tracker_seen) {
    for (int cid : *tracker_seen) {
      if (cid >= 0 && cid < total_cards) known[static_cast<std::size_t>(cid)] = 1;
    }
  }
  for (int t = 0; t < 3; ++t) {
    for (int slot = 0; slot < d.tableau_size[t]; ++slot) {
      const int cid = d.tableau[t][static_cast<std::size_t>(slot)];
      if (cid >= 0 && cid < total_cards) known[static_cast<std::size_t>(cid)] = 1;
    }
  }
  if (d.stage == static_cast<std::int8_t>(SplendorV2TurnStage::kChoosePayment) &&
      d.pending_buy_cid >= 0 && d.pending_buy_cid < total_cards) {
    known[static_cast<std::size_t>(d.pending_buy_cid)] = 1;
  }
  for (int p = 0; p < NPlayers; ++p) {
    for (int slot = 0; slot < d.reserved_size[p]; ++slot) {
      if (p == observer || d.reserved_visible[p][static_cast<std::size_t>(slot)] != 0) {
        const int cid = d.reserved[p][static_cast<std::size_t>(slot)];
        if (cid >= 0 && cid < total_cards) {
          known[static_cast<std::size_t>(cid)] = 1;
        }
      }
    }
  }
  for (int cid = 0; cid < total_cards; ++cid) {
    if (known[static_cast<std::size_t>(cid)]) continue;
    const int tier_idx = cards[static_cast<std::size_t>(cid)].tier - 1;
    if (tier_idx >= 0 && tier_idx < 3) {
      unseen_by_tier[static_cast<std::size_t>(tier_idx)].push_back(cid);
    }
  }
  return unseen_by_tier;
}

template <int NPlayers>
void SplendorV2BeliefTracker<NPlayers>::init(
    IGameState& state, int /*perspective*/, const AnyMap& payload) {
  seen_cards_.clear();
  player_turn_count_.fill(0);
  for (int p = 0; p < NPlayers; ++p) {
    slot_meta_[static_cast<std::size_t>(p)] = {};
    turn_history_[static_cast<std::size_t>(p)].clear();
  }
  samples_.reset();
  samples_observer_ = -1;
  samples_state_ = 0;
  initialized_ = true;

  if (auto ptc_it = payload.find("player_turn_count"); ptc_it != payload.end()) {
    const auto v = any_int_list(ptc_it->second, "SplendorV2BeliefTracker::init player_turn_count");
    if (v.size() != static_cast<std::size_t>(NPlayers)) {
      throw std::invalid_argument("SplendorV2BeliefTracker::init: player_turn_count wrong size");
    }
    for (int p = 0; p < NPlayers; ++p) {
      player_turn_count_[static_cast<std::size_t>(p)] = v[static_cast<std::size_t>(p)];
    }
  }
  if (auto sm_it = payload.find("slot_meta"); sm_it != payload.end()) {
    unpack_slot_meta<NPlayers>(
        any_int_list(sm_it->second, "SplendorV2BeliefTracker::init slot_meta"),
        slot_meta_);
  }
  if (auto th_it = payload.find("turn_history"); th_it != payload.end()) {
    unpack_turn_history<NPlayers>(
        any_int_list(th_it->second, "SplendorV2BeliefTracker::init turn_history"),
        turn_history_);
  }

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

  std::vector<char> unseen(static_cast<std::size_t>(total), 0);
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
  out["player_turn_count"] = std::any(
      std::vector<int>(player_turn_count_.begin(), player_turn_count_.end()));
  out["slot_meta"] = std::any(pack_slot_meta<NPlayers>(slot_meta_));
  out["turn_history"] = std::any(pack_turn_history<NPlayers>(turn_history_));
  return out;
}

template <int NPlayers>
void SplendorV2BeliefTracker<NPlayers>::observe_public_event(
    int /*actor*/,
    ActionId /*action*/,
    const std::vector<PublicEvent>& events) {
  const auto& cards = splendor_card_pool();
  const int total_cards = static_cast<int>(cards.size());

  for (const auto& ev : events) {
    if (ev.first == "deck_flip" || ev.first == "reserved_card_bought") {
      const int cid = any_int(ev.second.at("card_id"), "SplendorV2BeliefTracker card_id");
      if (cid >= 0 && cid < total_cards) seen_cards_.insert(cid);
      continue;
    }
    if (ev.first != "public_action") continue;

    const auto& pl = ev.second;
    const int p = any_int(pl.at("actor"), "public_action.actor");
    if (p < 0 || p >= NPlayers) continue;
    const auto pu = static_cast<std::size_t>(p);
    const int stage_before = any_int(pl.at("stage_before"), "public_action.stage_before");
    const int act = any_int(pl.at("action"), "public_action.action");
    const auto gems_gained = any_int_list(pl.at("gems_gained"), "public_action.gems_gained");
    const auto gems_lost = any_int_list(pl.at("gems_lost"), "public_action.gems_lost");
    const auto bank_before = any_int_list(pl.at("bank_before"), "public_action.bank_before");
    const int bought_cid = any_int(pl.at("bought_cid"), "public_action.bought_cid");
    const int bought_from_reserve_slot =
        any_int(pl.at("bought_from_reserve_slot"), "public_action.bought_from_reserve_slot");
    const int voluntary_gold_saved_color =
        any_int(pl.at("voluntary_gold_saved_color"), "public_action.voluntary_gold_saved_color");
    const int reserve_faceup_cid =
        any_int(pl.at("reserve_faceup_cid"), "public_action.reserve_faceup_cid");
    const int reserve_deck_tier =
        any_int(pl.at("reserve_deck_tier"), "public_action.reserve_deck_tier");
    const int new_reserve_slot =
        any_int(pl.at("new_reserve_slot"), "public_action.new_reserve_slot");

    if (reserve_faceup_cid >= 0 && reserve_faceup_cid < total_cards) {
      seen_cards_.insert(reserve_faceup_cid);
    }
    if (bought_cid >= 0 && bought_cid < total_cards) {
      seen_cards_.insert(bought_cid);
    }

    auto& slots = slot_meta_[pu];
    auto& hist = turn_history_[pu];

    if (stage_before == static_cast<int>(SplendorV2TurnStage::kNormal)) {
      SplendorV2TurnRecord rec{};
      rec.turn_idx = player_turn_count_[pu]++;

      for (int s = 0; s < 3; ++s) {
        if (slots[static_cast<std::size_t>(s)].active) {
          slots[static_cast<std::size_t>(s)].turns_since_reserved += 1;
        }
      }

      if (act >= Cfg::kBuyReservedOffset &&
          act < Cfg::kBuyReservedOffset + Cfg::kBuyReservedCount) {
        const int rslot = act - Cfg::kBuyReservedOffset;
        if (rslot >= 0 && rslot < 3 && slots[static_cast<std::size_t>(rslot)].active) {
          slots[static_cast<std::size_t>(rslot)].is_blind = 0;
        }
        rec.action_kind = static_cast<int>(SplendorV2PublicActionKind::kBuyCard);
      } else if (act >= Cfg::kBuyFaceupOffset &&
                 act < Cfg::kBuyFaceupOffset + Cfg::kBuyFaceupCount) {
        rec.action_kind = static_cast<int>(SplendorV2PublicActionKind::kBuyCard);
      } else if (act >= Cfg::kTakeThreeOffset &&
                 act < Cfg::kChooseNobleOffset) {
        const bool is_two_same =
            (act >= Cfg::kTakeTwoSameOffset &&
             act < Cfg::kTakeTwoSameOffset + Cfg::kTakeTwoSameCount);
        rec.action_kind = static_cast<int>(
            is_two_same ? SplendorV2PublicActionKind::kTakeTwoSame
                        : SplendorV2PublicActionKind::kTakeDiff);
        for (int t = 0; t < kTokenTypes && t < static_cast<int>(gems_gained.size()); ++t) {
          rec.gems_taken[static_cast<std::size_t>(t)] = gems_gained[static_cast<std::size_t>(t)];
        }
        for (int c = 0; c < kColorCount && c < static_cast<int>(bank_before.size()); ++c) {
          const int gained_c =
              (c < static_cast<int>(gems_gained.size())) ? gems_gained[static_cast<std::size_t>(c)] : 0;
          rec.bank_passed[static_cast<std::size_t>(c)] =
              (bank_before[static_cast<std::size_t>(c)] > 0 && gained_c == 0) ? 1 : 0;
        }
        for (int s = 0; s < 3; ++s) {
          auto& sm = slots[static_cast<std::size_t>(s)];
          if (!sm.active) continue;
          for (int t = 0; t < kTokenTypes; ++t) {
            sm.gems_taken_after[static_cast<std::size_t>(t)] +=
                rec.gems_taken[static_cast<std::size_t>(t)];
          }
          for (int c = 0; c < kColorCount; ++c) {
            sm.bank_passed_after[static_cast<std::size_t>(c)] +=
                rec.bank_passed[static_cast<std::size_t>(c)];
          }
        }
      } else if ((act >= Cfg::kReserveFaceupOffset &&
                  act < Cfg::kReserveFaceupOffset + Cfg::kReserveFaceupCount) ||
                 (act >= Cfg::kReserveDeckOffset &&
                  act < Cfg::kReserveDeckOffset + Cfg::kReserveDeckCount)) {
        const bool from_deck = (reserve_deck_tier >= 0);
        rec.action_kind = static_cast<int>(
            from_deck ? SplendorV2PublicActionKind::kReserveDeck
                      : SplendorV2PublicActionKind::kReserveFaceup);
        for (int t = 0; t < kTokenTypes && t < static_cast<int>(gems_gained.size()); ++t) {
          rec.gems_taken[static_cast<std::size_t>(t)] = gems_gained[static_cast<std::size_t>(t)];
        }
        int r_tier = reserve_deck_tier;
        if (r_tier < 0 && reserve_faceup_cid >= 0 && reserve_faceup_cid < total_cards) {
          r_tier = cards[static_cast<std::size_t>(reserve_faceup_cid)].tier - 1;
        }
        rec.tier = r_tier;
        for (int s = 0; s < 3; ++s) {
          auto& sm = slots[static_cast<std::size_t>(s)];
          if (!sm.active) continue;
          for (int t = 0; t < kTokenTypes; ++t) {
            sm.gems_taken_after[static_cast<std::size_t>(t)] +=
                rec.gems_taken[static_cast<std::size_t>(t)];
          }
        }
        if (new_reserve_slot >= 0 && new_reserve_slot < 3) {
          SplendorV2ReserveSlotMeta created{};
          created.active = 1;
          created.is_blind = from_deck ? 1 : 0;
          created.tier = r_tier;
          created.turn_reserved = rec.turn_idx;
          created.turns_since_reserved = 0;
          slots[static_cast<std::size_t>(new_reserve_slot)] = created;
        }
      }

      if (static_cast<int>(hist.size()) >= kSplendorV2MaxTurnHistory) {
        hist.pop_front();
      }
      hist.push_back(rec);
    } else {
      if (hist.empty()) {
        SplendorV2TurnRecord fallback{};
        fallback.turn_idx = player_turn_count_[pu]++;
        hist.push_back(fallback);
      }
      auto& rec = hist.back();

      if (stage_before == static_cast<int>(SplendorV2TurnStage::kChoosePayment)) {
        if (bought_from_reserve_slot >= 0 && bought_from_reserve_slot < 3) {
          for (int i = bought_from_reserve_slot + 1; i < 3; ++i) {
            slots[static_cast<std::size_t>(i - 1)] = slots[static_cast<std::size_t>(i)];
          }
          slots[2] = SplendorV2ReserveSlotMeta{};
        }
        if (bought_cid >= 0 && bought_cid < total_cards) {
          const auto& card = cards[static_cast<std::size_t>(bought_cid)];
          rec.action_kind = static_cast<int>(SplendorV2PublicActionKind::kBuyCard);
          rec.bought_bonus = card.bonus;
          rec.tier = card.tier - 1;
          rec.bought_from_reserve = (bought_from_reserve_slot >= 0) ? 1 : 0;
          rec.voluntary_gold_saved_color = voluntary_gold_saved_color;
          for (int s = 0; s < 3; ++s) {
            auto& sm = slots[static_cast<std::size_t>(s)];
            if (!sm.active) continue;
            if (card.bonus >= 0 && card.bonus < kColorCount) {
              sm.bonuses_bought_after[static_cast<std::size_t>(card.bonus)] += 1;
            }
            if (voluntary_gold_saved_color >= 0 && voluntary_gold_saved_color < kColorCount) {
              sm.gold_saved_color_after[static_cast<std::size_t>(voluntary_gold_saved_color)] += 1;
            }
          }
        }
      } else if (stage_before == static_cast<int>(SplendorV2TurnStage::kReturnTokens)) {
        for (int t = 0; t < kTokenTypes && t < static_cast<int>(gems_lost.size()); ++t) {
          const int lost_t = gems_lost[static_cast<std::size_t>(t)];
          rec.gems_returned[static_cast<std::size_t>(t)] += lost_t;
          for (int s = 0; s < 3; ++s) {
            if (slots[static_cast<std::size_t>(s)].active) {
              slots[static_cast<std::size_t>(s)]
                  .gems_returned_after[static_cast<std::size_t>(t)] += lost_t;
            }
          }
        }
      } else if (stage_before == static_cast<int>(SplendorV2TurnStage::kChooseNoble)) {
        rec.claimed_noble = 1;
      }
    }
  }
}

template <int NPlayers>
void SplendorV2BeliefTracker<NPlayers>::prepare_for_root(
    const IGameState& root_state,
    int root_player,
    const IBeliefFeatureExtractor* extractor,
    const IBeliefEvaluator* evaluator) {
  samples_.reset();
  samples_observer_ = -1;
  samples_state_ = 0;
  if (!extractor || !evaluator || root_player < 0 || root_player >= NPlayers) {
    return;
  }
  const BeliefSequenceLayout layout = extractor->sequence_layout();
  if (layout.classes != kSplendorV2BeliefClasses ||
      layout.segments != kBeliefSegments) {
    throw std::logic_error(
        "SplendorV2BeliefTracker: unexpected belief sequence layout");
  }
  const auto* st = dynamic_cast<const SplendorV2State<NPlayers>*>(&root_state);
  if (!st) return;
  const auto& d = st->persistent.data();

  std::vector<int> need_by_seg(static_cast<std::size_t>(kBeliefSegments), 0);
  int total_need = 0;
  for (int rel = 1; rel <= kOtherSeats; ++rel) {
    const int p = (root_player + rel) % NPlayers;
    for (int slot = 0; slot < d.reserved_size[p]; ++slot) {
      if (d.reserved_visible[p][static_cast<std::size_t>(slot)] != 0) continue;
      const int tier_idx = d.reserved_tier[p][static_cast<std::size_t>(slot)];
      if (tier_idx >= 0 && tier_idx < 3) {
        const int seg = (rel - 1) * 3 + tier_idx;
        need_by_seg[static_cast<std::size_t>(seg)] += 1;
        total_need += 1;
      }
    }
  }
  if (total_need <= 0) return;

  const auto unseen_by_tier = compute_unseen_by_tier<NPlayers>(
      *st, root_player, &seen_cards_, /*by_truth=*/false);

  std::vector<float> features;
  if (!extractor->extract_from_state(root_state, root_player, this, &features)) {
    throw std::logic_error(
        "SplendorV2BeliefTracker: belief features have the wrong size");
  }

  belief_sequence::Problem problem;
  problem.pool.assign(static_cast<std::size_t>(kSplendorV2BeliefClasses), 0);
  for (int t = 0; t < 3; ++t) {
    for (int c : unseen_by_tier[static_cast<std::size_t>(t)]) {
      problem.pool[static_cast<std::size_t>(c)] = 1;
    }
  }
  problem.sizes = need_by_seg;

  TierPoolEvaluator tier_eval(
      *evaluator, layout, unseen_by_tier, std::move(need_by_seg));
  const StateHash64 hash = root_state.state_hash_for_perspective(root_player);
  std::mt19937_64 rng(static_cast<std::uint64_t>(hash) ^ 0x53504c5632424c46ULL);
  auto raw_hands = belief_sequence::sample(
      layout, problem, features, tier_eval, kSplendorV2BeliefSamples, rng);

  auto samples = std::make_shared<std::vector<TierSample>>(raw_hands.size());
  for (std::size_t i = 0; i < raw_hands.size(); ++i) {
    for (int seg = 0; seg < kBeliefSegments; ++seg) {
      (*samples)[i][static_cast<std::size_t>(seg)] =
          std::move(raw_hands[i][static_cast<std::size_t>(seg)]);
    }
  }
  samples_ = std::move(samples);
  samples_observer_ = root_player;
  samples_state_ = hash;
}

template <int NPlayers>
void SplendorV2BeliefTracker<NPlayers>::randomize_unseen(
    IGameState& state, int observer, std::mt19937_64& rng) const {
  auto* s = dynamic_cast<SplendorV2State<NPlayers>*>(&state);
  if (!s || observer < 0 || observer >= NPlayers) return;

  SplendorV2Data<NPlayers> data = s->persistent.data();
  static const std::string kReservedField("reserved");
  const auto& reserved_viz = viz::viz_get(state, kReservedField);
  auto is_visible_to_observer = [&](int p, int slot) -> bool {
    const std::vector<int> idx_slot{p, slot};
    const std::size_t base = viz::flat_offset_data_only(reserved_viz.shape, idx_slot);
    return reserved_viz.data[base + static_cast<std::size_t>(observer)] != 0;
  };

  auto unseen_by_tier =
      compute_unseen_by_tier<NPlayers>(*s, observer, &seen_cards_, /*by_truth=*/false);

  const bool learned = samples_observer_ == observer &&
                       samples_ && !samples_->empty() &&
                       state.state_hash_for_perspective(observer) == samples_state_;
  if (learned) {
    const std::size_t pick =
        std::uniform_int_distribution<std::size_t>(0, samples_->size() - 1)(rng);
    TierSample chosen_by_seg = (*samples_)[pick];
    for (int seg = 0; seg < kBeliefSegments; ++seg) {
      const int t = seg % 3;
      auto& chosen = chosen_by_seg[static_cast<std::size_t>(seg)];
      auto& pool = unseen_by_tier[static_cast<std::size_t>(t)];
      for (int c : chosen) {
        auto it = std::find(pool.begin(), pool.end(), c);
        if (it == pool.end()) {
          throw std::runtime_error(
              "SplendorV2BeliefTracker::randomize_unseen: sampled card not in unseen tier pool");
        }
        pool.erase(it);
      }
      std::shuffle(chosen.begin(), chosen.end(), rng);
    }
    for (int t = 0; t < 3; ++t) {
      std::shuffle(unseen_by_tier[static_cast<std::size_t>(t)].begin(),
                   unseen_by_tier[static_cast<std::size_t>(t)].end(), rng);
    }

    std::array<std::size_t, kBeliefSegments> c_idx{};
    for (int rel = 1; rel <= kOtherSeats; ++rel) {
      const int p = (observer + rel) % NPlayers;
      for (int slot = 0; slot < data.reserved_size[p]; ++slot) {
        if (is_visible_to_observer(p, slot)) continue;
        const int tier_idx = data.reserved_tier[p][static_cast<size_t>(slot)];
        if (tier_idx < 0 || tier_idx >= 3) continue;
        const int seg = (rel - 1) * 3 + tier_idx;
        auto& chosen = chosen_by_seg[static_cast<std::size_t>(seg)];
        auto& ci = c_idx[static_cast<std::size_t>(seg)];
        if (ci >= chosen.size()) {
          throw std::runtime_error(
              "SplendorV2BeliefTracker::randomize_unseen: sampled tier reserve size mismatch");
        }
        data.reserved[p][static_cast<size_t>(slot)] =
            static_cast<std::int16_t>(chosen[ci++]);
      }
    }

    for (int t = 0; t < 3; ++t) {
      auto& pool = unseen_by_tier[static_cast<std::size_t>(t)];
      auto& deck = data.decks[static_cast<size_t>(t)];
      deck.clear();
      deck.reserve(pool.size());
      for (int cid : pool) deck.push_back(static_cast<std::int16_t>(cid));
      if (static_cast<int>(deck.size()) != data.deck_sizes[static_cast<size_t>(t)]) {
        throw std::runtime_error(
            "SplendorV2BeliefTracker::randomize_unseen: learned deck size mismatch");
      }
    }
  } else {
    for (int t = 0; t < 3; ++t) {
      std::shuffle(unseen_by_tier[static_cast<size_t>(t)].begin(),
                   unseen_by_tier[static_cast<size_t>(t)].end(), rng);
    }

    std::array<std::size_t, 3> idx{0, 0, 0};
    for (int rel = 1; rel <= kOtherSeats; ++rel) {
      const int p = (observer + rel) % NPlayers;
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
  }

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
  out["seen_cards"] = std::move(seen);
  out["initialized"] = initialized_;
  out["player_turn_count"] =
      std::vector<int>(player_turn_count_.begin(), player_turn_count_.end());
  out["slot_meta"] = pack_slot_meta<NPlayers>(slot_meta_);
  out["turn_history"] = pack_turn_history<NPlayers>(turn_history_);
  return out;
}

namespace {

void write_turn_record_token(
    const SplendorV2TurnRecord& rec,
    const std::array<SplendorV2ReserveSlotMeta, 3>* cur_slots,
    int cur_reserved_size,
    const std::array<std::int8_t, 3>& cur_reserved_visible,
    float* tok) {
  tok[0] = 1.0f;
  if (cur_slots != nullptr) {
    for (int s = 0; s < 3; ++s) {
      const auto& sm = (*cur_slots)[static_cast<std::size_t>(s)];
      const bool cur_blind =
          (s < cur_reserved_size) &&
          (cur_reserved_visible[static_cast<std::size_t>(s)] == 0) &&
          sm.active && sm.is_blind;
      tok[1 + s] = (cur_blind && sm.turn_reserved >= 0 &&
                    sm.turn_reserved < rec.turn_idx)
                       ? 1.0f
                       : 0.0f;
    }
  }

  const auto kind = static_cast<SplendorV2PublicActionKind>(rec.action_kind);
  switch (kind) {
    case SplendorV2PublicActionKind::kTakeDiff:
      tok[4] = 1.0f;
      break;
    case SplendorV2PublicActionKind::kTakeTwoSame:
      tok[5] = 1.0f;
      break;
    case SplendorV2PublicActionKind::kReserveFaceup:
      tok[6] = 1.0f;
      break;
    case SplendorV2PublicActionKind::kReserveDeck:
      tok[7] = 1.0f;
      break;
    case SplendorV2PublicActionKind::kBuyCard:
      tok[8] = 1.0f;
      break;
    case SplendorV2PublicActionKind::kNone:
      break;
  }

  for (int c = 0; c < kColorCount; ++c) {
    tok[9 + c] = std::min(1.0f, static_cast<float>(rec.gems_taken[static_cast<std::size_t>(c)]) / 2.0f);
  }
  tok[14] = std::min(1.0f, static_cast<float>(rec.gems_taken[5]));

  if (kind == SplendorV2PublicActionKind::kTakeDiff ||
      kind == SplendorV2PublicActionKind::kTakeTwoSame) {
    for (int c = 0; c < kColorCount; ++c) {
      tok[15 + c] = rec.bank_passed[static_cast<std::size_t>(c)] > 0 ? 1.0f : 0.0f;
    }
  } else if (kind == SplendorV2PublicActionKind::kBuyCard) {
    if (rec.bought_bonus >= 0 && rec.bought_bonus < kColorCount) {
      tok[15 + rec.bought_bonus] = 1.0f;
    }
  } else if (kind == SplendorV2PublicActionKind::kReserveFaceup ||
             kind == SplendorV2PublicActionKind::kReserveDeck) {
    if (rec.tier >= 0 && rec.tier < 3) {
      tok[15 + rec.tier] = 1.0f;
    }
  }

  for (int t = 0; t < kTokenTypes; ++t) {
    tok[20 + t] =
        std::min(1.0f, static_cast<float>(rec.gems_returned[static_cast<std::size_t>(t)]) / 3.0f);
  }

  if (rec.voluntary_gold_saved_color >= 0 &&
      rec.voluntary_gold_saved_color < kColorCount) {
    tok[26 + rec.voluntary_gold_saved_color] = 1.0f;
  }

  if (rec.tier >= 0 && rec.tier < 3) {
    const float tier_norm = static_cast<float>(rec.tier + 1) / 3.0f;
    tok[31] = (rec.bought_from_reserve != 0) ? -tier_norm : tier_norm;
  }
}

template <int NPlayers>
float compute_card_noble_signal(
    const SplendorV2Data<NPlayers>& d,
    const SplendorCard& card,
    int pid,
    const std::array<std::array<std::int8_t, kColorCount>, 12>& nobles) {
  if (card.bonus < 0 || card.bonus >= kColorCount) return 0.0f;
  const auto bcu = static_cast<std::size_t>(card.bonus);
  float noble_signal = 0.0f;
  for (int ni = 0; ni < d.nobles_size; ++ni) {
    const int nid = d.nobles[static_cast<std::size_t>(ni)];
    if (nid < 0 || nid >= static_cast<int>(nobles.size())) continue;
    const auto& req = nobles[static_cast<std::size_t>(nid)];
    if (d.player_bonuses[pid][bcu] >= req[bcu]) continue;
    noble_signal = std::max(noble_signal, 0.5f);
    bool completes = (d.player_bonuses[pid][bcu] + 1 >= req[bcu]);
    for (int col = 0; col < kColorCount && completes; ++col) {
      if (col == card.bonus) continue;
      if (d.player_bonuses[pid][static_cast<std::size_t>(col)] <
          req[static_cast<std::size_t>(col)]) {
        completes = false;
      }
    }
    if (completes) {
      return 1.0f;
    }
  }
  return noble_signal;
}

}  // namespace

template <int NPlayers>
void SplendorV2BeliefFeatureExtractor<NPlayers>::extract(
    const IGameState& masked_state,
    int perspective_player,
    const IBeliefTracker* tracker,
    std::vector<float>* out) const {
  static_assert(kBoardTokens == SplendorV2TokenEncoder<NPlayers>::kNumTokens);
  static_assert(SplendorV2TokenEncoder<NPlayers>::kTokenDim <= kTokenDim);
  const auto& st = checked_cast<SplendorV2State<NPlayers>>(masked_state);
  if (!out || perspective_player < 0 || perspective_player >= NPlayers) {
    throw std::invalid_argument("SplendorV2BeliefFeatureExtractor: invalid args");
  }
  const auto& d = st.persistent.data();
  const auto& cards = splendor_card_pool();
  const auto& nobles = splendor_nobles();
  const int me = perspective_player;

  out->assign(static_cast<std::size_t>(kFeatureDim), 0.0f);
  auto tok_ptr = [&](int idx) -> float* {
    return out->data() + static_cast<std::size_t>(idx) * kTokenDim;
  };

  const auto* spl_tracker =
      dynamic_cast<const SplendorV2BeliefTracker<NPlayers>*>(tracker);
  const auto unseen_by_tier = compute_unseen_by_tier<NPlayers>(
      st, me, spl_tracker ? &spl_tracker->seen_cards() : nullptr, /*by_truth=*/false);

  std::array<std::uint8_t, kSplendorV2BeliefClasses> in_unseen{};
  for (int t = 0; t < 3; ++t) {
    for (int cid : unseen_by_tier[static_cast<std::size_t>(t)]) {
      if (cid >= 0 && cid < kSplendorV2BeliefClasses) {
        in_unseen[static_cast<std::size_t>(cid)] = 1;
      }
    }
  }

  std::array<std::array<int, 3>, kOtherSeats> blind_by_tier{};
  std::array<int, 3> any_other_blind_by_tier{};
  for (int r = 0; r < kOtherSeats; ++r) {
    const int pid = (me + 1 + r) % NPlayers;
    for (int slot = 0; slot < d.reserved_size[pid]; ++slot) {
      if (d.reserved_visible[pid][static_cast<std::size_t>(slot)] != 0) continue;
      const int tier_idx = d.reserved_tier[pid][static_cast<std::size_t>(slot)];
      if (tier_idx >= 0 && tier_idx < 3) {
        blind_by_tier[static_cast<std::size_t>(r)][static_cast<std::size_t>(tier_idx)] += 1;
        any_other_blind_by_tier[static_cast<std::size_t>(tier_idx)] += 1;
      }
    }
  }

  std::array<std::uint8_t, kSplendorV2BeliefClasses> is_my_blind{};
  for (int slot = 0; slot < d.reserved_size[me]; ++slot) {
    if (d.reserved_visible[me][static_cast<std::size_t>(slot)] != 0) continue;
    const int cid = d.reserved[me][static_cast<std::size_t>(slot)];
    if (cid >= 0 && cid < kSplendorV2BeliefClasses) {
      is_my_blind[static_cast<std::size_t>(cid)] = 1;
    }
  }

  std::array<std::array<std::array<float, kColorCount>, 3>, kOtherSeats> aff_by_tier{};
  std::array<std::array<float, kColorCount>, kOtherSeats> aff_all{};
  if (spl_tracker != nullptr) {
    for (int r = 0; r < kOtherSeats; ++r) {
      const int pid = (me + 1 + r) % NPlayers;
      const auto& opp_slots = spl_tracker->slot_meta(pid);
      for (int s = 0; s < d.reserved_size[pid] && s < 3; ++s) {
        if (d.reserved_visible[pid][static_cast<std::size_t>(s)] != 0) continue;
        const auto& sm = opp_slots[static_cast<std::size_t>(s)];
        if (!sm.active) continue;
        const int tier_idx = d.reserved_tier[pid][static_cast<std::size_t>(s)];
        for (int col = 0; col < kColorCount; ++col) {
          const auto cu = static_cast<std::size_t>(col);
          const float v = 1.0f * static_cast<float>(sm.gems_taken_after[cu]) +
                          1.5f * static_cast<float>(sm.bonuses_bought_after[cu]) +
                          2.0f * static_cast<float>(sm.gold_saved_color_after[cu]) -
                          1.2f * static_cast<float>(sm.gems_returned_after[cu]) -
                          0.5f * static_cast<float>(sm.bank_passed_after[cu]);
          aff_all[static_cast<std::size_t>(r)][cu] += v;
          if (tier_idx >= 0 && tier_idx < 3) {
            aff_by_tier[static_cast<std::size_t>(r)][static_cast<std::size_t>(tier_idx)][cu] += v;
          }
        }
      }
    }
  }

  // [0..89] 90 per-card tokens
  for (int cid = 0; cid < kSplendorV2BeliefClasses; ++cid) {
    float* tok = tok_ptr(cid);
    const SplendorCard& card = cards[static_cast<std::size_t>(cid)];
    const int tier_idx = card.tier - 1;
    if (tier_idx >= 0 && tier_idx < 3) tok[tier_idx] = 1.0f;
    tok[3] = static_cast<float>(card.points) / 5.0f;
    if (card.bonus >= 0 && card.bonus < kColorCount) tok[4 + card.bonus] = 1.0f;
    for (int col = 0; col < kColorCount; ++col) {
      tok[9 + col] = static_cast<float>(card.cost[static_cast<std::size_t>(col)]) / 7.0f;
    }

    const bool unseen_c = in_unseen[static_cast<std::size_t>(cid)] != 0;
    tok[14] = unseen_c ? 1.0f : 0.0f;
    tok[15] = (unseen_c && tier_idx >= 0 && tier_idx < 3 &&
               any_other_blind_by_tier[static_cast<std::size_t>(tier_idx)] > 0)
                  ? 1.0f
                  : 0.0f;
    tok[16] = is_my_blind[static_cast<std::size_t>(cid)] != 0 ? 1.0f : 0.0f;

    if constexpr (NPlayers == 2) {
      const int opp = 1 - me;
      int shortfall_sum = 0;
      float dot_tier = 0.0f;
      float dot_all = 0.0f;
      for (int col = 0; col < kColorCount; ++col) {
        const auto cu = static_cast<std::size_t>(col);
        const int raw_cost = static_cast<int>(card.cost[cu]);
        const int need = std::max(0, raw_cost - static_cast<int>(d.player_bonuses[opp][cu]));
        const int miss = std::max(0, need - static_cast<int>(d.player_gems[opp][cu]));
        tok[17 + col] = static_cast<float>(need) / 7.0f;
        tok[22 + col] = static_cast<float>(miss) / 7.0f;
        shortfall_sum += miss;
        if (tier_idx >= 0 && tier_idx < 3) {
          dot_tier += (static_cast<float>(raw_cost) / 4.0f) *
                      aff_by_tier[0][static_cast<std::size_t>(tier_idx)][cu];
        }
        dot_all += (static_cast<float>(need) / 4.0f) * aff_all[0][cu];
      }
      const int after_gold =
          std::max(0, shortfall_sum - static_cast<int>(d.player_gems[opp][5]));
      tok[27] = static_cast<float>(after_gold) / 10.0f;
      tok[28] = (after_gold == 0) ? 1.0f : 0.0f;
      tok[29] = compute_card_noble_signal<NPlayers>(d, card, opp, nobles);
      tok[30] = std::tanh(0.25f * dot_tier);
      tok[31] = std::tanh(0.25f * dot_all);
    } else {
      // Multi-player (3p/4p): 5 floats per other seat r = 0..kOtherSeats-1 at tok[17 + 5*r .. 21 + 5*r]
      for (int r = 0; r < kOtherSeats; ++r) {
        const int pid = (me + 1 + r) % NPlayers;
        const int base = 17 + 5 * r;
        int shortfall_sum = 0;
        float dot_tier = 0.0f;
        for (int col = 0; col < kColorCount; ++col) {
          const auto cu = static_cast<std::size_t>(col);
          const int raw_cost = static_cast<int>(card.cost[cu]);
          const int need = std::max(0, raw_cost - static_cast<int>(d.player_bonuses[pid][cu]));
          const int miss = std::max(0, need - static_cast<int>(d.player_gems[pid][cu]));
          shortfall_sum += miss;
          if (tier_idx >= 0 && tier_idx < 3) {
            dot_tier += (static_cast<float>(raw_cost) / 4.0f) *
                        aff_by_tier[static_cast<std::size_t>(r)][static_cast<std::size_t>(tier_idx)][cu];
          }
        }
        const int after_gold =
            std::max(0, shortfall_sum - static_cast<int>(d.player_gems[pid][5]));
        tok[base + 0] =
            (unseen_c && tier_idx >= 0 && tier_idx < 3 &&
             blind_by_tier[static_cast<std::size_t>(r)][static_cast<std::size_t>(tier_idx)] > 0)
                ? 1.0f
                : 0.0f;
        tok[base + 1] = static_cast<float>(after_gold) / 10.0f;
        tok[base + 2] = (after_gold == 0) ? 1.0f : 0.0f;
        tok[base + 3] = compute_card_noble_signal<NPlayers>(d, card, pid, nobles);
        tok[base + 4] = std::tanh(0.25f * dot_tier);
      }
    }
  }

  // [90 .. 90+kBoardTokens-1] SplendorV2TokenEncoder<NPlayers> board tokens (30 floats padded to 32)
  static const SplendorV2TokenEncoder<NPlayers> kBoardTokenEncoder;
  std::vector<float> board_feats;
  board_feats.reserve(static_cast<std::size_t>(SplendorV2TokenEncoder<NPlayers>::kFeatureDim));
  kBoardTokenEncoder.encode_features(masked_state, perspective_player, tracker, &board_feats);
  for (int i = 0; i < kBoardTokens; ++i) {
    float* dst = tok_ptr(kCardTokens + i);
    const float* src =
        board_feats.data() +
        static_cast<std::size_t>(i) * SplendorV2TokenEncoder<NPlayers>::kTokenDim;
    std::copy(src, src + SplendorV2TokenEncoder<NPlayers>::kTokenDim, dst);
  }

  // 3 * kOtherSeats other-seat reserve-slot post-reserve behavioral summary tokens
  const int summary_base = kCardTokens + kBoardTokens;
  for (int r = 0; r < kOtherSeats; ++r) {
    const int pid = (me + 1 + r) % NPlayers;
    for (int s = 0; s < 3; ++s) {
      if (s >= d.reserved_size[pid]) continue;
      float* tok = tok_ptr(summary_base + r * 3 + s);
      const bool blind = (d.reserved_visible[pid][static_cast<std::size_t>(s)] == 0);
      const int tier_idx = d.reserved_tier[pid][static_cast<std::size_t>(s)];
      tok[0] = blind ? 1.0f : 0.0f;
      if (tier_idx >= 0 && tier_idx < 3) tok[1 + tier_idx] = 1.0f;
      if (spl_tracker != nullptr) {
        const auto& sm = spl_tracker->slot_meta(pid)[static_cast<std::size_t>(s)];
        if (sm.active) {
          tok[4] = std::min(1.0f, static_cast<float>(std::max(0, sm.turn_reserved)) / 30.0f);
          tok[5] = std::min(1.0f, static_cast<float>(std::max(0, sm.turns_since_reserved)) / 15.0f);
          for (int c = 0; c < kColorCount; ++c) {
            tok[6 + c] = std::min(1.0f, static_cast<float>(sm.gems_taken_after[static_cast<std::size_t>(c)]) / 8.0f);
          }
          tok[11] = std::min(1.0f, static_cast<float>(sm.gems_taken_after[5]) / 4.0f);
          for (int c = 0; c < kColorCount; ++c) {
            tok[12 + c] = std::min(1.0f, static_cast<float>(sm.gems_returned_after[static_cast<std::size_t>(c)]) / 4.0f);
            tok[17 + c] = std::min(1.0f, static_cast<float>(sm.bank_passed_after[static_cast<std::size_t>(c)]) / 8.0f);
            tok[22 + c] = std::min(1.0f, static_cast<float>(sm.bonuses_bought_after[static_cast<std::size_t>(c)]) / 5.0f);
            tok[27 + c] = std::min(1.0f, static_cast<float>(sm.gold_saved_color_after[static_cast<std::size_t>(c)]) / 3.0f);
          }
        }
      }
    }
  }

  // 12 * kOtherSeats recent other-seat full-turn action tokens (12 per seat, rel=1..kOtherSeats)
  // followed by 4 recent observer (me) full-turn action tokens
  if (spl_tracker != nullptr) {
    const int opp_hist_base = summary_base + kOppReserveSummaryTokens;
    for (int r = 0; r < kOtherSeats; ++r) {
      const int pid = (me + 1 + r) % NPlayers;
      const auto& opp_dq = spl_tracker->turn_history(pid);
      const auto& opp_slots = spl_tracker->slot_meta(pid);
      const int seat_hist_base = opp_hist_base + r * kOppHistoryPerSeat;
      for (int k = 0; k < kOppHistoryPerSeat && k < static_cast<int>(opp_dq.size()); ++k) {
        const auto& rec = opp_dq[opp_dq.size() - 1 - static_cast<std::size_t>(k)];
        write_turn_record_token(
            rec, &opp_slots, d.reserved_size[pid], d.reserved_visible[pid],
            tok_ptr(seat_hist_base + k));
      }
    }

    const int my_hist_base = opp_hist_base + kOppHistoryTokens;
    const auto& my_dq = spl_tracker->turn_history(me);
    const auto& my_slots = spl_tracker->slot_meta(me);
    for (int k = 0; k < kMyHistoryTokens && k < static_cast<int>(my_dq.size()); ++k) {
      const auto& rec = my_dq[my_dq.size() - 1 - static_cast<std::size_t>(k)];
      write_turn_record_token(
          rec, &my_slots, d.reserved_size[me], d.reserved_visible[me],
          tok_ptr(my_hist_base + k));
    }
  }
}

template <int NPlayers>
void SplendorV2BeliefLabelExtractor<NPlayers>::extract(
    const IGameState& truth_state,
    int observer,
    std::vector<std::vector<int>>* out_hand_counts,
    std::vector<int>* out_remaining,
    std::vector<int>* out_alive) const {
  const auto& st = checked_cast<SplendorV2State<NPlayers>>(truth_state);
  if (observer < 0 || observer >= NPlayers) {
    throw std::invalid_argument("SplendorV2BeliefLabelExtractor: observer out of range");
  }
  const auto& d = st.persistent.data();

  const auto unseen_by_tier =
      compute_unseen_by_tier<NPlayers>(st, observer, /*tracker_seen=*/nullptr, /*by_truth=*/true);

  out_remaining->assign(static_cast<std::size_t>(kSplendorV2BeliefClasses), 0);
  for (int t = 0; t < 3; ++t) {
    for (int cid : unseen_by_tier[static_cast<std::size_t>(t)]) {
      (*out_remaining)[static_cast<std::size_t>(cid)] = 1;
    }
  }

  out_hand_counts->assign(
      static_cast<std::size_t>(kBeliefSegments),
      std::vector<int>(static_cast<std::size_t>(kSplendorV2BeliefClasses), 0));
  out_alive->assign(static_cast<std::size_t>(kOtherSeats), 0);

  static const std::string kReservedField("reserved");
  const auto& reserved_viz = viz::viz_get(st, kReservedField);
  auto is_visible_to_observer = [&](int p, int slot) -> bool {
    const std::vector<int> idx_slot{p, slot};
    const std::size_t base = viz::flat_offset_data_only(reserved_viz.shape, idx_slot);
    return reserved_viz.data[base + static_cast<std::size_t>(observer)] != 0;
  };

  for (int rel = 1; rel <= kOtherSeats; ++rel) {
    const int opp = (observer + rel) % NPlayers;
    int hidden_opp_reserves = 0;
    for (int slot = 0; slot < d.reserved_size[opp]; ++slot) {
      if (is_visible_to_observer(opp, slot)) continue;
      const int cid = d.reserved[opp][static_cast<size_t>(slot)];
      const int tier_idx = d.reserved_tier[opp][static_cast<size_t>(slot)];
      if (cid < 0 || cid >= kSplendorV2BeliefClasses || tier_idx < 0 || tier_idx >= 3) {
        throw std::logic_error(
            "SplendorV2BeliefLabelExtractor: invalid opponent blind reserve");
      }
      if (!(*out_remaining)[static_cast<std::size_t>(cid)]) {
        throw std::logic_error(
            "SplendorV2BeliefLabelExtractor: hidden blind reserve outside unseen pool");
      }
      const int seg = (rel - 1) * 3 + tier_idx;
      (*out_hand_counts)[static_cast<std::size_t>(seg)][static_cast<std::size_t>(cid)] = 1;
      ++hidden_opp_reserves;
    }
    (*out_alive)[static_cast<std::size_t>(rel - 1)] = (hidden_opp_reserves > 0) ? 1 : 0;
  }
}

template int compute_voluntary_gold_saved_color<2>(
    const SplendorV2Data<2>&, int, int, int);
template int compute_voluntary_gold_saved_color<3>(
    const SplendorV2Data<3>&, int, int, int);
template int compute_voluntary_gold_saved_color<4>(
    const SplendorV2Data<4>&, int, int, int);
template std::array<std::vector<int>, 3> compute_unseen_by_tier<2>(
    const SplendorV2State<2>&, int, const std::unordered_set<int>*, bool);
template std::array<std::vector<int>, 3> compute_unseen_by_tier<3>(
    const SplendorV2State<3>&, int, const std::unordered_set<int>*, bool);
template std::array<std::vector<int>, 3> compute_unseen_by_tier<4>(
    const SplendorV2State<4>&, int, const std::unordered_set<int>*, bool);
template class SplendorV2BeliefTracker<2>;
template class SplendorV2BeliefTracker<3>;
template class SplendorV2BeliefTracker<4>;
template class SplendorV2BeliefFeatureExtractor<2>;
template class SplendorV2BeliefFeatureExtractor<3>;
template class SplendorV2BeliefFeatureExtractor<4>;
template class SplendorV2BeliefLabelExtractor<2>;
template class SplendorV2BeliefLabelExtractor<3>;
template class SplendorV2BeliefLabelExtractor<4>;

}  // namespace board_ai::splendor_v2
