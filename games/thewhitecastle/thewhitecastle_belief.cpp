#include "thewhitecastle_belief.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "../../engine/core/belief_sequence.h"
#include "../../engine/core/schema_hash.h"

namespace board_ai::thewhitecastle {

namespace {

inline std::size_t at(int i) noexcept { return static_cast<std::size_t>(i); }

inline float clamp01(float v) noexcept {
  return std::clamp(v, 0.0f, 1.0f);
}

template <typename Vec>
void fisher_yates_shuffle_local(Vec& vec, int n, std::mt19937_64& rng) {
  for (int i = n - 1; i > 0; --i) {
    const int j = static_cast<int>(rng() % static_cast<std::uint64_t>(i + 1));
    std::swap(vec[static_cast<std::size_t>(i)], vec[static_cast<std::size_t>(j)]);
  }
}

std::vector<int> any_to_int_vec_twc(const std::any& v) {
  if (const auto* p = std::any_cast<std::vector<int>>(&v)) return *p;
  if (const auto* p = std::any_cast<std::vector<std::int64_t>>(&v)) {
    std::vector<int> r;
    r.reserve(p->size());
    for (auto x : *p) r.push_back(static_cast<int>(x));
    return r;
  }
  return {};
}

struct UnknownLanternSlot {
  int player = 0;
  int slot_idx = 0;
  int group = 0;
};

struct TwcHiddenAnalysis {
  std::array<int, kTwcBeliefClasses> raw_pool{};
  std::array<int, kTwcBeliefSegments> sizes{};
  std::array<std::array<int, kTwcBeliefGroups>, kTwcBeliefSegments> seg_group_needs{};
  std::array<int, kTwcBeliefGroups> total_group_needs{};
  std::array<int, kTwcBeliefGroups> raw_by_group{};
  std::array<int, kTwcBeliefGroups> distinct_by_group{};

  std::array<std::uint8_t, kTwcBeliefClasses> exposed_room{};
  std::array<std::uint8_t, kTwcBeliefClasses> exposed_draft{};
  std::array<std::uint8_t, kTwcBeliefClasses> exposed_hand{};
  std::array<std::uint8_t, kTwcBeliefClasses> exposed_lantern{};

  std::array<std::vector<UnknownLanternSlot>, kTwcBeliefSegments> seg_slots{};
  int total_hidden_targets = 0;
};

// Inspect ONLY observer-visible public fields (safe on both truth and masked states).
TwcHiddenAnalysis analyze_twc_hidden(const TheWhiteCastleState& st, int observer) {
  TwcHiddenAnalysis out;
  const int n_players = std::clamp(st.num_players(), kMinPlayers, kMaxPlayers);

  for (int cls = 0; cls < kTwcBeliefClasses; ++cls) {
    out.raw_pool[at(cls)] = belief_class_pool_copies(cls, n_players);
  }
  auto consume_cls = [&](int cls) noexcept {
    if (cls >= 0 && cls < kTwcBeliefClasses && out.raw_pool[at(cls)] > 0) {
      --out.raw_pool[at(cls)];
    }
  };

  for (int cid : st.steward_slots) {
    if (cid > 0) {
      const int cls = card_to_belief_class(ActionCardKind::kSteward, cid);
      consume_cls(cls);
      if (cls >= 0 && cls < kTwcBeliefClasses) out.exposed_room[at(cls)] = 1;
    }
  }
  for (int cid : st.diplomat_slots) {
    if (cid > 0) {
      const int cls = card_to_belief_class(ActionCardKind::kDiplomat, cid);
      consume_cls(cls);
      if (cls >= 0 && cls < kTwcBeliefClasses) out.exposed_room[at(cls)] = 1;
    }
  }
  for (const auto& dp : st.draft_pairs) {
    if (dp.taken_by < 0) {
      if (dp.res_card_id > 0) {
        const int cls = card_to_belief_class(ActionCardKind::kStartingResource, dp.res_card_id);
        consume_cls(cls);
        if (cls >= 0 && cls < kTwcBeliefClasses) out.exposed_draft[at(cls)] = 1;
      }
      if (dp.act_card_id > 0) {
        const int cls = card_to_belief_class(ActionCardKind::kStartingAction, dp.act_card_id);
        consume_cls(cls);
        if (cls >= 0 && cls < kTwcBeliefClasses) out.exposed_draft[at(cls)] = 1;
      }
    }
  }

  for (int p = 0; p < n_players; ++p) {
    const auto& ps = st.players[at(p)];
    if (ps.action_card_kind != ActionCardKind::kNone && ps.action_card_id > 0) {
      const int cls = card_to_belief_class(ps.action_card_kind, ps.action_card_id);
      consume_cls(cls);
      if (cls >= 0 && cls < kTwcBeliefClasses) out.exposed_hand[at(cls)] = 1;
    }
    const int l_cnt = std::clamp<int>(ps.lantern_card_count, 0, kMaxLanternCards);
    for (int k = 0; k < l_cnt; ++k) {
      const std::int8_t pub = ps.lantern_public_cards[at(k)];
      if (pub >= 0 && pub < kTwcBeliefClasses) {
        consume_cls(pub);
        out.exposed_lantern[at(pub)] = 1;
      }
    }
  }

  for (int cls = 0; cls < kTwcBeliefClasses; ++cls) {
    const int cnt = out.raw_pool[at(cls)];
    if (cnt > 0) {
      const int g = static_cast<int>(belief_class_group(cls));
      out.raw_by_group[at(g)] += cnt;
      ++out.distinct_by_group[at(g)];
    }
  }

  // Segments 0, 1: 1F Steward dark deck top 1st, 2nd
  if (st.steward_deck_len >= 1) {
    out.sizes[0] = 1;
    out.seg_group_needs[0][kBeliefGroupStewardCoin] = 1;
  }
  if (st.steward_deck_len >= 2) {
    out.sizes[1] = 1;
    out.seg_group_needs[1][kBeliefGroupStewardCoin] = 1;
  }
  // Segments 2, 3: 2F Diplomat dark deck top 1st, 2nd
  if (st.diplomat_deck_len >= 1) {
    out.sizes[2] = 1;
    out.seg_group_needs[2][kBeliefGroupDiplomatVp] = 1;
  }
  if (st.diplomat_deck_len >= 2) {
    out.sizes[3] = 1;
    out.seg_group_needs[3][kBeliefGroupDiplomatVp] = 1;
  }

  // Segments 4..7 (G0 Steward), 8..11 (G1 Diplomat), 12..15 (G2..G5 Resource/Action)
  const int safe_obs = (observer >= 0 && observer < n_players) ? observer : 0;
  for (int r = 0; r < n_players; ++r) {
    const int abs_p = (safe_obs + r) % n_players;
    const auto& ps = st.players[at(abs_p)];
    const int l_cnt = std::clamp<int>(ps.lantern_card_count, 0, kMaxLanternCards);
    for (int k = 0; k < l_cnt; ++k) {
      const std::int8_t pub = ps.lantern_public_cards[at(k)];
      if (!is_unknown_lantern_group(pub)) continue;
      const int grp = static_cast<int>(decode_unknown_lantern_group(pub));
      if (grp < 0 || grp >= kTwcBeliefGroups) continue;
      int seg = -1;
      if (grp == kBeliefGroupStewardCoin) {
        seg = 4 + r;
      } else if (grp == kBeliefGroupDiplomatVp) {
        seg = 8 + r;
      } else {
        seg = 12 + r;
      }
      ++out.sizes[at(seg)];
      ++out.seg_group_needs[at(seg)][at(grp)];
      out.seg_slots[at(seg)].push_back(UnknownLanternSlot{abs_p, k, grp});
    }
  }

  for (int s = 0; s < kTwcBeliefSegments; ++s) {
    out.total_hidden_targets += out.sizes[at(s)];
    for (int g = 0; g < kTwcBeliefGroups; ++g) {
      out.total_group_needs[at(g)] += out.seg_group_needs[at(s)][at(g)];
    }
  }
  return out;
}

class TwcDisjointPoolEvaluator final : public IBeliefEvaluator {
 public:
  TwcDisjointPoolEvaluator(const IBeliefEvaluator& inner,
                           const BeliefSequenceLayout& layout,
                           const TwcHiddenAnalysis& ha)
      : inner_(inner),
        classes_(layout.classes),
        segments_(layout.segments),
        pdim_(belief_sequence::prefix_dim(layout)),
        ha_(ha) {}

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
      const float* pref = prefixes.data() + static_cast<std::size_t>(r) * static_cast<std::size_t>(pdim_);
      int seg = segments_ - 1;
      for (int s = 0; s < segments_; ++s) {
        if (pref[segments_ * classes_ + s] > 0.5f) {
          seg = s;
          break;
        }
      }

      std::array<std::uint8_t, kTwcBeliefClasses> used_any{};
      for (int s = 0; s < segments_; ++s) {
        const float* sc = pref + s * classes_;
        for (int c = 0; c < classes_; ++c) {
          if (sc[c] > 0.5f) used_any[at(c)] = 1;
        }
      }

      std::array<int, kTwcBeliefGroups> chosen_in_seg_by_grp{};
      const float* seg_chosen = pref + seg * classes_;
      int last = -1;
      for (int c = 0; c < classes_; ++c) {
        if (seg_chosen[c] > 0.5f) {
          ++chosen_in_seg_by_grp[at(static_cast<int>(belief_class_group(c)))];
          last = c;
        }
      }

      std::array<int, kTwcBeliefGroups> rem_need_grp{};
      int active_g = -1;
      for (int g = 0; g < kTwcBeliefGroups; ++g) {
        rem_need_grp[at(g)] = ha_.seg_group_needs[at(seg)][at(g)] - chosen_in_seg_by_grp[at(g)];
        if (active_g < 0 && rem_need_grp[at(g)] > 0) active_g = g;
      }

      float* z = logits->data() + static_cast<std::size_t>(r) * static_cast<std::size_t>(classes_);
      if (active_g < 0) {
        std::fill(z, z + classes_, kNegInf);
        continue;
      }

      int future_need_active_g = 0;
      for (int s = seg + 1; s < segments_; ++s) {
        future_need_active_g += ha_.seg_group_needs[at(s)][at(active_g)];
      }
      int total_avail_active_g = 0;
      for (int c = 0; c < classes_; ++c) {
        if (static_cast<int>(belief_class_group(c)) == active_g &&
            ha_.raw_pool[at(c)] > 0 && used_any[at(c)] == 0) {
          ++total_avail_active_g;
        }
      }

      const int need_in_active_g = rem_need_grp[at(active_g)];
      const int min_rem_total = (need_in_active_g - 1) + future_need_active_g;
      int above_in_active_g = 0;
      for (int c = classes_ - 1; c >= 0; --c) {
        const int g = static_cast<int>(belief_class_group(c));
        const bool avail = (g == active_g) && (ha_.raw_pool[at(c)] > 0) && (used_any[at(c)] == 0);
        if (c <= last || !avail || above_in_active_g < need_in_active_g - 1 ||
            (total_avail_active_g - 1) < min_rem_total) {
          z[c] = kNegInf;
        }
        if (avail) ++above_in_active_g;
      }
    }
  }

 private:
  const IBeliefEvaluator& inner_;
  int classes_;
  int segments_;
  int pdim_;
  const TwcHiddenAnalysis& ha_;
};

// Accumulate compact 9-dim static effect signature starting at dst[0..8]:
//   [0] basic_res (food/iron/pearl), [1] coin, [2] seal, [3] vp, [4] time,
//   [5] any_res, [6] lantern/well, [7] clan_member (courtier/gardener/warrior),
//   [8] board_bonus (personal_domain/castle_die_tile/any_light_block).
void add_effect_atom_features(const EffectAtom& ef, float* dst) noexcept {
  const float amt = static_cast<float>(ef.amount);
  switch (ef.kind) {
    case EffectKind::kFood:
    case EffectKind::kIron:
    case EffectKind::kPearl:
      dst[0] += amt / 3.0f;
      break;
    case EffectKind::kCoin:
      dst[1] += amt / 5.0f;
      break;
    case EffectKind::kSeal:
      dst[2] += amt / 2.0f;
      break;
    case EffectKind::kVp:
      dst[3] += amt / 5.0f;
      break;
    case EffectKind::kTime:
      dst[4] += amt / 3.0f;
      break;
    case EffectKind::kAnyResource:
      dst[5] += amt / 2.0f;
      break;
    case EffectKind::kLantern:
    case EffectKind::kWell:
      dst[6] += amt / 2.0f;
      break;
    case EffectKind::kCourtier:
    case EffectKind::kGardener:
    case EffectKind::kWarrior:
      dst[7] += amt / 2.0f;
      break;
    case EffectKind::kPersonalDomain:
    case EffectKind::kCastleDieTileRed:
    case EffectKind::kCastleDieTileBlack:
    case EffectKind::kCastleDieTileWhite:
    case EffectKind::kCastleDieTileAny:
    case EffectKind::kAnyLightBlock:
      dst[8] += amt;
      break;
    case EffectKind::kNone:
    default:
      break;
  }
}

void write_card_static_features(ActionCardKind kind, int cid, float* dst15) noexcept {
  // dst15[0..2] = dark/front clan one-hot
  // dst15[3]    = dark seal cost
  // dst15[4]    = light block count / 2.0f
  // dst15[5..13]= 9-dim effect summary
  // dst15[14]   = decree flag (for StartingResource)
  if (kind == ActionCardKind::kSteward && cid >= 1 && cid <= kNumStewardCards) {
    const auto& sc = steward_card(cid);
    if (sc.dark_clan >= 0 && sc.dark_clan < 3) dst15[static_cast<int>(sc.dark_clan)] = 1.0f;
    dst15[3] = 1.0f;
    dst15[4] = 1.0f;  // 2 light blocks
    for (const auto& blk : sc.rows) {
      for (const auto& ef : blk.effects) add_effect_atom_features(ef, dst15 + 5);
    }
  } else if (kind == ActionCardKind::kDiplomat && cid >= 1 && cid <= kNumDiplomatCards) {
    const auto& dc = diplomat_card(cid);
    if (dc.dark_clan >= 0 && dc.dark_clan < 3) dst15[static_cast<int>(dc.dark_clan)] = 1.0f;
    dst15[3] = 0.0f;
    dst15[4] = 0.5f;  // 1 light block
    for (const auto& blk : dc.blocks) {
      for (const auto& ef : blk.effects) add_effect_atom_features(ef, dst15 + 5);
    }
  } else if (kind == ActionCardKind::kStartingResource &&
             cid >= 1 && cid <= kNumStartingResourceCards) {
    const auto& rc = starting_resource_card(cid);
    for (const auto& ef : rc.front_gains) add_effect_atom_features(ef, dst15 + 5);
    dst15[14] = (rc.decree_id != kDecreeNone) ? 1.0f : 0.0f;
  } else if (kind == ActionCardKind::kStartingAction &&
             cid >= 1 && cid <= kNumStartingActionKinds) {
    const auto& ac = starting_action_card(cid);
    if (ac.clan >= 0 && ac.clan < 3) dst15[static_cast<int>(ac.clan)] = 1.0f;
    dst15[4] = 0.5f;
    add_effect_atom_features(ac.front_action, dst15 + 5);
  }
}

void fill_non_belief_hidden_pools(TheWhiteCastleState& st, std::mt19937_64& rng) {
  std::vector<int> rem_dm;
  for (int id = 1; id <= kNumDaimyoCards; ++id) {
    if (id != st.daimyo_card_id) rem_dm.push_back(id);
  }
  fisher_yates_shuffle_local(rem_dm, static_cast<int>(rem_dm.size()), rng);
  st.unused_daimyo_cards.fill(0);
  for (std::size_t i = 0; i < rem_dm.size() && i < kMaxUnusedDaimyo; ++i) {
    st.unused_daimyo_cards[i] = static_cast<std::int8_t>(rem_dm[i]);
  }

  std::vector<int> rem_plant;
  std::vector<int> rem_rock;
  for (int id = 1; id <= 5; ++id) {
    if (std::find(st.garden_card_ids.begin(), st.garden_card_ids.end(), id) ==
        st.garden_card_ids.end()) {
      rem_plant.push_back(id);
    }
  }
  for (int id = 6; id <= 10; ++id) {
    if (std::find(st.garden_card_ids.begin(), st.garden_card_ids.end(), id) ==
        st.garden_card_ids.end()) {
      rem_rock.push_back(id);
    }
  }
  fisher_yates_shuffle_local(rem_plant, static_cast<int>(rem_plant.size()), rng);
  fisher_yates_shuffle_local(rem_rock, static_cast<int>(rem_rock.size()), rng);
  st.unused_plant_gardens.fill(0);
  st.unused_rock_gardens.fill(0);
  for (std::size_t i = 0; i < rem_plant.size() && i < kMaxUnusedGardensPerKind; ++i) {
    st.unused_plant_gardens[i] = static_cast<std::int8_t>(rem_plant[i]);
  }
  for (std::size_t i = 0; i < rem_rock.size() && i < kMaxUnusedGardensPerKind; ++i) {
    st.unused_rock_gardens[i] = static_cast<std::int8_t>(rem_rock[i]);
  }

  std::vector<int> rem_yt;
  for (int id = 1; id <= kNumYardTiles; ++id) {
    if (std::find(st.yard_tile_ids.begin(), st.yard_tile_ids.end(), id) ==
        st.yard_tile_ids.end()) {
      rem_yt.push_back(id);
    }
  }
  fisher_yates_shuffle_local(rem_yt, static_cast<int>(rem_yt.size()), rng);
  st.unused_yard_tiles.fill(0);
  for (std::size_t i = 0; i < rem_yt.size() && i < kMaxUnusedYardTiles; ++i) {
    st.unused_yard_tiles[i] = static_cast<std::int8_t>(rem_yt[i]);
  }
}

}  // namespace

AnyMap TheWhiteCastleV2BeliefTracker::pack_init_payload(
    const IGameState& /*gt_state*/, int /*perspective*/) const {
  // Public state is already transported by viz::serialize_public_snapshot;
  // do not pack C++ TheWhiteCastleSnapshot structs into AnyMap (not any_to_py safe).
  return serialize();
}

void TheWhiteCastleV2BeliefTracker::init(
    IGameState& state, int /*perspective*/, const AnyMap& payload) {
  public_event_count_ = 0;
  event_history_.clear();
  samples_.reset();
  samples_observer_ = -1;
  samples_state_ = 0;

  if (auto it = payload.find("twc_public_event_count"); it != payload.end()) {
    if (const auto* p = std::any_cast<int>(&it->second)) {
      public_event_count_ = *p;
    } else if (const auto* p64 = std::any_cast<std::int64_t>(&it->second)) {
      public_event_count_ = static_cast<int>(*p64);
    }
  }
  if (auto it = payload.find("twc_event_history"); it != payload.end()) {
    const auto flat = any_to_int_vec_twc(it->second);
    constexpr int kRecInts = 5;
    if (!flat.empty()) {
      const int cnt = std::clamp<int>(flat[0], 0, kTwcMaxEventHistory);
      std::size_t idx = 1;
      for (int i = 0; i < cnt && idx + kRecInts <= flat.size(); ++i) {
        TwcPublicEventRecord rec;
        rec.step = flat[idx++];
        rec.actor = flat[idx++];
        rec.kind = flat[idx++];
        rec.arg0 = flat[idx++];
        rec.arg1 = flat[idx++];
        event_history_.push_back(rec);
      }
    }
  }
  if (payload.find("num_players") != payload.end()) {
    checked_cast<TheWhiteCastleState>(state).init_from_payload(payload);
  }
}

void TheWhiteCastleV2BeliefTracker::observe_public_event(
    int actor, ActionId action, const std::vector<PublicEvent>& /*events*/) {
  ++public_event_count_;
  samples_.reset();
  samples_observer_ = -1;
  samples_state_ = 0;

  auto push_ev = [&](TwcPublicEventKind kind, int arg0, int arg1 = -1) {
    if (static_cast<int>(event_history_.size()) >= kTwcMaxEventHistory) {
      event_history_.pop_front();
    }
    event_history_.push_back(
        TwcPublicEventRecord{public_event_count_, actor, static_cast<int>(kind), arg0, arg1});
  };

  if (action >= kActDraftPickBase && action < kActDraftPickBase + kActDraftPickCount) {
    push_ev(TwcPublicEventKind::kDraftPick, action - kActDraftPickBase);
  } else if (action >= kActPlaceDieBase && action < kActPlaceDieBase + kActPlaceDieCount) {
    int bridge = 0, end_right = 0, space = 0;
    decode_place_die_action(action, bridge, end_right, space);
    if (space >= kSpaceSteward0 && space <= kSpaceDiplomat1) {
      push_ev(TwcPublicEventKind::kPlaceDieRoom, space, bridge * 2 + end_right);
    } else {
      push_ev(TwcPublicEventKind::kPlaceDieOther, space, bridge * 2 + end_right);
    }
  } else if (action >= kActCourtierClimbBase && action <= 98) {
    push_ev(TwcPublicEventKind::kCourtierClimb, action - kActCourtierClimbBase);
  } else if (action >= kActChooseLightBlockBase &&
             action < kActChooseLightBlockBase + kActChooseLightBlockCount) {
    push_ev(TwcPublicEventKind::kLightBlock, action - kActChooseLightBlockBase);
  } else if (action >= kActChooseAnyLightBlockBase &&
             action < kActChooseAnyLightBlockBase + kActChooseAnyLightBlockCount) {
    push_ev(TwcPublicEventKind::kAnyLightBlock, action - kActChooseAnyLightBlockBase);
  } else if (action == kActSkipSealAction || action == kActPaySealAction) {
    push_ev(TwcPublicEventKind::kSealConfirm, action == kActPaySealAction ? 1 : 0);
  }
}

std::unique_ptr<IBeliefTracker> TheWhiteCastleV2BeliefTracker::clone() const {
  return std::make_unique<TheWhiteCastleV2BeliefTracker>(*this);
}

AnyMap TheWhiteCastleV2BeliefTracker::serialize() const {
  AnyMap out;
  out["twc_public_event_count"] = std::any(public_event_count_);
  std::vector<int> flat;
  flat.reserve(1 + event_history_.size() * 5);
  flat.push_back(static_cast<int>(event_history_.size()));
  for (const auto& rec : event_history_) {
    flat.push_back(rec.step);
    flat.push_back(rec.actor);
    flat.push_back(rec.kind);
    flat.push_back(rec.arg0);
    flat.push_back(rec.arg1);
  }
  out["twc_event_history"] = std::any(std::move(flat));
  return out;
}

void TheWhiteCastleV2BeliefTracker::prepare_for_root(
    const IGameState& root_state, int root_player,
    const IBeliefFeatureExtractor* extractor,
    const IBeliefEvaluator* evaluator) {
  samples_.reset();
  samples_observer_ = -1;
  samples_state_ = 0;

  if (!extractor || !evaluator) return;
  const auto& st = checked_cast<TheWhiteCastleState>(root_state);
  if (root_player < 0 || root_player >= st.num_players()) return;

  const BeliefSequenceLayout layout = extractor->sequence_layout();
  if (layout.classes != kTwcBeliefClasses || layout.segments != kTwcBeliefSegments) {
    throw std::logic_error("thewhitecastle tracker: unexpected belief sequence layout");
  }

  const TwcHiddenAnalysis ha = analyze_twc_hidden(st, root_player);
  if (ha.total_hidden_targets <= 0) return;

  // Verify group feasibility within distinct classes (Cursor requires pool[c] in {0, 1}).
  for (int g = 0; g < kTwcBeliefGroups; ++g) {
    if (ha.total_group_needs[at(g)] > ha.distinct_by_group[at(g)]) {
      return;
    }
  }

  belief_sequence::Problem problem;
  problem.pool.assign(kTwcBeliefClasses, 0);
  for (int c = 0; c < kTwcBeliefClasses; ++c) {
    problem.pool[at(c)] = (ha.raw_pool[at(c)] > 0) ? 1 : 0;
  }
  problem.sizes.assign(ha.sizes.begin(), ha.sizes.end());

  std::vector<float> features;
  if (!extractor->extract_from_state(root_state, root_player, this, &features)) {
    throw std::logic_error("thewhitecastle tracker: belief feature size mismatch");
  }

  TwcDisjointPoolEvaluator disjoint_eval(*evaluator, layout, ha);
  const StateHash64 hash = root_state.state_hash_for_perspective(root_player);
  std::mt19937_64 rng(static_cast<std::uint64_t>(hash) ^ 0x54574342454C4946ULL);
  samples_ = std::make_shared<const std::vector<std::vector<std::vector<int>>>>(
      belief_sequence::sample(layout, problem, features, disjoint_eval,
                              kTwcBeliefSamples, rng));
  samples_observer_ = root_player;
  samples_state_ = hash;
}

bool TheWhiteCastleV2BeliefTracker::get_segment_marginals(
    int perspective, int segment,
    std::array<float, kTwcBeliefClasses>* out) const {
  out->fill(0.0f);
  if (segment < 0 || segment >= kTwcBeliefSegments) return false;
  if (!samples_ || samples_->empty() || samples_observer_ != perspective) return false;
  const float inv = 1.0f / static_cast<float>(samples_->size());
  for (const auto& deal : *samples_) {
    if (segment >= static_cast<int>(deal.size())) continue;
    for (int cls : deal[at(segment)]) {
      if (cls >= 0 && cls < kTwcBeliefClasses) {
        (*out)[at(cls)] += inv;
      }
    }
  }
  return true;
}

void TheWhiteCastleV2BeliefTracker::randomize_unseen(
    IGameState& state, int observer, std::mt19937_64& rng) const {
  auto& st = checked_cast<TheWhiteCastleState>(state);
  const int n_players = st.num_players();
  if (observer < 0 || observer >= n_players || st.is_terminal()) return;

  const TwcHiddenAnalysis ha = analyze_twc_hidden(st, observer);
  const bool use_samples =
      samples_ && !samples_->empty() &&
      samples_observer_ == observer &&
      samples_state_ == state.state_hash_for_perspective(observer) &&
      ha.total_hidden_targets > 0;

  if (use_samples) {
    std::uniform_int_distribution<std::size_t> pick(0, samples_->size() - 1);
    for (int attempt = 0; attempt < 8; ++attempt) {
      const auto& deal = (*samples_)[pick(rng)];
      if (static_cast<int>(deal.size()) != kTwcBeliefSegments) continue;

      std::array<int, kTwcBeliefClasses> rem_pool = ha.raw_pool;
      bool ok = true;
      for (int s = 0; s < kTwcBeliefSegments && ok; ++s) {
        const auto& seg_vec = deal[at(s)];
        if (static_cast<int>(seg_vec.size()) != ha.sizes[at(s)]) {
          ok = false;
          break;
        }
        std::array<int, kTwcBeliefGroups> got_grp{};
        for (int cls : seg_vec) {
          if (cls < 0 || cls >= kTwcBeliefClasses || rem_pool[at(cls)] <= 0) {
            ok = false;
            break;
          }
          --rem_pool[at(cls)];
          ++got_grp[at(static_cast<int>(belief_class_group(cls)))];
        }
        if (ok && got_grp != ha.seg_group_needs[at(s)]) {
          ok = false;
        }
      }
      if (!ok) continue;

      // Clear & reset hidden lantern true cards (copy public known cards first).
      for (int p = 0; p < n_players; ++p) {
        auto& ps = st.players[at(p)];
        ps.lantern_hidden_true_cards.fill(kLanternSlotEmpty);
        const int l_cnt = std::clamp<int>(ps.lantern_card_count, 0, kMaxLanternCards);
        for (int k = 0; k < l_cnt; ++k) {
          const std::int8_t pub = ps.lantern_public_cards[at(k)];
          if (pub >= 0 && pub < kTwcBeliefClasses) {
            ps.lantern_hidden_true_cards[at(k)] = pub;
          }
        }
      }

      // 1. Segments 0, 1: 1F Steward deck top 1st, 2nd
      st.steward_deck.fill(0);
      if (st.steward_deck_len >= 1) {
        ActionCardKind kind = ActionCardKind::kNone;
        int cid = 0;
        belief_class_to_card(deal[0][0], kind, cid);
        st.steward_deck[0] = static_cast<std::int8_t>(cid);
      }
      if (st.steward_deck_len >= 2) {
        ActionCardKind kind = ActionCardKind::kNone;
        int cid = 0;
        belief_class_to_card(deal[1][0], kind, cid);
        st.steward_deck[1] = static_cast<std::int8_t>(cid);
      }

      // 2. Segments 2, 3: 2F Diplomat deck top 1st, 2nd
      st.diplomat_deck.fill(0);
      if (st.diplomat_deck_len >= 1) {
        ActionCardKind kind = ActionCardKind::kNone;
        int cid = 0;
        belief_class_to_card(deal[2][0], kind, cid);
        st.diplomat_deck[0] = static_cast<std::int8_t>(cid);
      }
      if (st.diplomat_deck_len >= 2) {
        ActionCardKind kind = ActionCardKind::kNone;
        int cid = 0;
        belief_class_to_card(deal[3][0], kind, cid);
        st.diplomat_deck[1] = static_cast<std::int8_t>(cid);
      }

      // 3. Segments 4..15: unknown face-up lantern cards (shuffled within matching group)
      for (int s = 4; s < kTwcBeliefSegments; ++s) {
        if (deal[at(s)].empty()) continue;
        std::array<std::vector<int>, kTwcBeliefGroups> by_grp;
        for (int cls : deal[at(s)]) {
          by_grp[at(static_cast<int>(belief_class_group(cls)))].push_back(cls);
        }
        std::array<std::size_t, kTwcBeliefGroups> cur{};
        for (int g = 0; g < kTwcBeliefGroups; ++g) {
          if (by_grp[at(g)].size() > 1) {
            fisher_yates_shuffle_local(by_grp[at(g)], static_cast<int>(by_grp[at(g)].size()), rng);
          }
        }
        for (const auto& sl : ha.seg_slots[at(s)]) {
          auto& vec = by_grp[at(sl.group)];
          auto& cidx = cur[at(sl.group)];
          if (cidx < vec.size()) {
            st.players[at(sl.player)].lantern_hidden_true_cards[at(sl.slot_idx)] =
                static_cast<std::int8_t>(vec[cidx++]);
          }
        }
      }

      // 4. Fill remaining unseen deck tail & unused box cards uniformly from rem_pool
      std::array<std::vector<int>, kTwcBeliefGroups> rem_by_grp;
      for (int cls = 0; cls < kTwcBeliefClasses; ++cls) {
        const int g = static_cast<int>(belief_class_group(cls));
        for (int c = 0; c < rem_pool[at(cls)]; ++c) {
          rem_by_grp[at(g)].push_back(cls);
        }
      }
      for (auto& v : rem_by_grp) {
        if (v.size() > 1) fisher_yates_shuffle_local(v, static_cast<int>(v.size()), rng);
      }

      std::array<std::size_t, kTwcBeliefGroups> rem_cur{};
      for (int i = 2; i < st.steward_deck_len && rem_cur[0] < rem_by_grp[0].size(); ++i) {
        ActionCardKind kind = ActionCardKind::kNone;
        int cid = 0;
        belief_class_to_card(rem_by_grp[0][rem_cur[0]++], kind, cid);
        st.steward_deck[at(i)] = static_cast<std::int8_t>(cid);
      }
      for (int i = 2; i < st.diplomat_deck_len && rem_cur[1] < rem_by_grp[1].size(); ++i) {
        ActionCardKind kind = ActionCardKind::kNone;
        int cid = 0;
        belief_class_to_card(rem_by_grp[1][rem_cur[1]++], kind, cid);
        st.diplomat_deck[at(i)] = static_cast<std::int8_t>(cid);
      }

      std::vector<int> box_left;
      for (int g = 0; g < kTwcBeliefGroups; ++g) {
        while (rem_cur[at(g)] < rem_by_grp[at(g)].size()) {
          box_left.push_back(rem_by_grp[at(g)][rem_cur[at(g)]++]);
        }
      }
      if (box_left.size() > 1) {
        fisher_yates_shuffle_local(box_left, static_cast<int>(box_left.size()), rng);
      }
      st.unused_box_belief_cards.fill(kLanternSlotEmpty);
      const int n_box = std::min<int>(static_cast<int>(box_left.size()), kMaxUnusedBoxBeliefCards);
      for (int i = 0; i < n_box; ++i) {
        st.unused_box_belief_cards[at(i)] = static_cast<std::int8_t>(box_left[at(i)]);
      }

      // 5. Fill non-belief hidden tiles uniformly
      fill_non_belief_hidden_pools(st, rng);
      return;
    }
  }

  // Fallback: uniform sampling without replacement over legal unseen pool
  st.randomize_unseen(observer, rng);
}

void TheWhiteCastleBeliefFeatureExtractor::extract(
    const IGameState& masked_state, int perspective_player,
    const IBeliefTracker* tracker, std::vector<float>* out) const {
  const auto& st = checked_cast<const TheWhiteCastleState>(masked_state);
  const int n_players = std::clamp(st.num_players(), kMinPlayers, kMaxPlayers);
  const int me = (perspective_player >= 0 && perspective_player < n_players)
                     ? perspective_player
                     : 0;
  const auto* bt = dynamic_cast<const TheWhiteCastleV2BeliefTracker*>(tracker);

  out->assign(static_cast<std::size_t>(kFeatureDim), 0.0f);
  auto tok_ptr = [&](int idx) noexcept -> float* {
    return out->data() + static_cast<std::size_t>(idx) * static_cast<std::size_t>(kTokenDim);
  };

  // Analyze ONLY public fields (never steward_deck, diplomat_deck, unused_*, lantern_hidden_true_cards)
  const TwcHiddenAnalysis ha = analyze_twc_hidden(st, me);

  // [0..37] 38 Card Tokens
  for (int cls = 0; cls < kTwcBeliefClasses; ++cls) {
    float* f = tok_ptr(cls);
    const BeliefCardGroup grp = belief_class_group(cls);
    const int init_copies = belief_class_pool_copies(cls, n_players);
    const int rem_copies = ha.raw_pool[at(cls)];

    ActionCardKind kind = ActionCardKind::kNone;
    int cid = 0;
    belief_class_to_card(cls, kind, cid);

    bool is_2p_removed = false;
    if (kind == ActionCardKind::kSteward && cid >= 1 && cid <= kNumStewardCards) {
      is_2p_removed = steward_card(cid).remove_in_2p;
    } else if (kind == ActionCardKind::kDiplomat && cid >= 1 && cid <= kNumDiplomatCards) {
      is_2p_removed = diplomat_card(cid).remove_in_2p;
    }

    f[static_cast<int>(grp)] = 1.0f;
    f[6] = is_2p_removed ? 1.0f : 0.0f;
    f[7] = (init_copies > 0) ? 1.0f : 0.0f;
    f[8] = static_cast<float>(init_copies) * 0.5f;
    f[9] = static_cast<float>(rem_copies) * 0.5f;
    f[10] = (rem_copies > 0) ? 1.0f : 0.0f;
    f[11] = ha.exposed_room[at(cls)] ? 1.0f : 0.0f;
    f[12] = ha.exposed_draft[at(cls)] ? 1.0f : 0.0f;
    f[13] = ha.exposed_hand[at(cls)] ? 1.0f : 0.0f;
    f[14] = ha.exposed_lantern[at(cls)] ? 1.0f : 0.0f;

    write_card_static_features(kind, cid, f + 15);
    const LanternRewardIdx rew = belief_group_lantern_reward(grp);
    f[30 + static_cast<int>(rew)] = 1.0f;
    f[37] = (rem_copies > 0 && ha.total_group_needs[static_cast<int>(grp)] > 0) ? 1.0f : 0.0f;
  }

  // [38] Global Context Token
  {
    float* g = tok_ptr(38);
    g[0] = static_cast<float>(n_players) / 4.0f;
    const int ph = static_cast<int>(st.phase);
    if (ph >= 0 && ph < 4) g[1 + ph] = 1.0f;
    g[5] = clamp01(static_cast<float>(st.round) / static_cast<float>(kNumRounds));
    g[6] = clamp01(static_cast<float>(st.turns_taken_in_round) /
                   static_cast<float>(n_players * kTurnsPerRound));
    g[7] = clamp01(static_cast<float>(st.steward_deck_len) / static_cast<float>(kMaxStewardDeck));
    g[8] = (st.steward_deck_len >= 1) ? 1.0f : 0.0f;
    g[9] = (st.steward_deck_len >= 2) ? 1.0f : 0.0f;
    g[10] = clamp01(static_cast<float>(st.diplomat_deck_len) / static_cast<float>(kMaxDiplomatDeck));
    g[11] = (st.diplomat_deck_len >= 1) ? 1.0f : 0.0f;
    g[12] = (st.diplomat_deck_len >= 2) ? 1.0f : 0.0f;
    g[13] = clamp01(static_cast<float>(st.unused_box_belief_len) /
                    static_cast<float>(kMaxUnusedBoxBeliefCards));

    constexpr std::array<float, kTwcBeliefGroups> kGroupMax{{15.0f, 12.0f, 3.0f, 2.0f, 3.0f, 6.0f}};
    for (int grp = 0; grp < kTwcBeliefGroups; ++grp) {
      g[14 + grp] = clamp01(static_cast<float>(ha.raw_by_group[at(grp)]) / kGroupMax[at(grp)]);
      g[20 + grp] = clamp01(static_cast<float>(ha.total_group_needs[at(grp)]) / 4.0f);
      g[32 + grp] = clamp01(static_cast<float>(ha.distinct_by_group[at(grp)]) / 15.0f);
    }
    g[26] = clamp01(static_cast<float>(st.daimyo_card_id) / static_cast<float>(kNumDaimyoCards));
    for (int sl = 0; sl < 3; ++sl) {
      g[27 + sl] = (st.daimyo_slot_owner[at(sl)] >= 0) ? 1.0f : 0.0f;
    }
    g[30] = (st.restrict_res4 != 0) ? 1.0f : 0.0f;
    g[31] = bt ? clamp01(static_cast<float>(bt->public_event_count()) / 100.0f) : 0.0f;
  }

  // [39..43] 5 Open Castle Room Cards (3 x 1F Steward, 2 x 2F Diplomat)
  for (int slot = 0; slot < 5; ++slot) {
    float* rf = tok_ptr(39 + slot);
    const bool is_steward = (slot < 3);
    const int cid = is_steward ? st.steward_slots[at(slot)] : st.diplomat_slots[at(slot - 3)];
    const CastleRoomId room = is_steward
                                  ? static_cast<CastleRoomId>(kRoomSteward0 + slot)
                                  : static_cast<CastleRoomId>(kRoomDiplomat0 + (slot - 3));
    const int space = is_steward ? (kSpaceSteward0 + slot) : (kSpaceDiplomat0 + (slot - 3));

    rf[0] = (cid > 0) ? 1.0f : 0.0f;
    rf[1] = is_steward ? 1.0f : 0.0f;
    rf[2] = is_steward ? 0.0f : 1.0f;
    rf[3 + (slot % 3)] = 1.0f;

    if (is_steward && cid >= 1 && cid <= kNumStewardCards) {
      write_card_static_features(ActionCardKind::kSteward, cid, rf + 6);
    } else if (!is_steward && cid >= 1 && cid <= kNumDiplomatCards) {
      write_card_static_features(ActionCardKind::kDiplomat, cid, rf + 6);
    }
    // rf[6..20] populated (15 floats)
    for (int r = 0; r < n_players; ++r) {
      const int abs_p = (me + r) % n_players;
      rf[21 + r] = clamp01(static_cast<float>(st.courtiers_in_room[at(static_cast<int>(room))][at(abs_p)]) / 3.0f);
    }
    rf[25] = clamp01(static_cast<float>(st.action_space_count[at(space)]) / 2.0f);
    rf[26] = ((is_steward ? st.steward_deck_len : st.diplomat_deck_len) > 0) ? 1.0f : 0.0f;
    rf[27] = clamp01(static_cast<float>(cid) / 15.0f);
  }

  // [44..47] 4 Relative Seat Player Summary Tokens
  for (int r = 0; r < kMaxPlayers; ++r) {
    float* pf = tok_ptr(44 + r);
    if (r >= n_players) continue;
    const int abs_p = (me + r) % n_players;
    const auto& ps = st.players[at(abs_p)];

    pf[0] = 1.0f;
    pf[1] = (r == 0) ? 1.0f : 0.0f;
    pf[2] = (abs_p == st.current_player()) ? 1.0f : 0.0f;
    pf[3] = clamp01(static_cast<float>(ps.food) / static_cast<float>(kMaxBasicResource));
    pf[4] = clamp01(static_cast<float>(ps.iron) / static_cast<float>(kMaxBasicResource));
    pf[5] = clamp01(static_cast<float>(ps.pearl) / static_cast<float>(kMaxBasicResource));
    pf[6] = clamp01(static_cast<float>(ps.seals) / static_cast<float>(kMaxSeals));
    pf[7] = clamp01(static_cast<float>(ps.coins) / 20.0f);
    pf[8] = clamp01(static_cast<float>(ps.vp_during_game) / 50.0f);
    pf[9] = clamp01(static_cast<float>(ps.passage_pos) / static_cast<float>(kMaxPassagePos));
    pf[10] = clamp01(static_cast<float>(ps.courtiers_supply) / static_cast<float>(kMaxClanSupply));
    pf[11] = clamp01(static_cast<float>(ps.gardeners_supply) / static_cast<float>(kMaxClanSupply));
    pf[12] = clamp01(static_cast<float>(ps.warriors_supply) / static_cast<float>(kMaxClanSupply));
    pf[13] = clamp01(static_cast<float>(ps.lantern_card_count) / static_cast<float>(kMaxLanternCards));

    for (int l = 0; l < kNumLanternTypes; ++l) {
      pf[14 + l] = clamp01(static_cast<float>(ps.lantern_counts[at(l)]) / 5.0f);
    }
    for (int g = 0; g < kTwcBeliefGroups; ++g) {
      pf[21 + g] = clamp01(static_cast<float>(ps.unknown_lantern_by_group[at(g)]) / 4.0f);
    }
    const int ak = static_cast<int>(ps.action_card_kind);
    if (ak >= 0 && ak < 4) pf[27 + ak] = 1.0f;
    const int held_cls = card_to_belief_class(ps.action_card_kind, ps.action_card_id);
    pf[31] = (held_cls >= 0) ? static_cast<float>(held_cls + 1) / static_cast<float>(kTwcBeliefClasses) : 0.0f;
    if (ps.action_card_kind != ActionCardKind::kNone && ps.action_card_id > 0) {
      std::array<float, 15> tmp{};
      write_card_static_features(ps.action_card_kind, ps.action_card_id, tmp.data());
      pf[32] = tmp[0];
      pf[33] = tmp[1];
      pf[34] = tmp[2];
    }
    for (int b = 0; b < 3; ++b) {
      pf[35 + b] = ((ps.decree_mask >> b) & 1u) ? 1.0f : 0.0f;
    }
  }

  // [48..55] Recent 8 Public Event Ring Buffer Tokens
  if (bt) {
    const auto& dq = bt->event_history();
    const int cur_step = bt->public_event_count();
    const int n_ev = static_cast<int>(dq.size());
    for (int k = 0; k < kTwcMaxEventHistory && k < n_ev; ++k) {
      const auto& rec = dq[static_cast<std::size_t>(n_ev - 1 - k)];
      float* ef = tok_ptr(48 + k);
      ef[0] = 1.0f;
      if (rec.actor >= 0 && rec.actor < n_players) {
        const int rel = (rec.actor - me + n_players) % n_players;
        ef[1] = (rel == 0) ? 1.0f : 0.0f;
        ef[2 + rel] = 1.0f;
      }
      if (rec.kind >= 1 && rec.kind <= 7) {
        ef[5 + rec.kind] = 1.0f;  // [6..12]
      }
      ef[13] = clamp01(static_cast<float>(cur_step - rec.step) / 40.0f);
      ef[14] = (rec.arg0 >= 0) ? clamp01(static_cast<float>(rec.arg0) / 16.0f) : 0.0f;
      ef[15] = (rec.arg1 >= 0) ? clamp01(static_cast<float>(rec.arg1) / 38.0f) : 0.0f;
    }
  }
}

void TheWhiteCastleBeliefLabelExtractor::extract(
    const IGameState& truth_state, int observer,
    std::vector<std::vector<int>>* out_hand_counts,
    std::vector<int>* out_remaining,
    std::vector<int>* out_alive) const {
  const auto& st = checked_cast<const TheWhiteCastleState>(truth_state);
  const int n_players = std::clamp(st.num_players(), kMinPlayers, kMaxPlayers);
  const int safe_obs = (observer >= 0 && observer < n_players) ? observer : 0;

  out_hand_counts->assign(
      static_cast<std::size_t>(kTwcBeliefSegments),
      std::vector<int>(static_cast<std::size_t>(kTwcBeliefClasses), 0));
  out_remaining->assign(static_cast<std::size_t>(kTwcBeliefClasses), 0);

  const TwcHiddenAnalysis ha = analyze_twc_hidden(st, safe_obs);
  for (int c = 0; c < kTwcBeliefClasses; ++c) {
    // belief_sequence::append_training_rows requires binary pool[c] in {0, 1}.
    (*out_remaining)[at(c)] = (ha.raw_pool[at(c)] > 0) ? 1 : 0;
  }

  std::array<int, kTwcBeliefClasses> placed_total{};
  auto try_place = [&](int seg, int cls) {
    if (seg < 0 || seg >= kTwcBeliefSegments) return;
    if (cls < 0 || cls >= kTwcBeliefClasses) return;
    if ((*out_remaining)[at(cls)] <= 0) return;
    if (placed_total[at(cls)] >= (*out_remaining)[at(cls)]) return;
    (*out_hand_counts)[at(seg)][at(cls)] = 1;
    ++placed_total[at(cls)];
  };

  if (st.steward_deck_len >= 1) {
    try_place(0, card_to_belief_class(ActionCardKind::kSteward, st.steward_deck[0]));
  }
  if (st.steward_deck_len >= 2) {
    try_place(1, card_to_belief_class(ActionCardKind::kSteward, st.steward_deck[1]));
  }
  if (st.diplomat_deck_len >= 1) {
    try_place(2, card_to_belief_class(ActionCardKind::kDiplomat, st.diplomat_deck[0]));
  }
  if (st.diplomat_deck_len >= 2) {
    try_place(3, card_to_belief_class(ActionCardKind::kDiplomat, st.diplomat_deck[1]));
  }

  for (int s = 4; s < kTwcBeliefSegments; ++s) {
    for (const auto& sl : ha.seg_slots[at(s)]) {
      const int true_cls =
          st.players[at(sl.player)].lantern_hidden_true_cards[at(sl.slot_idx)];
      if (true_cls >= 0 && true_cls < kTwcBeliefClasses &&
          static_cast<int>(belief_class_group(true_cls)) == sl.group) {
        try_place(s, true_cls);
      }
    }
  }

  int total_hidden = 0;
  for (int c = 0; c < kTwcBeliefClasses; ++c) total_hidden += placed_total[at(c)];
  out_alive->assign(1, total_hidden > 0 ? 1 : 0);
}

}  // namespace board_ai::thewhitecastle
