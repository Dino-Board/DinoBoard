// Out-of-line default bodies for IGameState's bulk virtuals
// (`mask_all_hidden_slots`, `mask_field_bulk`, `hash_field_bulk`).
//
// Lives in its own TU because the walker (viz_walker.h) includes
// game_interfaces.h, so the bodies cannot live in game_interfaces.h
// without an include cycle.
//
// Bulk virtuals: framework hot paths (hash, masking) dispatch one
// virtual call PER FIELD instead of per slot. Default implementations
// here walk the field's slots and dispatch back to the per-slot
// virtuals (`hash_field_slot` / `mask_field_slot`), preserving exact
// previous semantics. Games override the bulk virtuals for hot fields
// where a tight inlined loop beats the per-slot dispatch chain
// (6nimmt's bullhead_pile / hand).

#include "game_interfaces.h"

#include <cstddef>
#include <vector>

#include "types.h"  // for Hasher + kHiddenHashSentinel
#include "viz_runtime.h"

namespace board_ai {

void IGameState::mask_all_hidden_slots(
    const viz::VisibilitySchema& schema, int perspective) {
  // Per-field bulk dispatch. Public fields (all slots visible to `perspective`)
  // are skipped in O(1) via VizTensor's exact per-viewer bitmask.
  for (const auto& f : schema.fields) {
    const viz::VizTensor& v = viz::viz_get_by_id(*this, f.id);
    if (v.empty() || v.is_all_visible_for(perspective)) continue;
    this->mask_field_bulk(f.id, v, perspective);
  }
}

void IGameState::mask_field_bulk(viz::FieldId fid,
                                 const viz::VizTensor& v,
                                 int perspective) {
  if (v.is_all_visible_for(perspective)) return;
  const int data_rank = v.rank() - 1;
  const std::size_t p_off = static_cast<std::size_t>(perspective);
  if (data_rank == 0) {
    if (v.data[p_off] == 0) {
      static const std::vector<int> kEmptyIdx;
      this->mask_field_slot(fid, kEmptyIdx);
    }
    return;
  }
  thread_local std::vector<int> idx;
  idx.assign(static_cast<std::size_t>(data_rank), 0);
  const std::size_t row_stride = static_cast<std::size_t>(v.viewer_count());
  const std::uint8_t* vdata = v.data.data() + p_off;
  const bool all_hidden = v.is_all_hidden_for(perspective);
  // Row-major iteration over data axes: flat offset advances by row_stride.
  std::size_t base = 0;
  while (true) {
    if (all_hidden || vdata[base] == 0) {
      this->mask_field_slot(fid, idx);
    }
    base += row_stride;
    int dim = data_rank - 1;
    while (dim >= 0) {
      ++idx[static_cast<std::size_t>(dim)];
      if (idx[static_cast<std::size_t>(dim)] < v.shape[static_cast<std::size_t>(dim)]) break;
      idx[static_cast<std::size_t>(dim)] = 0;
      --dim;
    }
    if (dim < 0) break;
  }
}

void IGameState::hash_field_bulk(Hasher& h, viz::FieldId fid,
                                 const viz::VizTensor& v,
                                 int perspective) const {
  // Default per-field walker: zero heap allocations (reuses thread_local idx
  // and advances flat viz offset incrementally) and packs (fid, linear_slot)
  // into a single structural tag per slot instead of (1 + rank) separate mixes.
  const int data_rank = v.rank() - 1;
  const std::size_t p_off = static_cast<std::size_t>(perspective);
  const std::uint64_t fid_hi = static_cast<std::uint64_t>(fid) << 32;
  if (data_rank == 0) {
    h.combine(fid_hi);
    if (v.data[p_off]) {
      static const std::vector<int> kEmptyIdx;
      this->hash_field_slot(h, fid, kEmptyIdx);
    } else {
      h.combine(kHiddenHashSentinel);
    }
    return;
  }
  thread_local std::vector<int> idx;
  idx.assign(static_cast<std::size_t>(data_rank), 0);
  const std::size_t row_stride = static_cast<std::size_t>(v.viewer_count());
  const std::uint8_t* vdata = v.data.data() + p_off;
  const bool all_visible = v.is_all_visible_for(perspective);
  std::size_t base = 0;
  std::uint64_t slot_k = 0;
  if (all_visible) {
    while (true) {
      h.combine(fid_hi | slot_k);
      this->hash_field_slot(h, fid, idx);
      ++slot_k;
      int dim = data_rank - 1;
      while (dim >= 0) {
        ++idx[static_cast<std::size_t>(dim)];
        if (idx[static_cast<std::size_t>(dim)] < v.shape[static_cast<std::size_t>(dim)]) break;
        idx[static_cast<std::size_t>(dim)] = 0;
        --dim;
      }
      if (dim < 0) break;
    }
  } else {
    while (true) {
      h.combine(fid_hi | slot_k);
      if (vdata[base]) {
        this->hash_field_slot(h, fid, idx);
      } else {
        h.combine(kHiddenHashSentinel);
      }
      base += row_stride;
      ++slot_k;
      int dim = data_rank - 1;
      while (dim >= 0) {
        ++idx[static_cast<std::size_t>(dim)];
        if (idx[static_cast<std::size_t>(dim)] < v.shape[static_cast<std::size_t>(dim)]) break;
        idx[static_cast<std::size_t>(dim)] = 0;
        --dim;
      }
      if (dim < 0) break;
    }
  }
}

}  // namespace board_ai
