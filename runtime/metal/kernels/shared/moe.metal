#include "metal/abi/KernelABI.h"
#include "metal/kernels/common/activation.h"
#include "metal/kernels/common/sgmatrix.h"
#include "metal/kernels/common/lane_table.h"
#include "metal/kernels/common/moe_expert_slab.h"
#include "metal/kernels/common/short_convolution_row.h"

// Selects each row's top_k experts, by descending score then ascending id, and their fp32 weights, one row per
// threadgroup. A biased selection ranks by sigmoid(score) + bias but weighs by the sigmoid alone.
enum class MoeRouter : uint { Softmax, SigmoidNormalized };
inline uint moe_route_rows(constant MoeRouteParams &params) { return params.rows; }
inline uint moe_route_rows(constant MoeBiasedRouteParams &params) { return params.route.rows; }
inline uint moe_route_top_k(constant MoeRouteParams &params) { return params.top_k; }
inline uint moe_route_top_k(constant MoeBiasedRouteParams &params) { return params.route.top_k; }
inline float moe_route_scale(constant MoeRouteParams &) { return 1.0f; }
inline float moe_route_scale(constant MoeBiasedRouteParams &params) { return params.scale; }
template <uint Slots, MoeRouter Router, uint Shared, bool SharedGate, class Params>
inline void moe_route_selection(device const float *scores, device const float *bias, device bfloat *input,
                                device const float *shared_gate, device uint *selected, device float *routing_weights,
                                constant Params &params, uint row, uint thread_index, uint simd_lane, uint simd_group,
                                threadgroup float *row_scores, threadgroup float *ordered,
                                threadgroup float *scalar_partials) {
  constexpr bool Biased = is_same<Params, MoeBiasedRouteParams>::value;
  constexpr uint Simdgroups = Slots / 32;
  constexpr uint ExpertsPerLane = Slots / 32;
  if (row >= moe_route_rows(params))
    return;
  device const float *row_logits = Biased ? scores + ulong(row) * Slots : nullptr;
  if constexpr (Biased)
    row_scores[thread_index] = thread_index < params.route.experts
                                   ? splash_sigmoid(row_logits[thread_index]) + bias[thread_index]
                                   : -numeric_limits<float>::infinity();
  else
    row_scores[thread_index] =
        thread_index < params.experts
            ? scores[ulong(row) * Slots + thread_index]
            : -numeric_limits<float>::infinity();

  if constexpr (SharedGate) {
    device bfloat *row_input = input + ulong(row) * params.input_size;
    float scalar = 0.0f;
    for (uint dimension = thread_index; dimension < params.input_size;
         dimension += Slots) {
      scalar += float(row_input[dimension]) *
                shared_gate[dimension];
    }
    scalar = simd_sum(scalar);
    if (simd_lane == 0)
      scalar_partials[simd_group] = scalar;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  ulong row_routes;
  if constexpr (Shared > 0) {
    row_routes = ulong(row) * (params.top_k + Shared);
    // Thread s routes shared slice s, the row's route top_k + s.
    if (thread_index < Shared) {
      const uint route = params.top_k + thread_index;
      float total = 0.0f;
      if constexpr (SharedGate)
        for (uint partial = 0; partial < Simdgroups; ++partial)
          total += scalar_partials[partial];
      selected[row_routes + route] = params.experts + thread_index;
      routing_weights[row_routes + route] = SharedGate ? splash_sigmoid(total) : 1.0f;
    }
  }
  if (simd_group != 0)
    return;
  if constexpr (Shared == 0)
    row_routes = ulong(row) * moe_route_top_k(params);
  // Lane l holds experts l, l + 32, ...
  float lane_scores[ExpertsPerLane];
  for (uint slot = 0; slot < ExpertsPerLane; ++slot)
    lane_scores[slot] = row_scores[simd_lane + 32 * slot];
  for (uint rank = 0; rank < moe_route_top_k(params); ++rank) {
    float best = -numeric_limits<float>::infinity();
    uint best_slot = 0;
    for (uint slot = 0; slot < ExpertsPerLane; ++slot) {
      if (lane_scores[slot] > best) {
        best = lane_scores[slot];
        best_slot = slot;
      }
    }
    const float row_best = simd_max(best);
    const uint candidate =
        best == row_best ? simd_lane + 32 * best_slot : 0xFFFFFFFFu;
    const uint winner = simd_min(candidate);
    if (candidate == winner)
      lane_scores[best_slot] = -numeric_limits<float>::infinity();
    if (simd_lane == 0) {
      // The bias only ranked it.
      ordered[rank] = Biased ? splash_sigmoid(row_logits[winner]) : row_best;
      selected[row_routes + rank] = winner;
    }
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  for (uint rank = simd_lane; rank < moe_route_top_k(params); rank += 32) {
    float denominator = 0.0f;
    if constexpr (Router == MoeRouter::Softmax) {
      for (uint other = 0; other < moe_route_top_k(params); ++other) {
        denominator +=
            fast::exp2((ordered[other] - ordered[0]) * 1.44269504089f);
      }
      routing_weights[row_routes + rank] =
          fast::exp2((ordered[rank] - ordered[0]) * 1.44269504089f) /
          denominator;
    } else {
      // A biased selection's `ordered` holds the sigmoids.
      for (uint other = 0; other < moe_route_top_k(params); ++other)
        denominator += Biased ? ordered[other] : splash_sigmoid(ordered[other]);
      routing_weights[row_routes + rank] = (Biased ? ordered[rank] : splash_sigmoid(ordered[rank])) /
                                           (denominator + 1e-20f) * moe_route_scale(params);
    }
  }
}

// One kernel per compiled routing (ops::kCompiledMoeRoutings), named by its select suffix.
#define MOE_ROUTE_SELECT_BODY(Slots, Router, Shared, SharedGate, input, shared_gate) \
    threadgroup float row_scores[Slots];                                       \
    threadgroup float ordered[Slots];                                          \
    threadgroup float scalar_partials[Slots / 32];                             \
    moe_route_selection<Slots, Router, Shared, SharedGate>(                    \
        scores, nullptr, input, shared_gate, selected, routing_weights,        \
        params, group, thread_index, simd_lane, simd_group, row_scores,        \
        ordered, scalar_partials);
#define MOE_ROUTE_SELECT_ENTRY(Name, Slots, Router, Shared)                    \
  kernel void Name(                                                            \
      device const float *scores [[buffer(0)]],                                \
      device bfloat *input [[buffer(1)]],                                      \
      device const float *shared_gate [[buffer(2)]],                           \
      device uint *selected [[buffer(3)]],                                     \
      device float *routing_weights [[buffer(4)]],                             \
      constant MoeRouteParams &params [[buffer(5)]],                           \
      uint group [[threadgroup_position_in_grid]],                             \
      uint thread_index [[thread_index_in_threadgroup]],                       \
      uint simd_lane [[thread_index_in_simdgroup]],                            \
      uint simd_group [[simdgroup_index_in_threadgroup]]) {                    \
    MOE_ROUTE_SELECT_BODY(Slots, Router, Shared, true, input, shared_gate)     \
  }
#define MOE_ROUTE_SELECT_UNGATED_ENTRY(Name, Slots, Router, Shared)            \
  kernel void Name(                                                            \
      device const float *scores [[buffer(0)]],                                \
      device uint *selected [[buffer(1)]],                                     \
      device float *routing_weights [[buffer(2)]],                             \
      constant MoeRouteParams &params [[buffer(3)]],                           \
      uint group [[threadgroup_position_in_grid]],                             \
      uint thread_index [[thread_index_in_threadgroup]],                       \
      uint simd_lane [[thread_index_in_simdgroup]],                            \
      uint simd_group [[simdgroup_index_in_threadgroup]]) {                    \
    MOE_ROUTE_SELECT_BODY(Slots, Router, Shared, false, nullptr, nullptr)      \
  }
MOE_ROUTE_SELECT_ENTRY(moe_route_select_f32, SPLASH_MOE_EXPERT_SLOTS, MoeRouter::Softmax, 1)
MOE_ROUTE_SELECT_ENTRY(moe_route_select_f32_e512, SPLASH_MOE_WIDE_EXPERT_SLOTS, MoeRouter::Softmax, 1)
MOE_ROUTE_SELECT_UNGATED_ENTRY(moe_route_select_f32_sigmoid_s2, SPLASH_MOE_EXPERT_SLOTS,
                               MoeRouter::SigmoidNormalized, 2)
#undef MOE_ROUTE_SELECT_UNGATED_ENTRY
#undef MOE_ROUTE_SELECT_ENTRY
#undef MOE_ROUTE_SELECT_BODY

kernel void moe_route_select_f32_sigmoid_biased_s0(device const float *scores [[buffer(0)]],
                                                   device const float *bias [[buffer(1)]],
                                                   device uint *selected [[buffer(2)]],
                                                   device float *routing_weights [[buffer(3)]],
                                                   constant MoeBiasedRouteParams &p [[buffer(4)]],
                                                   uint group [[threadgroup_position_in_grid]],
                                                   uint thread_index [[thread_index_in_threadgroup]],
                                                   uint simd_lane [[thread_index_in_simdgroup]],
                                                   uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup float row_scores[SPLASH_MOE_EXPERT_SLOTS];
  threadgroup float ordered[SPLASH_MOE_EXPERT_SLOTS];
  moe_route_selection<SPLASH_MOE_EXPERT_SLOTS, MoeRouter::SigmoidNormalized, 0, false>(
      scores, bias, nullptr, nullptr, selected, routing_weights, p, group, thread_index, simd_lane, simd_group,
      row_scores, ordered, nullptr);
}

// Whether the route's row lies past the last lane's rows, which no lane verifies.
template <uint Shared, bool Verified>
inline bool moe_unverified_route(device const SplashLaneRows *lane_rows, constant MoeGroupParams &params,
                                 uint route) {
  if (!Verified)
    return false;
  const SplashLaneRows last = lane_rows[params.lanes - 1];
  return route / (params.top_k + Shared) >= last.first + last.rows;
}

// Give each expert all its panels or none. Rank by live rows per panel so that padding costs
// as little ANE time as possible. Equal densities use expert order, independent of route order.
inline uint moe_ane_panels(uint rows) { return (rows + MOE_ANE_ROWS - 1) / MOE_ANE_ROWS; }

inline uint moe_ane_first_panel(threadgroup const uint *counts, uint experts, uint expert, uint rows) {
  if (!rows) return MOE_ANE_ROUTED_PANELS;
  const uint panels = moe_ane_panels(rows);
  uint first = 0;
  for (uint e = 0; e < experts; ++e) {
    const uint other = counts[e], span = moe_ane_panels(other);
    if (other * panels > rows * span || (other * panels == rows * span && e < expert)) first += span;
  }
  return first + panels <= MOE_ANE_ROUTED_PANELS ? first : MOE_ANE_ROUTED_PANELS;
}

// Sort the routes into GPU experts, shared slices, then the other experts. The last range
// waits for a load in a streamed pass or runs on the ANE when all slots are ready.
template <uint Slots, uint Shared, bool Verified>
inline void moe_group_routes_phase(
    device const uint *selected, device MoeTileDescriptor *tiles, device MoeTileCount *tile_count,
    device uint *grouped_routes, device uint *route_rows, device const uint *slots, device uint *expert_slots,
    device const SplashLaneRows *lane_rows,
    constant MoeGroupParams &params, uint thread_index, uint threads, uint simd_lane, uint simd_group,
    threadgroup atomic_uint *counts, threadgroup atomic_uint *cursors, threadgroup uint *first_rows,
    threadgroup uint4 *simd_totals) {
  const bool slot_thread = Verified || thread_index < Slots;   // uniform per simdgroup
  const uint routes_per_row = params.top_k + Shared;
  const uint routes = params.rows * routes_per_row;
  // Loaded before the counting; its absent bit waits in first_rows until the counts are in.
  uint slot = 0;
  if (params.streamed && thread_index < params.experts) {
    slot = slots[thread_index];
    expert_slots[thread_index] = slot;
  }
  if (slot_thread) {
    first_rows[thread_index] = slot & MOE_SLOT_ABSENT;
    atomic_store_explicit(&counts[thread_index], 0u, memory_order_relaxed);
    atomic_store_explicit(&cursors[thread_index], 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint route = thread_index; route < routes; route += threads) {
    if (moe_shared_slice(route % routes_per_row, params.top_k) >= Shared &&
        !moe_unverified_route<Shared, Verified>(lane_rows, params, route)) {
      atomic_fetch_add_explicit(&counts[selected[route]], 1u,
                                memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint count = slot_thread ? atomic_load_explicit(&counts[thread_index], memory_order_relaxed) : 0;
  const uint expert_tiles = (count + params.tile_rows - 1) / params.tile_rows;
  const bool ane = params.shared_apart == MOE_ANE_EXPERTS;
  device auto *panels = reinterpret_cast<device MoeTileDescriptor *>(expert_slots);
  uint panel = MOE_ANE_ROUTED_PANELS;
  if (ane) {
    // The slot copy is only needed for a streamed pass. Reuse it for the panel descriptors.
    if (thread_index < MOE_ANE_ROUTED_PANELS) panels[thread_index] = {0, 0, 0};
    if (slot_thread) first_rows[thread_index] = count;
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    panel = moe_ane_first_panel(first_rows, params.experts, thread_index, count);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const bool apart = ane ? panel < MOE_ANE_ROUTED_PANELS : slot_thread && first_rows[thread_index];
  // Tiles and rows before this expert in the first (x, z) and last (y, w) ranges.
  const uint4 own = apart ? uint4(0, expert_tiles, 0, count) : uint4(expert_tiles, 0, count, 0);
  uint4 prefix = simd_prefix_exclusive_sum(own);
  if (simd_lane == 31 && slot_thread)
    simd_totals[simd_group] = prefix + own;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint4 total = 0;
  for (uint group = 0; group < Slots / 32; ++group) {
    if (group < simd_group)
      prefix += simd_totals[group];
    total += simd_totals[group];
  }
  const uint shared_tiles =
      (params.rows + params.tile_rows - 1) / params.tile_rows;
  const uint resident = total.x + Shared * shared_tiles;
  const uint shared_first_row = total.z;
  const uint tile_offset = apart ? resident + prefix.y : prefix.x;
  const uint first_row = apart ? shared_first_row + Shared * params.rows + prefix.w : prefix.z;
  if (ane) {
    if (thread_index < MOE_ANE_SHARED_PANELS)
      panels[MOE_ANE_ROUTED_PANELS + thread_index] = {
          params.experts, MOE_ANE_ROWS, shared_first_row + thread_index * MOE_ANE_ROWS};
    if (apart)
      for (uint start = 0; start < count; start += MOE_ANE_ROWS)
        panels[panel++] = {thread_index, min(MOE_ANE_ROWS, count - start), first_row + start};
  }
  if (slot_thread)
    first_rows[thread_index] = first_row;
  for (uint tile = 0; tile < expert_tiles; ++tile) {
    tiles[tile_offset + tile] = MoeTileDescriptor{
        thread_index, min(params.tile_rows, count - tile * params.tile_rows),
        first_row + tile * params.tile_rows};
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint route = thread_index; route < routes; route += threads) {
    if (moe_shared_slice(route % routes_per_row, params.top_k) < Shared)
      continue;
    if (moe_unverified_route<Shared, Verified>(lane_rows, params, route)) {
      route_rows[route] = ~0u;
      continue;
    }
    const uint expert = selected[route];
    const uint row = first_rows[expert] +
                     atomic_fetch_add_explicit(&cursors[expert], 1u, memory_order_relaxed);
    grouped_routes[row] = route;
    route_rows[route] = row;
  }

  for (uint tile = thread_index; tile < shared_tiles; tile += threads) {
    for (uint slice = 0; slice < Shared; ++slice)
      tiles[total.x + slice * shared_tiles + tile] = MoeTileDescriptor{
          params.experts + slice,
          min(params.tile_rows, params.rows - tile * params.tile_rows),
          shared_first_row + slice * params.rows + tile * params.tile_rows};
  }
  for (uint row = thread_index; row < params.rows; row += threads) {
    for (uint slice = 0; slice < Shared; ++slice) {
      const uint route = row * routes_per_row + params.top_k + slice;
      const uint grouped = shared_first_row + slice * params.rows + row;
      grouped_routes[grouped] = route;
      route_rows[route] = grouped;
    }
  }
  const uint live = resident + total.y;
  if (thread_index == 0) {
    const uint skip = params.shared_apart ? Shared * shared_tiles : 0;
    const uint present = ane ? live : resident;
    const uint loaded = live - present;
    *tile_count = MoeTileCount{live, present,
                               {params.gate_up_columns, ane ? total.x : live, 1},
                               {params.down_columns, ane ? total.x : live - skip, 1},
                               {params.gate_up_columns, present, 1}, {params.down_columns, resident - skip, 1},
                               {params.gate_up_columns, loaded, 1},
                               {params.down_columns, loaded, 1},
                               {live * (params.gate_up_columns + params.down_columns), 1, 1}};
  }
  if (params.chained) {
    device uint *counters = reinterpret_cast<device uint *>(tile_count + 1);
    for (uint word = thread_index; word < live * moe_chained_tile_words(params.down_columns); word += threads)
      counters[word] = 0;
  }
}

#define MOE_GROUP_ROUTES_BODY(Slots, Shared, Verified, lane_rows)              \
    threadgroup atomic_uint counts[Slots];                                     \
    threadgroup atomic_uint cursors[Slots];                                    \
    threadgroup uint first_rows[Slots];                                        \
    threadgroup uint4 simd_totals[Slots / 32];                                 \
    moe_group_routes_phase<Slots, Shared, Verified>(                           \
        selected, tiles, tile_count, grouped_routes, route_rows, slots,        \
        expert_slots, lane_rows, params, thread_index, threads, simd_lane,     \
        simd_group, counts, cursors, first_rows, simd_totals);
#define MOE_GROUP_ROUTES_ENTRY(Name, Slots, Shared)                            \
  [[max_total_threads_per_threadgroup(MOE_GROUP_THREADS)]] kernel void Name(   \
      device const uint *selected [[buffer(0)]],                               \
      device MoeTileDescriptor *tiles [[buffer(1)]],                           \
      device MoeTileCount *tile_count [[buffer(2)]],                           \
      device uint *grouped_routes [[buffer(3)]],                               \
      device uint *route_rows [[buffer(4)]],                                   \
      device const uint *slots [[buffer(5)]],                                  \
      device uint *expert_slots [[buffer(6)]],                                 \
      constant MoeGroupParams &params [[buffer(7)]],                           \
      uint thread_index [[thread_index_in_threadgroup]],                       \
      uint threads [[threads_per_threadgroup]],                                \
      uint simd_lane [[thread_index_in_simdgroup]],                            \
      uint simd_group [[simdgroup_index_in_threadgroup]]) {                    \
    MOE_GROUP_ROUTES_BODY(Slots, Shared, false, nullptr)                       \
  }
#define MOE_GROUP_ROUTES_VERIFIED_ENTRY(Name, Slots, Shared)                   \
  kernel void Name(                                                            \
      device const uint *selected [[buffer(0)]],                               \
      device MoeTileDescriptor *tiles [[buffer(1)]],                           \
      device MoeTileCount *tile_count [[buffer(2)]],                           \
      device uint *grouped_routes [[buffer(3)]],                               \
      device uint *route_rows [[buffer(4)]],                                   \
      device const uint *slots [[buffer(5)]],                                  \
      device uint *expert_slots [[buffer(6)]],                                 \
      device const SplashLaneRows *lane_rows [[buffer(7)]],                    \
      constant MoeGroupParams &params [[buffer(8)]],                           \
      uint thread_index [[thread_index_in_threadgroup]],                       \
      uint simd_lane [[thread_index_in_simdgroup]],                            \
      uint simd_group [[simdgroup_index_in_threadgroup]]) {                    \
    constexpr uint threads = Slots;                                            \
    MOE_GROUP_ROUTES_BODY(Slots, Shared, true, lane_rows)                      \
  }
MOE_GROUP_ROUTES_ENTRY(moe_group_routes, SPLASH_MOE_EXPERT_SLOTS, 1)
MOE_GROUP_ROUTES_ENTRY(moe_group_routes_e512, SPLASH_MOE_WIDE_EXPERT_SLOTS, 1)
MOE_GROUP_ROUTES_VERIFIED_ENTRY(moe_group_routes_verified, SPLASH_MOE_EXPERT_SLOTS, 1)
MOE_GROUP_ROUTES_VERIFIED_ENTRY(moe_group_routes_verified_e512, SPLASH_MOE_WIDE_EXPERT_SLOTS, 1)
MOE_GROUP_ROUTES_ENTRY(moe_group_routes_s2, SPLASH_MOE_EXPERT_SLOTS, 2)
MOE_GROUP_ROUTES_VERIFIED_ENTRY(moe_group_routes_verified_s2, SPLASH_MOE_EXPERT_SLOTS, 2)
MOE_GROUP_ROUTES_ENTRY(moe_group_routes_s0, SPLASH_MOE_EXPERT_SLOTS, 0)
MOE_GROUP_ROUTES_VERIFIED_ENTRY(moe_group_routes_verified_s0, SPLASH_MOE_EXPERT_SLOTS, 0)
#undef MOE_GROUP_ROUTES_VERIFIED_ENTRY
#undef MOE_GROUP_ROUTES_ENTRY
#undef MOE_GROUP_ROUTES_BODY

// Copies each grouped row's input so every expert tile is dense. Threadgroup (tile, part) copies 256 columns.
kernel void moe_gather_rows(device const bfloat *input [[buffer(0)]],
                            device const uint *grouped_routes [[buffer(1)]],
                            device const MoeTileDescriptor *tiles [[buffer(2)]],
                            device const uint *tile_count [[buffer(3)]],
                            device bfloat *grouped_input [[buffer(4)]],
                            constant MoeGatherParams &params [[buffer(5)]],
                            uint2 group [[threadgroup_position_in_grid]],
                            uint thread_index [[thread_index_in_threadgroup]]) {
  if (group.x >= *tile_count)
    return;
  const MoeTileDescriptor tile = tiles[group.x];
  const uint column = group.y * 256 + (thread_index % 32) * 8;
  for (uint row = tile.first_row + thread_index / 32; row < tile.first_row + tile.rows; row += 8) {
    const uint route = grouped_routes[row];
    *reinterpret_cast<device uint4 *>(grouped_input + ulong(row) * params.input_size + column) =
        *reinterpret_cast<device const uint4 *>(input + ulong(route / params.routes_per_row) * params.input_size +
                                                column);
  }
}

// The residual plus the weighted expert outputs, in route order, in fp32.
inline float moe_combine_value(device const bfloat *expert_output, device const uint *route_rows,
                               device const float *routing_weights, device const bfloat *residual,
                               constant MoeCombineParams &params, uint row, uint dimension) {
  float value = params.residual ? float(residual[ulong(row) * params.hidden_size + dimension]) : 0.0f;
  ulong route = ulong(row) * params.routes_per_row;
  for (uint slot = 0; slot < params.routes_per_row; ++slot) {
    // A route the verified grouping left out.
    const uint grouped = route_rows[route + slot];
    if (grouped == ~0u)
      continue;
    value += routing_weights[route + slot] *
             float(expert_output[ulong(grouped) * params.hidden_size +
                                 dimension]);
  }
  return value;
}

kernel void moe_combine(
    device const bfloat *expert_output [[buffer(0)]],
    device const uint *route_rows [[buffer(1)]],
    device const float *routing_weights [[buffer(2)]],
    device const bfloat *residual [[buffer(3)]],
    device bfloat *output [[buffer(4)]],
    constant MoeCombineParams &params [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]]) {
  uint row = group.x;
  uint dimension = group.y * 256 + thread_index;
  if (row >= params.rows || dimension >= params.hidden_size)
    return;
  output[ulong(row) * params.hidden_size + dimension] =
      bfloat(moe_combine_value(expert_output, route_rows, routing_weights, residual, params, row, dimension));
}

// moe_combine on one simdgroup per 256 values, with the same accumulation order.
kernel void moe_combine_vec(
    device const bfloat *expert_output [[buffer(0)]],
    device const uint *route_rows [[buffer(1)]],
    device const float *routing_weights [[buffer(2)]],
    device const bfloat *residual [[buffer(3)]],
    device bfloat *output [[buffer(4)]],
    constant MoeCombineParams &params [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint row = group.x;
  const uint dimension = group.y * 256 + lane * 8;
  if (row >= params.rows || dimension >= params.hidden_size)
    return;
  const ulong base = ulong(row) * params.hidden_size + dimension;
  const uint4 res = params.residual ? *reinterpret_cast<device const uint4 *>(residual + base) : uint4(0);
  float4 lo = float4(as_type<bfloat4>(res.xy));
  float4 hi = float4(as_type<bfloat4>(res.zw));
  const ulong route = ulong(row) * params.routes_per_row;
  for (uint slot = 0; slot < params.routes_per_row; ++slot) {
    const uint grouped = route_rows[route + slot];
    if (grouped == ~0u)
      continue;
    const float weight = routing_weights[route + slot];
    const uint4 exp = *reinterpret_cast<device const uint4 *>(
        expert_output + ulong(grouped) * params.hidden_size + dimension);
    lo += weight * float4(as_type<bfloat4>(exp.xy));
    hi += weight * float4(as_type<bfloat4>(exp.zw));
  }
  *reinterpret_cast<device uint4 *>(output + base) =
      uint4(as_type<uint2>(bfloat4(lo)), as_type<uint2>(bfloat4(hi)));
}

// moe_combine and then short_convolution of a verify step's rows in one dispatch; only the tape gets the
// combined rows. Threadgroup (channel group, lane).
kernel void moe_combine_convolution(
    device const bfloat *expert_output [[buffer(0)]], device const uint *route_rows [[buffer(1)]],
    device const float *routing_weights [[buffer(2)]], device const bfloat *combine_residual [[buffer(3)]],
    device const float *taps [[buffer(4)]], device const float *residual [[buffer(5)]],
    device bfloat *output [[buffer(6)]], device const SplashLaneRows *layout [[buffer(7)]],
    device const SplashTreeRow *tree [[buffer(8)]], device bfloat *tape [[buffer(9)]],
    constant MoeCombineConvolutionParams &params [[buffer(10)]], constant ulong *lanes [[buffer(11)]],
    uint2 group [[threadgroup_position_in_grid]], uint2 position [[thread_position_in_threadgroup]]) {
  constexpr int kStateRows = int(SHORT_CONVOLUTION_STATE_ROWS);
  threadgroup bfloat combined[MOE_COMBINE_CONVOLUTION_ROWS][MOE_COMBINE_CONVOLUTION_CHANNELS];
  constant ShortConvolutionParams &p = params.convolution;
  const uint lane = group.y, row = position.y, c = group.x * MOE_COMBINE_CONVOLUTION_CHANNELS + position.x;
  if (lane >= p.sequences) return;
  const SplashLaneRows rows = layout[lane];
  if (ulong(rows.first) + rows.rows > p.rows) return;
  const bool live = row < rows.rows && c < p.channels;
  const uint packed = rows.first + row;
  const ulong column = p.state_column + c;
  if (live) {
    const bfloat value = bfloat(moe_combine_value(expert_output, route_rows, routing_weights, combine_residual,
                                                  params.combine, packed, c));
    combined[row][position.x] = value;
    tape[ulong(packed) * p.state_stride + column] = value;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!live) return;
  device const bfloat *state_in = splash_lane_buffer<const bfloat>(lanes, lane);
  const auto at = [&](int t) -> bfloat {
    return t >= 0 ? combined[t][position.x] : state_in[ulong(kStateRows + t) * p.state_stride + column];
  };
  const uint path = tree[packed].ancestors;
  const int depth = int(tree[packed].depth);
  const auto back = [&](int k) { return at(short_convolution_back(path, depth, k)); };
  const bfloat own = combined[row][position.x];
  const float y = short_convolution_y(ShortConvolutionTaps<float>(taps, c), float4(0.0f), own, back(1), back(2),
                                      back(3), p.divisor);
  const ulong i = ulong(packed) * p.channels + c;
  output[i] = bfloat((p.residual ? residual[i] : 0.0f) + y);
}

// The shared expert's row is the last route of each input row; its grouped position varies by batch.
kernel void lora_shared_output(device const uint4 *rows [[buffer(0)]], device const uint *route_rows [[buffer(1)]],
                               device uint4 *grouped [[buffer(2)]], constant MoeCombineParams &p [[buffer(3)]],
                               uint2 pos [[thread_position_in_grid]]) {
  const uint dst = route_rows[(pos.y + 1) * p.routes_per_row - 1];
  const uint stride = p.hidden_size / 8;
  grouped[ulong(dst) * stride + pos.x] = rows[ulong(pos.y) * stride + pos.x];
}

// Each simdgroup corrects 32 columns of one expert tile. Load A x by token,
// not by route. Only B depends on the selected expert within a routed block.
kernel void lora_moe_activate(device const float2 *products [[buffer(0)]],
                              device const bfloat2 *t [[buffer(1)]], device const bfloat *b [[buffer(2)]],
                              device const MoeTileDescriptor *tiles [[buffer(3)]], device const uint *count [[buffer(4)]],
                              device const uint *routes [[buffer(5)]], device bfloat2 *output [[buffer(6)]],
                              constant MoeGgufGateUpParams &p [[buffer(7)]],
                              uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint index = moe_first_tile(count, p.tiles) + group.y;
  const uint width = p.output_size, first = group.x * 32;
  // A split gate/up grid has more groups than correction tiles.
  if (index >= moe_end_tile(count, p.tiles) || first >= width) return;
  const MoeTileDescriptor tile = tiles[index];
  const sgmatrix::Lane l = sgmatrix::lane_map(lane);
  constexpr uint rank = MOE_LORA_RANK;
  const uint kind = tile.expert == p.experts;
  // Compute (A x) B^T. Each lane owns two adjacent output columns of one row.
  const uint last = tile.first_row + tile.rows - 1;
  for (uint base = 0; base < tile.rows; base += 8) {
    const uint row = tile.first_row + base + l.fm;
    const uint token = routes[min(row, last)] / p.routes_per_row;
    float2 sums[2][4] = {};
#pragma unroll
    for (uint side = 0; side < 2; ++side) {
      const uint offset = (4 * token + 2 * kind + side) * rank + l.fn;
      device const bfloat *w = b + ((2 * tile.expert + side) * width + first + l.fn) * rank + l.fm;
#pragma unroll
      for (uint k = 0; k < rank; k += 8) {
        const float2 x = float2(t[(offset + k) / 2]);
#pragma unroll
        for (uint j = 0; j < 4; ++j) {
          device const bfloat *a = w + 8 * j * rank + k;
          sgmatrix::mma_acc<float>(sums[side][j], x, float2(a[0], a[rank]));
        }
      }
    }
    if (row > last) continue;
#pragma unroll
    for (uint j = 0; j < 4; ++j) {
      const uint c = (first + l.fn + 8 * j) / 2;
      const uint at = row * width + c;
      const bfloat2 gate = bfloat2(products[at] + sums[0][j]);
      const bfloat2 up = bfloat2(products[at + width / 2] + sums[1][j]);
      output[row * (width / 2) + c] = bfloat2(splash_silu(float2(gate)) * float2(up));
    }
  }
}

// B is common to the routed down projections. Reduce the weighted rank vectors
// before multiplying by B, with a separate vector for the shared expert.
kernel void lora_moe_reduce(device const bfloat4 *inter [[buffer(0)]], device const bfloat4 *a [[buffer(1)]],
                            device const uint *selected [[buffer(2)]], device const uint *route_rows [[buffer(3)]],
                            device const float *weights [[buffer(4)]], device float2 *t [[buffer(5)]],
                            constant MoeGatherParams &p [[buffer(6)]], uint2 group [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]], uint slot [[simdgroup_index_in_threadgroup]]) {
  // Reuse each intermediate vector across four consecutive rows of A.
  constexpr uint ranks = MOE_LORA_REDUCE_RANKS;
  static_assert(ranks == 4, "one float4 of rank values per route");
  threadgroup float4 partial[32];
  const uint route = group.y * p.routes_per_row + slot;
  const uint row = route_rows[route], quads = p.input_size / 4;
  const uint first = group.x * ranks;
  float4 sum = 0;
  if (row != ~0u) {
    device const bfloat4 *x = inter + row * quads;
    device const bfloat4 *w = a + (selected[route] * MOE_LORA_RANK + first) * quads;
    for (uint i = lane; i < quads; i += 32) {
      const float4 v = float4(x[i]);
#pragma unroll
      for (uint j = 0; j < ranks; ++j) sum[j] += dot(float4(w[j * quads + i]), v);
    }
  }
  const float4 value = simd_sum(sum);
  if (!lane) partial[slot] = value * weights[route];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!slot && !lane) {
    const uint shared = p.routes_per_row - 1;
    float4 routed = 0;
    for (uint i = 0; i < shared; ++i) routed += partial[i];
#pragma unroll
    for (uint j = 0; j < ranks; ++j)
      t[group.y * MOE_LORA_RANK + first + j] = float2(routed[j], partial[shared][j]);
  }
}

// A simdgroup writes two rows of 128 columns. Each lane reuses four B pairs
// across both rows and one rank vector across the four columns.
kernel void lora_moe_combine(device const bfloat4 *output [[buffer(0)]], device const uint *rows [[buffer(1)]],
                             device const float *weights [[buffer(2)]], device const bfloat4 *residual [[buffer(3)]],
                             device bfloat4 *y [[buffer(4)]], device const float2 *t [[buffer(5)]],
                             device const bfloat2 *b [[buffer(6)]], constant MoeCombineParams &p [[buffer(7)]],
                             uint2 pos [[thread_position_in_grid]]) {
  const uint first = 2 * pos.y, stride = p.hidden_size / 4;
  float2 delta[2][4] = {};
#pragma unroll
  for (uint i = 0; i < MOE_LORA_RANK; ++i) {
    float2 w[4];
#pragma unroll
    for (uint j = 0; j < 4; ++j) w[j] = float2(b[i * p.hidden_size + 4 * pos.x + j]);
#pragma unroll
    for (uint r = 0; r < 2; ++r) {
      const float2 x = t[min(first + r, p.rows - 1) * MOE_LORA_RANK + i];
#pragma unroll
      for (uint j = 0; j < 4; ++j) delta[r][j] += x * w[j];
    }
  }
#pragma unroll
  for (uint r = 0; r < 2; ++r) {
    const uint row = first + r;
    if (row >= p.rows) return;
    const uint at = row * stride + pos.x;
    float4 sum = p.residual ? float4(residual[at]) : float4(0);
    for (uint slot = 0; slot < p.routes_per_row; ++slot) {
      const uint route = row * p.routes_per_row + slot;
      const uint grouped = rows[route];
      if (grouped != ~0u) sum += weights[route] * float4(output[grouped * stride + pos.x]);
    }
    // Add both corrections to the fp32 route sum before rounding once.
#pragma unroll
    for (uint j = 0; j < 4; ++j) sum[j] = sum[j] + delta[r][j].x + delta[r][j].y;
    y[at] = bfloat4(sum);
  }
}
