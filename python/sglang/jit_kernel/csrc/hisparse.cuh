#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <sgl_kernel/deepseek_v4/kvcacheio.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cuda_runtime.h>
#include <stdexcept>
#include <stdint.h>
#include <string>

namespace {

constexpr int WARP_SIZE = 32;
constexpr int32_t TOKEN_HIT = 0xFFFFFFFF;
constexpr int32_t HASH_EMPTY = -1;

// Knuth multiplicative hash for open-addressing table of size hash_size.
__device__ __forceinline__ int hash_slot(int32_t key, int hash_size) {
  return ((uint32_t)key * 2654435761u) % (uint32_t)hash_size;
}

__device__ __forceinline__ void
transfer_item_warp(int32_t lane_id, const void* src_addr, void* dst_addr, int64_t item_size_bytes) {
  // 128-bit bulk transfer via paired 64-bit loads (avoids alignment issues with uint4)
  const int total_pairs = item_size_bytes / 16;  // number of 16-byte chunks
  {
    const uint64_t* __restrict__ src = static_cast<const uint64_t*>(src_addr);
    uint64_t* __restrict__ dst = static_cast<uint64_t*>(dst_addr);
    for (int j = lane_id; j < total_pairs; j += WARP_SIZE) {
      uint64_t lo, hi;
      const uint64_t* s = src + j * 2;
      asm volatile("ld.global.nc.v2.b64 {%0,%1},[%2];" : "=l"(lo), "=l"(hi) : "l"(s) : "memory");
      uint64_t* d = dst + j * 2;
      asm volatile("st.global.cg.v2.b64 [%0],{%1,%2};" ::"l"(d), "l"(lo), "l"(hi) : "memory");
    }
  }

  // Tail: 64-bit for remaining 8-byte chunk (if item_size not multiple of 16)
  const int tail_8B = (item_size_bytes - total_pairs * 16) / 8;
  if (tail_8B > 0 && lane_id < tail_8B) {
    const uint64_t* __restrict__ src8 =
        reinterpret_cast<const uint64_t*>(static_cast<const char*>(src_addr) + total_pairs * 16);
    uint64_t* __restrict__ dst8 = reinterpret_cast<uint64_t*>(static_cast<char*>(dst_addr) + total_pairs * 16);
    uint64_t tmp;
    asm volatile("ld.global.nc.b64 %0,[%1];" : "=l"(tmp) : "l"(src8 + lane_id) : "memory");
    asm volatile("st.global.cg.b64 [%0],%1;" ::"l"(dst8 + lane_id), "l"(tmp) : "memory");
  }
}

__device__ __forceinline__ int warp_inclusive_scan(int* s_data, int lane_id, int offset, int count, int accumulator) {
  int idx = lane_id + offset;
  int val = (idx < count) ? s_data[idx] : 0;

#pragma unroll
  for (int i = 1; i < 32; i *= 2) {
    int n = __shfl_up_sync(0xffffffff, val, i);
    if (lane_id >= i) val += n;
  }
  val += accumulator;
  if (idx < count) {
    s_data[idx] = val;
  }
  accumulator = __shfl_sync(0xffffffff, val, 31);
  return accumulator;
}

// Shared memory size calculation for dynamic allocation.
// Layout: int32_t region (4-byte aligned) followed by int16_t region (2-byte aligned).
template <int NUM_TOP_K, int HOT_BUFFER_SIZE>
struct SmemLayout {
  static constexpr int HASH_SIZE = NUM_TOP_K * 2;
  static constexpr int NUM_BUFFER_CHUNKS = (HOT_BUFFER_SIZE + WARP_SIZE - 1) / WARP_SIZE;
  // int32_t region: top_k_tokens + chunk_offset + evict_chunk_offset + hash_keys + total_hits + newest_hit
  static constexpr int TOTAL_INT32 = NUM_TOP_K + (NUM_BUFFER_CHUNKS + 1) + (NUM_BUFFER_CHUNKS + 1) + HASH_SIZE + 2;
  // int16_t region: lru_slots_out + hash_vals
  static constexpr int TOTAL_INT16 = HOT_BUFFER_SIZE + HASH_SIZE;
  static constexpr size_t BYTES = TOTAL_INT32 * sizeof(int32_t) + TOTAL_INT16 * sizeof(int16_t);
};

// Each block processes one request
// req_pool_indices and seq_lens can each be int32_t or int64_t
// Layout: [HOT_BUFFER_SIZE slots for LRU] + [page_size slots for newest token]
// newest_slot is at HOT_BUFFER_SIZE (first position of extra page)
//
// IsDsv4Layout selects the miss-copy addressing:
//   false -> generic byte-stride: device + host both linear, stride = item_size_bytes
//   true  -> DSv4 page-padded device + linear host (kvcacheio.cuh hardcoded constants)
template <
    int BLOCK_SIZE,
    int NUM_TOP_K,
    int HOT_BUFFER_SIZE,
    bool IsMLA,
    bool IsDsv4Layout,
    typename SeqLensT,
    typename ReqPoolIndicesT>
__global__ void load_cache_to_device_buffer_kernel(
    const int32_t* __restrict__ top_k_tokens,
    int32_t* __restrict__ device_buffer_tokens,
    const int64_t* __restrict__ host_cache_locs,
    const int32_t* __restrict__ device_buffer_locs,
    const void* __restrict__ host_cache_k,
    const void* __restrict__ host_cache_v,
    void* __restrict__ device_buffer_k,
    void* __restrict__ device_buffer_v,
    int32_t* __restrict__ top_k_device_locs,
    const ReqPoolIndicesT* __restrict__ req_pool_indices,
    const SeqLensT* __restrict__ seq_lens,
    int16_t* __restrict__ lru_slots,
    const int32_t* __restrict__ num_real_reqs,
    int64_t buffer_stride_0,
    int64_t host_stride,
    int64_t lru_slot_stride_0,
    int64_t top_k_tokens_stride,
    int64_t top_k_device_locs_stride,
    int64_t page_size,
    int64_t item_size_bytes) {
  static_assert(!IsDsv4Layout || IsMLA, "DSv4 page-padded layout is K-only (MLA).");
  // todo hisparse: support page wise sparsity
  constexpr int NUM_WARPS = BLOCK_SIZE / WARP_SIZE;
  constexpr int NUM_TOKEN_CHUNKS = (NUM_TOP_K + WARP_SIZE - 1) / WARP_SIZE;
  constexpr int NUM_BUFFER_CHUNKS = (HOT_BUFFER_SIZE + WARP_SIZE - 1) / WARP_SIZE;

  const int bid = blockIdx.x;
  // Early exit for padded blocks (CUDA graph pads batch to a captured size)
  if (bid >= num_real_reqs[0]) return;

  const int tid = threadIdx.x;
  const int warp_id = tid / WARP_SIZE;
  const int lane_id = tid % WARP_SIZE;
  const unsigned int lanes_before = ((unsigned int)1 << lane_id) - 1;

  const int64_t rid = req_pool_indices[bid];
  const int64_t seq_len = seq_lens[bid];

  // Calculate offsets for this request
  const int32_t* req_top_k_tokens = top_k_tokens + bid * top_k_tokens_stride;
  int32_t* req_top_k_device_locs = top_k_device_locs + bid * top_k_device_locs_stride;

  const int64_t buffer_offset = rid * buffer_stride_0;
  int32_t* req_device_buffer_tokens = device_buffer_tokens + buffer_offset;
  const int32_t* req_device_buffer_locs = device_buffer_locs + buffer_offset;
  const int64_t* req_host_cache_locs = host_cache_locs + rid * host_stride;
  int16_t* req_lru_slots = lru_slots + rid * lru_slot_stride_0;

  // Fast path: short sequences have all tokens in the device buffer in order.
  if (seq_len <= HOT_BUFFER_SIZE) {
    const int count = (seq_len < NUM_TOP_K) ? static_cast<int>(seq_len) : NUM_TOP_K;
    for (int i = tid; i < count; i += BLOCK_SIZE) {
      int32_t token_pos = req_top_k_tokens[i];
      if (token_pos >= 0) {
        req_top_k_device_locs[i] = req_device_buffer_locs[token_pos];
      }
    }
    return;
  }

  // Dynamic shared memory layout: int32_t arrays first, then int16_t arrays.
  extern __shared__ char smem_raw[];
  using Layout = SmemLayout<NUM_TOP_K, HOT_BUFFER_SIZE>;
  constexpr int HASH_SIZE = Layout::HASH_SIZE;

  int32_t* smem_i32 = reinterpret_cast<int32_t*>(smem_raw);
  // Top-k token positions; reused as miss-token scratch in the copy phase
  int32_t* s_top_k_tokens = smem_i32;
  // Prefix-sum offsets for hit counting and miss counting
  int32_t* s_chunk_offset = s_top_k_tokens + NUM_TOP_K;
  // Prefix-sum offsets for evictable counting
  int32_t* s_evict_chunk_offset = s_chunk_offset + (NUM_BUFFER_CHUNKS + 1);
  // Open-addressing hash table: top-k token_id -> top-k index (keys)
  int32_t* s_hash_keys = s_evict_chunk_offset + (NUM_BUFFER_CHUNKS + 1);
  // Scalar counters
  int32_t& s_total_hits = s_hash_keys[HASH_SIZE];
  int32_t& s_newest_hit = s_hash_keys[HASH_SIZE + 1];

  int16_t* smem_i16 = reinterpret_cast<int16_t*>(smem_i32 + Layout::TOTAL_INT32);
  // Compacted slot ordering: [hits fwd->  ...  <-evictables bwd]
  int16_t* s_lru_slots_out = smem_i16;
  // Open-addressing hash table: top-k token_id -> top-k index (values)
  int16_t* s_hash_vals = s_lru_slots_out + HOT_BUFFER_SIZE;

  // Initialize shared memory: counters, hash table, prefix-sum offsets.
  if (tid == 0) {
    s_total_hits = 0;
    s_newest_hit = 0;
  }
  for (int i = tid; i < HASH_SIZE; i += BLOCK_SIZE) {
    s_hash_keys[i] = HASH_EMPTY;
  }
  for (int i = tid; i < NUM_BUFFER_CHUNKS + 1; i += BLOCK_SIZE) {
    s_chunk_offset[i] = 0;
    s_evict_chunk_offset[i] = 0;
  }
  __syncthreads();

  const int newest_slot = HOT_BUFFER_SIZE;
  const int32_t newest_token = seq_len - 1;

  // Insert top-k tokens into shared-memory hash table.
  for (int i = tid; i < NUM_TOP_K; i += BLOCK_SIZE) {
    int32_t token_idx = req_top_k_tokens[i];
    if (token_idx == newest_token) {
      // If topk includes the latest token, bind its canonical occurrence to newest_slot (at HOT_BUFFER_SIZE) and mark
      // it as a hit. newest_slot is at the first position of the extra page, excluded from LRU tracking.
      s_top_k_tokens[i] = TOKEN_HIT;
      req_top_k_device_locs[i] = req_device_buffer_locs[newest_slot];
      s_newest_hit = 1;
    } else {
      int slot = hash_slot(token_idx, HASH_SIZE);
      while (true) {
        int32_t old = atomicCAS(&s_hash_keys[slot], HASH_EMPTY, token_idx);
        if (old == HASH_EMPTY || old == token_idx) {
          s_hash_vals[slot] = static_cast<int16_t>(i);
          break;
        }
        slot = (slot + 1) % HASH_SIZE;
      }
      s_top_k_tokens[i] = token_idx;
    }
  }
  __syncthreads();

  constexpr int ITERATIONS_PER_WARP_BUFFER = (NUM_BUFFER_CHUNKS + NUM_WARPS - 1) / NUM_WARPS;
  int total_hit_count = 0;
  int total_evict_count = 0;
  for (int iter = 0; iter < ITERATIONS_PER_WARP_BUFFER; iter++) {
    int chunk_idx = warp_id + iter * NUM_WARPS;
    bool has_valid_chunk = chunk_idx < NUM_BUFFER_CHUNKS;

    const int slot_idx = chunk_idx * WARP_SIZE + lane_id;
    const bool has_valid_slot = has_valid_chunk && (slot_idx < HOT_BUFFER_SIZE);
    const int16_t buf_slot = has_valid_slot ? req_lru_slots[slot_idx] : -1;
    int32_t my_buffer_token = (buf_slot >= 0) ? req_device_buffer_tokens[buf_slot] : -1;
    int my_found_top_k_idx = -1;
    if (my_buffer_token >= 0) {
      int h = hash_slot(my_buffer_token, HASH_SIZE);
      while (true) {
        int32_t k = s_hash_keys[h];
        if (k == my_buffer_token) {
          my_found_top_k_idx = static_cast<int32_t>(s_hash_vals[h]);
          break;
        }
        if (k == HASH_EMPTY) break;
        h = (h + 1) % HASH_SIZE;
      }
    }
    bool is_hit = my_found_top_k_idx >= 0;
    bool is_evictable = has_valid_slot && !is_hit;

    // Record hits
    if (is_hit) {
      s_top_k_tokens[my_found_top_k_idx] = TOKEN_HIT;
      req_top_k_device_locs[my_found_top_k_idx] = req_device_buffer_locs[buf_slot];
    }

    int local_hit_offset = 0;
    int local_evict_offset = 0;
    if (has_valid_chunk) {
      const unsigned int hit_mask = __ballot_sync(0xFFFFFFFF, is_hit);
      const unsigned int evict_mask = __ballot_sync(0xFFFFFFFF, is_evictable);
      local_hit_offset = __popc(hit_mask & lanes_before);
      local_evict_offset = __popc(evict_mask & lanes_before);
      if (lane_id == 0) {
        s_chunk_offset[chunk_idx + 1] = __popc(hit_mask);
        s_evict_chunk_offset[chunk_idx + 1] = __popc(evict_mask);
      }
    }
    __syncthreads();

    if (warp_id == 0) {
      total_hit_count =
          warp_inclusive_scan(s_chunk_offset, lane_id, chunk_idx + 1, NUM_BUFFER_CHUNKS + 1, total_hit_count);
      total_evict_count =
          warp_inclusive_scan(s_evict_chunk_offset, lane_id, chunk_idx + 1, NUM_BUFFER_CHUNKS + 1, total_evict_count);
      if (tid == 0) {
        s_total_hits = total_hit_count;
      }
    }
    __syncthreads();

    // Hits grow forward from index 0
    if (is_hit) {
      int hit_offset = s_chunk_offset[chunk_idx] + local_hit_offset;
      s_lru_slots_out[hit_offset] = buf_slot;
    }
    // Evictables grow backward from HOT_BUFFER_SIZE - 1
    if (is_evictable) {
      int evict_offset = s_evict_chunk_offset[chunk_idx] + local_evict_offset;
      s_lru_slots_out[HOT_BUFFER_SIZE - 1 - evict_offset] = buf_slot;
    }
  }
  __syncthreads();

  // Reset offsets for the miss counting phase (only NUM_TOKEN_CHUNKS + 1 entries needed).
  for (int i = tid; i < NUM_TOKEN_CHUNKS + 1; i += BLOCK_SIZE) {
    s_chunk_offset[i] = 0;
  }
  __syncthreads();

  // Third pass to identify misses and their evictable slots
  int total_misses = 0;
  constexpr int ITERATIONS_PER_WARP_TOKEN = (NUM_TOKEN_CHUNKS + NUM_WARPS - 1) / NUM_WARPS;
  for (int iter = 0; iter < ITERATIONS_PER_WARP_TOKEN; iter++) {
    int chunk_idx = warp_id + iter * NUM_WARPS;
    bool has_valid_chunk = chunk_idx < NUM_TOKEN_CHUNKS;

    const int chunk_token_start = chunk_idx * WARP_SIZE;
    const int my_token_idx = chunk_token_start + lane_id;
    const bool has_valid_token = has_valid_chunk && (my_token_idx < NUM_TOP_K);

    int32_t my_token = 0;
    bool is_miss = false;
    int local_miss_offset = 0;

    if (has_valid_token) {
      is_miss = s_top_k_tokens[my_token_idx] != TOKEN_HIT;
      if (is_miss) {
        my_token = s_top_k_tokens[my_token_idx];
      }
    }

    if (has_valid_chunk) {
      const unsigned int miss_mask = __ballot_sync(0xFFFFFFFF, is_miss);
      local_miss_offset = __popc(miss_mask & lanes_before);
      const int warp_miss_count = __popc(miss_mask);
      if (lane_id == 0) {
        s_chunk_offset[chunk_idx + 1] = warp_miss_count;
      }
    }
    __syncthreads();

    if (warp_id == 0) {
      total_misses = warp_inclusive_scan(s_chunk_offset, lane_id, chunk_idx + 1, NUM_TOKEN_CHUNKS + 1, total_misses);
    }
    __syncthreads();

    if (is_miss) {
      int miss_offset = s_chunk_offset[chunk_idx] + local_miss_offset;
      int16_t evict_slot = s_lru_slots_out[HOT_BUFFER_SIZE - 1 - miss_offset];
      // Reuse s_top_k_tokens as miss scratch: miss_offset < my_token_idx always
      // holds (hits are skipped), so compacted writes never overrun pending reads.
      s_top_k_tokens[miss_offset] = my_token;
      req_top_k_device_locs[my_token_idx] = req_device_buffer_locs[evict_slot];
      req_device_buffer_tokens[evict_slot] = my_token;
    }
  }
  __syncthreads();

  total_misses = NUM_TOP_K - s_total_hits - s_newest_hit;
  // Write back LRU order: evictables at front (LRU), hits at back (MRU).
  {
    const int total_evictable = HOT_BUFFER_SIZE - s_total_hits;
    for (int i = tid; i < HOT_BUFFER_SIZE; i += BLOCK_SIZE) {
      if (i < total_misses) {
        // Misses: just loaded from host, place right before hits
        req_lru_slots[total_evictable - total_misses + i] = s_lru_slots_out[HOT_BUFFER_SIZE - 1 - i];
      } else if (i < total_evictable) {
        // Remaining evictables: truly stale, dest at LRU front
        req_lru_slots[i - total_misses] = s_lru_slots_out[HOT_BUFFER_SIZE - 1 - i];
      } else {
        // Hits: source at forward end, dest at MRU back
        req_lru_slots[i] = s_lru_slots_out[i - total_evictable];
      }
    }
  }

  // each warp copies one miss directly, can be separated into a new kernel if parallelism is a concern
  for (int miss_idx = warp_id; miss_idx < total_misses; miss_idx += NUM_WARPS) {
    const int32_t miss_token = s_top_k_tokens[miss_idx];
    const int16_t evict_slot = s_lru_slots_out[HOT_BUFFER_SIZE - 1 - miss_idx];

    const int64_t src_loc = req_host_cache_locs[miss_token];
    const int64_t dst_loc = static_cast<int64_t>(req_device_buffer_locs[evict_slot]);

    if constexpr (IsDsv4Layout) {
      // DSv4 path: page-padded device layout + linear host layout, K-only.
      // Uses kvcacheio.cuh's hardcoded constants (kGPUPageSize=64, kCPUItemBytes=584).
      device::hisparse::transfer_item<device::hisparse::TransferDirection::HostToDevice>(
          /*dst_cache=*/device_buffer_k,
          /*src_cache=*/const_cast<void*>(host_cache_k),
          /*dst_index=*/static_cast<int32_t>(dst_loc),
          /*src_index=*/static_cast<int32_t>(src_loc));
    } else {
      // Generic path: device + host both linear, stride = item_size_bytes.
      const auto src_k = static_cast<const char*>(host_cache_k) + src_loc * item_size_bytes;
      auto dst_k = static_cast<char*>(device_buffer_k) + dst_loc * item_size_bytes;
      transfer_item_warp(lane_id, src_k, dst_k, item_size_bytes);

      if constexpr (!IsMLA) {
        const auto src_v = static_cast<const char*>(host_cache_v) + src_loc * item_size_bytes;
        auto dst_v = static_cast<char*>(device_buffer_v) + dst_loc * item_size_bytes;
        transfer_item_warp(lane_id, src_v, dst_v, item_size_bytes);
      }
    }
  }
}

// Head-wise MHA swap-in scaffold.
//
// Each block copies one (request, kv_head, topk_position) item:
//   host_cache_{k,v}[host_loc, kv_head, :]
//     -> device_buffer_{k,v}[device_loc, kv_head, :]
//
// This is intentionally simpler than load_cache_to_device_buffer_kernel:
// it does not manage LRU state, hit detection, or device-to-device newest-token
// copies. It is a CUDA replacement scaffold for the Python head-wise H2D path
// in SparseFlashInferAttnBackend::_swap_in_layer_to_fixed_slots.
template <int BLOCK_SIZE, int NUM_TOP_K, typename SeqLensT, typename ReqPoolIndicesT>
__global__ void load_headwise_cache_to_device_buffer_kernel(
    const int32_t* __restrict__ top_k_tokens,
    const int64_t* __restrict__ host_cache_locs,
    const int64_t* __restrict__ fixed_device_locs,
    const void* __restrict__ host_cache_k,
    const void* __restrict__ host_cache_v,
    void* __restrict__ device_buffer_k,
    void* __restrict__ device_buffer_v,
    const ReqPoolIndicesT* __restrict__ req_pool_indices,
    const SeqLensT* __restrict__ seq_lens,
    const int32_t* __restrict__ num_real_reqs,
    int64_t top_k_tokens_stride_0,
    int64_t top_k_tokens_stride_1,
    int64_t fixed_locs_stride_0,
    int64_t fixed_locs_stride_1,
    int64_t host_cache_locs_stride_0,
    int64_t host_k_stride_0,
    int64_t host_k_stride_1,
    int64_t host_v_stride_0,
    int64_t host_v_stride_1,
    int64_t device_k_stride_0,
    int64_t device_k_stride_1,
    int64_t device_v_stride_0,
    int64_t device_v_stride_1,
    int64_t dtype_size_bytes,
    int64_t item_size_bytes) {
  const int bid = blockIdx.x;
  const int kv_head = blockIdx.y;
  const int topk_idx = blockIdx.z;
  if (bid >= num_real_reqs[0]) return;

  const int tid = threadIdx.x;
  if (tid >= WARP_SIZE) return;
  const int lane_id = tid % WARP_SIZE;

  const int64_t req_idx = req_pool_indices[bid];
  const int64_t seq_len = seq_lens[bid];
  const int32_t token_pos =
      top_k_tokens[bid * top_k_tokens_stride_0 + kv_head * top_k_tokens_stride_1 + topk_idx];

  if (token_pos < 0 || token_pos >= seq_len) return;

  const int64_t host_loc = host_cache_locs[req_idx * host_cache_locs_stride_0 + token_pos];
  if (host_loc < 0) return;

  const int64_t device_loc = fixed_device_locs[bid * fixed_locs_stride_0 + kv_head * fixed_locs_stride_1 + topk_idx];
  if (device_loc < 0) return;

  const auto src_k = static_cast<const char*>(host_cache_k) +
                     (host_loc * host_k_stride_0 + kv_head * host_k_stride_1) * dtype_size_bytes;
  auto dst_k = static_cast<char*>(device_buffer_k) +
               (device_loc * device_k_stride_0 + kv_head * device_k_stride_1) * dtype_size_bytes;
  transfer_item_warp(lane_id, src_k, dst_k, item_size_bytes);

  if (host_cache_v != nullptr && device_buffer_v != nullptr) {
    const auto src_v = static_cast<const char*>(host_cache_v) +
                       (host_loc * host_v_stride_0 + kv_head * host_v_stride_1) * dtype_size_bytes;
    auto dst_v = static_cast<char*>(device_buffer_v) +
                 (device_loc * device_v_stride_0 + kv_head * device_v_stride_1) * dtype_size_bytes;
    transfer_item_warp(lane_id, src_v, dst_v, item_size_bytes);
  }
}

template <int BLOCK_SIZE, int NUM_TOP_K, int HOT_BUFFER_SIZE, bool IsMLA, bool IsDsv4Layout>
void load_cache_to_device_buffer(
    tvm::ffi::TensorView top_k_tokens,
    tvm::ffi::TensorView device_buffer_tokens,
    tvm::ffi::TensorView host_cache_locs,
    tvm::ffi::TensorView device_buffer_locs,
    tvm::ffi::TensorView host_cache_k,
    tvm::ffi::TensorView host_cache_v,
    tvm::ffi::TensorView device_buffer_k,
    tvm::ffi::TensorView device_buffer_v,
    tvm::ffi::TensorView top_k_device_locs,
    tvm::ffi::TensorView req_pool_indices,
    tvm::ffi::TensorView seq_lens,
    tvm::ffi::TensorView lru_slots,
    tvm::ffi::TensorView num_real_reqs,
    int64_t page_size,
    int64_t item_size_bytes) {
  using namespace host;

  const int64_t bs = top_k_tokens.shape()[0];
  const int64_t host_stride = host_cache_locs.shape()[1];
  const int64_t buffer_stride_0 = device_buffer_tokens.strides()[0];
  const int64_t lru_slot_stride_0 = lru_slots.strides()[0];
  const int64_t top_k_tokens_stride = top_k_tokens.strides()[0];
  const int64_t top_k_device_locs_stride = top_k_device_locs.strides()[0];
  const auto device = LaunchKernel::resolve_device(top_k_tokens.device());

  // Generic lambda: int32/int64 kernel variants are compiled for both
  // seq_lens and req_pool_indices; the correct combo is selected at runtime.
  auto launch = [&](auto kernel_fn, const auto* seq_lens_ptr, const auto* req_pool_indices_ptr) {
    constexpr size_t smem_bytes = SmemLayout<NUM_TOP_K, HOT_BUFFER_SIZE>::BYTES;
    if constexpr (smem_bytes > 48u * 1024u) {
      cudaFuncSetAttribute(kernel_fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
    }
    LaunchKernel(bs, BLOCK_SIZE, device, smem_bytes)(
        kernel_fn,
        static_cast<const int32_t*>(top_k_tokens.data_ptr()),
        static_cast<int32_t*>(device_buffer_tokens.data_ptr()),
        static_cast<const int64_t*>(host_cache_locs.data_ptr()),
        static_cast<const int32_t*>(device_buffer_locs.data_ptr()),
        host_cache_k.data_ptr(),
        (IsMLA || host_cache_v.ndim() == 0) ? (const void*)nullptr : host_cache_v.data_ptr(),
        device_buffer_k.data_ptr(),
        (IsMLA || device_buffer_v.ndim() == 0) ? (void*)nullptr : device_buffer_v.data_ptr(),
        static_cast<int32_t*>(top_k_device_locs.data_ptr()),
        req_pool_indices_ptr,
        seq_lens_ptr,
        static_cast<int16_t*>(lru_slots.data_ptr()),
        static_cast<const int32_t*>(num_real_reqs.data_ptr()),
        buffer_stride_0,
        host_stride,
        lru_slot_stride_0,
        top_k_tokens_stride,
        top_k_device_locs_stride,
        page_size,
        item_size_bytes);
  };

  const auto seq_dtype = seq_lens.dtype();
  const auto rpi_dtype = req_pool_indices.dtype();
  const bool seq_is_i64 = (seq_dtype.code == kDLInt && seq_dtype.bits == 64);
  const bool rpi_is_i64 = (rpi_dtype.code == kDLInt && rpi_dtype.bits == 64);

  if (seq_is_i64 && rpi_is_i64) {
    launch(
        load_cache_to_device_buffer_kernel<
            BLOCK_SIZE,
            NUM_TOP_K,
            HOT_BUFFER_SIZE,
            IsMLA,
            IsDsv4Layout,
            int64_t,
            int64_t>,
        static_cast<const int64_t*>(seq_lens.data_ptr()),
        static_cast<const int64_t*>(req_pool_indices.data_ptr()));
  } else if (seq_is_i64 && !rpi_is_i64) {
    launch(
        load_cache_to_device_buffer_kernel<
            BLOCK_SIZE,
            NUM_TOP_K,
            HOT_BUFFER_SIZE,
            IsMLA,
            IsDsv4Layout,
            int64_t,
            int32_t>,
        static_cast<const int64_t*>(seq_lens.data_ptr()),
        static_cast<const int32_t*>(req_pool_indices.data_ptr()));
  } else if (!seq_is_i64 && rpi_is_i64) {
    launch(
        load_cache_to_device_buffer_kernel<
            BLOCK_SIZE,
            NUM_TOP_K,
            HOT_BUFFER_SIZE,
            IsMLA,
            IsDsv4Layout,
            int32_t,
            int64_t>,
        static_cast<const int32_t*>(seq_lens.data_ptr()),
        static_cast<const int64_t*>(req_pool_indices.data_ptr()));
  } else {
    launch(
        load_cache_to_device_buffer_kernel<
            BLOCK_SIZE,
            NUM_TOP_K,
            HOT_BUFFER_SIZE,
            IsMLA,
            IsDsv4Layout,
            int32_t,
            int32_t>,
        static_cast<const int32_t*>(seq_lens.data_ptr()),
        static_cast<const int32_t*>(req_pool_indices.data_ptr()));
  }
}

template <int BLOCK_SIZE, int NUM_TOP_K>
void load_headwise_cache_to_device_buffer(
    tvm::ffi::TensorView top_k_tokens,
    tvm::ffi::TensorView host_cache_locs,
    tvm::ffi::TensorView fixed_device_locs,
    tvm::ffi::TensorView host_cache_k,
    tvm::ffi::TensorView host_cache_v,
    tvm::ffi::TensorView device_buffer_k,
    tvm::ffi::TensorView device_buffer_v,
    tvm::ffi::TensorView req_pool_indices,
    tvm::ffi::TensorView seq_lens,
    tvm::ffi::TensorView num_real_reqs,
    int64_t item_size_bytes) {
  using namespace host;

  const int64_t bs = top_k_tokens.shape()[0];
  const int64_t kv_heads = top_k_tokens.shape()[1];
  const auto device = LaunchKernel::resolve_device(top_k_tokens.device());
  const dim3 grid(bs, kv_heads, NUM_TOP_K);

  const int64_t dtype_size_bytes = host_cache_k.dtype().bits / 8;

  auto launch = [&](auto kernel_fn, const auto* seq_lens_ptr, const auto* req_pool_indices_ptr) {
    LaunchKernel(grid, BLOCK_SIZE, device, 0)(
        kernel_fn,
        static_cast<const int32_t*>(top_k_tokens.data_ptr()),
        static_cast<const int64_t*>(host_cache_locs.data_ptr()),
        static_cast<const int64_t*>(fixed_device_locs.data_ptr()),
        host_cache_k.data_ptr(),
        host_cache_v.ndim() == 0 ? (const void*)nullptr : host_cache_v.data_ptr(),
        device_buffer_k.data_ptr(),
        device_buffer_v.ndim() == 0 ? (void*)nullptr : device_buffer_v.data_ptr(),
        req_pool_indices_ptr,
        seq_lens_ptr,
        static_cast<const int32_t*>(num_real_reqs.data_ptr()),
        top_k_tokens.strides()[0],
        top_k_tokens.strides()[1],
        fixed_device_locs.strides()[0],
        fixed_device_locs.strides()[1],
        host_cache_locs.strides()[0],
        host_cache_k.strides()[0],
        host_cache_k.strides()[1],
        host_cache_v.ndim() == 0 ? 0 : host_cache_v.strides()[0],
        host_cache_v.ndim() == 0 ? 0 : host_cache_v.strides()[1],
        device_buffer_k.strides()[0],
        device_buffer_k.strides()[1],
        device_buffer_v.ndim() == 0 ? 0 : device_buffer_v.strides()[0],
        device_buffer_v.ndim() == 0 ? 0 : device_buffer_v.strides()[1],
        dtype_size_bytes,
        item_size_bytes);
  };

  const auto seq_dtype = seq_lens.dtype();
  const auto rpi_dtype = req_pool_indices.dtype();
  const bool seq_is_i64 = (seq_dtype.code == kDLInt && seq_dtype.bits == 64);
  const bool rpi_is_i64 = (rpi_dtype.code == kDLInt && rpi_dtype.bits == 64);

  if (seq_is_i64 && rpi_is_i64) {
    launch(
        load_headwise_cache_to_device_buffer_kernel<BLOCK_SIZE, NUM_TOP_K, int64_t, int64_t>,
        static_cast<const int64_t*>(seq_lens.data_ptr()),
        static_cast<const int64_t*>(req_pool_indices.data_ptr()));
  } else if (seq_is_i64 && !rpi_is_i64) {
    launch(
        load_headwise_cache_to_device_buffer_kernel<BLOCK_SIZE, NUM_TOP_K, int64_t, int32_t>,
        static_cast<const int64_t*>(seq_lens.data_ptr()),
        static_cast<const int32_t*>(req_pool_indices.data_ptr()));
  } else if (!seq_is_i64 && rpi_is_i64) {
    launch(
        load_headwise_cache_to_device_buffer_kernel<BLOCK_SIZE, NUM_TOP_K, int32_t, int64_t>,
        static_cast<const int32_t*>(seq_lens.data_ptr()),
        static_cast<const int64_t*>(req_pool_indices.data_ptr()));
  } else {
    launch(
        load_headwise_cache_to_device_buffer_kernel<BLOCK_SIZE, NUM_TOP_K, int32_t, int32_t>,
        static_cast<const int32_t*>(seq_lens.data_ptr()),
        static_cast<const int32_t*>(req_pool_indices.data_ptr()));
  }
}

// Residency-aware head-wise swap-in.
//
// One block handles one (batch, kv_head). Over the attended active window
// [0:active_len) (active_len = sparse_lens[bid], never recomputed here) it does a
// per-(request, kv_head) set diff against the currently resident token positions:
//   - a new selected token already resident in any slot is a "hit": its H2D copy
//     is skipped and its slot is kept;
//   - remaining resident slots (including empty ones) are evictable;
//   - each still-missing new token is assigned to an evictable slot in ascending
//     order (deterministic; a kept slot is never chosen), then its K/V is copied.
// The resident tracking for a loaded slot is written only AFTER its K/V bytes are
// stored (a __threadfence separates the two), so a slot never appears resident
// over partially written data. The final resident set over [0:active_len) equals
// the new selected set (order-independent), which is what attention consumes.
//
// Resident/new token sets are unique per (request, kv_head) (the upstream dedup
// union guarantees it), so hit matching is one-to-one. Ownership is keyed by
// req_idx = req_pool_indices[bid], never by batch position.
template <
    int BLOCK_SIZE,
    int NUM_TOP_K,
    int HASH_SIZE,
    bool ENABLE_STATS,
    typename SeqLensT,
    typename SparseLensT,
    typename ReqPoolIndicesT>
__global__ void residency_swap_in_kernel(
    const int32_t* __restrict__ new_tokens,          // [B, KVH, K]
    int32_t* __restrict__ resident_tokens,           // [max_req, KVH, K] (layer slice, in/out)
    const int64_t* __restrict__ host_cache_locs,     // [max_req, host_stride]
    const int64_t* __restrict__ fixed_device_locs,   // [B, KVH, K]
    const void* __restrict__ host_cache_k,
    const void* __restrict__ host_cache_v,
    void* __restrict__ device_buffer_k,
    void* __restrict__ device_buffer_v,
    const ReqPoolIndicesT* __restrict__ req_pool_indices,  // [B]
    const SeqLensT* __restrict__ seq_lens,           // [B]
    const SparseLensT* __restrict__ sparse_lens,     // [B] (active_len)
    const int32_t* __restrict__ num_real_reqs,
    int64_t* __restrict__ counters,                  // [4] or nullptr (no-stats)
    int64_t new_tokens_stride_0,
    int64_t new_tokens_stride_1,
    int64_t resident_stride_0,
    int64_t resident_stride_1,
    int64_t fixed_locs_stride_0,
    int64_t fixed_locs_stride_1,
    int64_t host_cache_locs_stride_0,
    int64_t host_k_stride_0,
    int64_t host_k_stride_1,
    int64_t host_v_stride_0,
    int64_t host_v_stride_1,
    int64_t device_k_stride_0,
    int64_t device_k_stride_1,
    int64_t device_v_stride_0,
    int64_t device_v_stride_1,
    int64_t dtype_size_bytes,
    int64_t item_size_bytes) {
  const int bid = blockIdx.x;
  const int kv_head = blockIdx.y;
  if (bid >= num_real_reqs[0]) return;

  const int tid = threadIdx.x;
  const int lane_id = tid % WARP_SIZE;
  const int warp_id = tid / WARP_SIZE;
  constexpr int NUM_WARPS = BLOCK_SIZE / WARP_SIZE;

  extern __shared__ int32_t smem[];
  int32_t* s_new = smem;                 // [NUM_TOP_K] new selected tokens
  int32_t* s_res = s_new + NUM_TOP_K;     // [NUM_TOP_K] resident tokens per slot
  int32_t* s_kept = s_res + NUM_TOP_K;    // [NUM_TOP_K] 1 if resident slot is kept
  int32_t* s_hit = s_kept + NUM_TOP_K;    // [NUM_TOP_K] 1 if new token is resident
  int32_t* s_miss = s_hit + NUM_TOP_K;    // [NUM_TOP_K] compacted missing new-token indices
  int32_t* s_evict = s_miss + NUM_TOP_K;  // [NUM_TOP_K] compacted evictable slot indices
  int32_t* hkeys = s_evict + NUM_TOP_K;   // [HASH_SIZE]
  int32_t* hvals = hkeys + HASH_SIZE;     // [HASH_SIZE] resident slot for the key
  int32_t* s_ctr = hvals + HASH_SIZE;     // [1] number of misses

  const int64_t req_idx = req_pool_indices[bid];
  const int64_t seq_len = seq_lens[bid];
  int active_len = static_cast<int>(sparse_lens[bid]);
  if (active_len > NUM_TOP_K) active_len = NUM_TOP_K;

  for (int i = tid; i < HASH_SIZE; i += BLOCK_SIZE) {
    hkeys[i] = HASH_EMPTY;
    hvals[i] = -1;
  }
  for (int i = tid; i < active_len; i += BLOCK_SIZE) {
    s_kept[i] = 0;
    s_hit[i] = 0;
    s_new[i] =
        new_tokens[bid * new_tokens_stride_0 + kv_head * new_tokens_stride_1 + i];
    s_res[i] = resident_tokens[req_idx * resident_stride_0 +
                               kv_head * resident_stride_1 + i];
  }
  if (tid == 0) s_ctr[0] = 0;
  __syncthreads();

  // Build a hash set of resident tokens: key = token, value = its slot index.
  for (int s = tid; s < active_len; s += BLOCK_SIZE) {
    const int32_t tok = s_res[s];
    if (tok < 0) continue;
    int slot = hash_slot(tok, HASH_SIZE);
    for (int probe = 0; probe < HASH_SIZE; ++probe) {
      const int32_t old = atomicCAS(hkeys + slot, HASH_EMPTY, tok);
      if (old == HASH_EMPTY) {
        hvals[slot] = s;
        break;
      }
      if (old == tok) break;  // unique tokens -> should not repeat
      slot = (slot + 1 == HASH_SIZE) ? 0 : slot + 1;
    }
  }
  __syncthreads();

  // Probe each new token; a hit keeps its resident slot, a miss is recorded.
  for (int j = tid; j < active_len; j += BLOCK_SIZE) {
    const int32_t tok = s_new[j];
    if (tok < 0) continue;
    int slot = hash_slot(tok, HASH_SIZE);
    bool hit = false;
    for (int probe = 0; probe < HASH_SIZE; ++probe) {
      const int32_t k = hkeys[slot];
      if (k == HASH_EMPTY) break;
      if (k == tok) {
        s_kept[hvals[slot]] = 1;
        hit = true;
        break;
      }
      slot = (slot + 1 == HASH_SIZE) ? 0 : slot + 1;
    }
    s_hit[j] = hit ? 1 : 0;
  }
  __syncthreads();

  // Deterministic ascending compaction of missing new tokens and evictable slots.
  // |misses| == |evictable slots| == active_len - hits. Kept slots are excluded,
  // so a still-needed resident slot is never chosen for a miss.
  if (tid == 0) {
    int mc = 0;
    for (int j = 0; j < active_len; ++j) {
      if (s_new[j] >= 0 && s_hit[j] == 0) s_miss[mc++] = j;
    }
    int ec = 0;
    for (int s = 0; s < active_len; ++s) {
      if (s_kept[s] == 0) s_evict[ec++] = s;
    }
    s_ctr[0] = mc;  // ec == mc by construction; use mc as the pair count
  }
  __syncthreads();

  const int num_miss = s_ctr[0];

  // Reuse s_hit[0:num_miss] as a per-miss "was the K/V actually written?" flag.
  // A miss whose copy is skipped (invalid token/host/device loc, which the caller
  // already guards against upstream) must NOT be marked resident over unwritten
  // data, so its slot is set empty (-1) instead.
  for (int i = tid; i < num_miss; i += BLOCK_SIZE) s_hit[i] = 0;
  __syncthreads();

  // Masked copy: one warp per (miss token -> evict slot) pair.
  for (int i = warp_id; i < num_miss; i += NUM_WARPS) {
    const int j = s_miss[i];
    const int s = s_evict[i];
    const int32_t tok = s_new[j];
    if (tok < 0 || tok >= seq_len) continue;
    const int64_t host_loc = host_cache_locs[req_idx * host_cache_locs_stride_0 + tok];
    if (host_loc < 0) continue;
    const int64_t device_loc =
        fixed_device_locs[bid * fixed_locs_stride_0 + kv_head * fixed_locs_stride_1 + s];
    if (device_loc < 0) continue;

    const auto src_k = static_cast<const char*>(host_cache_k) +
                       (host_loc * host_k_stride_0 + kv_head * host_k_stride_1) * dtype_size_bytes;
    auto dst_k = static_cast<char*>(device_buffer_k) +
                 (device_loc * device_k_stride_0 + kv_head * device_k_stride_1) * dtype_size_bytes;
    transfer_item_warp(lane_id, src_k, dst_k, item_size_bytes);

    if (host_cache_v != nullptr && device_buffer_v != nullptr) {
      const auto src_v = static_cast<const char*>(host_cache_v) +
                         (host_loc * host_v_stride_0 + kv_head * host_v_stride_1) * dtype_size_bytes;
      auto dst_v = static_cast<char*>(device_buffer_v) +
                   (device_loc * device_v_stride_0 + kv_head * device_v_stride_1) * dtype_size_bytes;
      transfer_item_warp(lane_id, src_v, dst_v, item_size_bytes);
    }
    if (lane_id == 0) s_hit[i] = 1;  // this slot's K/V is now written
  }

  // Ensure all K/V bytes are globally visible before any slot is marked resident.
  __threadfence();
  __syncthreads();

  // Tracking update: a loaded slot becomes resident only now (after its K/V
  // write). A miss whose copy was skipped is left empty so it is never reported
  // resident over data that was not written.
  for (int i = tid; i < num_miss; i += BLOCK_SIZE) {
    const int s = s_evict[i];
    resident_tokens[req_idx * resident_stride_0 + kv_head * resident_stride_1 + s] =
        (s_hit[i] != 0) ? s_new[s_miss[i]] : -1;
  }

  if (ENABLE_STATS && tid == 0 && counters != nullptr) {
    const int hits = active_len - num_miss;
    atomicAdd(reinterpret_cast<unsigned long long*>(counters + 0),
              static_cast<unsigned long long>(hits));       // hit
    atomicAdd(reinterpret_cast<unsigned long long*>(counters + 1),
              static_cast<unsigned long long>(num_miss));   // miss
    atomicAdd(reinterpret_cast<unsigned long long*>(counters + 2),
              static_cast<unsigned long long>(hits));       // skipped-copy
    atomicAdd(reinterpret_cast<unsigned long long*>(counters + 3),
              static_cast<unsigned long long>(num_miss));   // loaded-copy
  }
}

template <int BLOCK_SIZE, int NUM_TOP_K, int HASH_SIZE, bool ENABLE_STATS>
void residency_swap_in(
    tvm::ffi::TensorView new_tokens,
    tvm::ffi::TensorView resident_tokens,
    tvm::ffi::TensorView host_cache_locs,
    tvm::ffi::TensorView fixed_device_locs,
    tvm::ffi::TensorView host_cache_k,
    tvm::ffi::TensorView host_cache_v,
    tvm::ffi::TensorView device_buffer_k,
    tvm::ffi::TensorView device_buffer_v,
    tvm::ffi::TensorView req_pool_indices,
    tvm::ffi::TensorView seq_lens,
    tvm::ffi::TensorView sparse_lens,
    tvm::ffi::TensorView num_real_reqs,
    tvm::ffi::TensorView counters,
    int64_t item_size_bytes) {
  using namespace host;

  // At most NUM_TOP_K unique resident tokens are inserted into the hash table.
  // Requiring HASH_SIZE >= 2 * NUM_TOP_K keeps the load factor <= 0.5, so an
  // insert always finds an empty slot within HASH_SIZE probes and a true hit is
  // never mis-classified as a miss due to a full table.
  static_assert(
      HASH_SIZE >= 2 * NUM_TOP_K,
      "residency hash table must be at least 2x the Top-K capacity");

  const int64_t bs = new_tokens.shape()[0];
  const int64_t kv_heads = new_tokens.shape()[1];
  const auto device = LaunchKernel::resolve_device(new_tokens.device());
  const dim3 grid(bs, kv_heads);
  const int64_t dtype_size_bytes = host_cache_k.dtype().bits / 8;
  constexpr size_t smem_bytes =
      (6 * NUM_TOP_K + 2 * HASH_SIZE + 1) * sizeof(int32_t);

  int64_t* counters_ptr =
      (ENABLE_STATS && counters.ndim() != 0)
          ? static_cast<int64_t*>(counters.data_ptr())
          : nullptr;

  auto launch = [&](auto kernel_fn, const auto* seq_lens_ptr,
                    const auto* sparse_lens_ptr, const auto* req_pool_indices_ptr) {
    if constexpr (smem_bytes > 48u * 1024u) {
      cudaFuncSetAttribute(
          kernel_fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
    }
    LaunchKernel(grid, BLOCK_SIZE, device, smem_bytes)(
        kernel_fn,
        static_cast<const int32_t*>(new_tokens.data_ptr()),
        static_cast<int32_t*>(resident_tokens.data_ptr()),
        static_cast<const int64_t*>(host_cache_locs.data_ptr()),
        static_cast<const int64_t*>(fixed_device_locs.data_ptr()),
        host_cache_k.data_ptr(),
        host_cache_v.ndim() == 0 ? (const void*)nullptr : host_cache_v.data_ptr(),
        device_buffer_k.data_ptr(),
        device_buffer_v.ndim() == 0 ? (void*)nullptr : device_buffer_v.data_ptr(),
        req_pool_indices_ptr,
        seq_lens_ptr,
        sparse_lens_ptr,
        static_cast<const int32_t*>(num_real_reqs.data_ptr()),
        counters_ptr,
        new_tokens.strides()[0],
        new_tokens.strides()[1],
        resident_tokens.strides()[0],
        resident_tokens.strides()[1],
        fixed_device_locs.strides()[0],
        fixed_device_locs.strides()[1],
        host_cache_locs.strides()[0],
        host_cache_k.strides()[0],
        host_cache_k.strides()[1],
        host_cache_v.ndim() == 0 ? 0 : host_cache_v.strides()[0],
        host_cache_v.ndim() == 0 ? 0 : host_cache_v.strides()[1],
        device_buffer_k.strides()[0],
        device_buffer_k.strides()[1],
        device_buffer_v.ndim() == 0 ? 0 : device_buffer_v.strides()[0],
        device_buffer_v.ndim() == 0 ? 0 : device_buffer_v.strides()[1],
        dtype_size_bytes,
        item_size_bytes);
  };

  const auto seq_dtype = seq_lens.dtype();
  const auto lens_dtype = sparse_lens.dtype();
  const auto rpi_dtype = req_pool_indices.dtype();
  const bool seq_is_i64 = (seq_dtype.code == kDLInt && seq_dtype.bits == 64);
  const bool lens_is_i64 = (lens_dtype.code == kDLInt && lens_dtype.bits == 64);
  const bool rpi_is_i64 = (rpi_dtype.code == kDLInt && rpi_dtype.bits == 64);

#define RESIDENCY_LAUNCH(SEQT, LENST, RPIT)                                       \
  launch(                                                                         \
      residency_swap_in_kernel<BLOCK_SIZE, NUM_TOP_K, HASH_SIZE, ENABLE_STATS,    \
                               SEQT, LENST, RPIT>,                                \
      static_cast<const SEQT*>(seq_lens.data_ptr()),                              \
      static_cast<const LENST*>(sparse_lens.data_ptr()),                          \
      static_cast<const RPIT*>(req_pool_indices.data_ptr()))

  if (seq_is_i64) {
    if (lens_is_i64) {
      if (rpi_is_i64) RESIDENCY_LAUNCH(int64_t, int64_t, int64_t);
      else RESIDENCY_LAUNCH(int64_t, int64_t, int32_t);
    } else {
      if (rpi_is_i64) RESIDENCY_LAUNCH(int64_t, int32_t, int64_t);
      else RESIDENCY_LAUNCH(int64_t, int32_t, int32_t);
    }
  } else {
    if (lens_is_i64) {
      if (rpi_is_i64) RESIDENCY_LAUNCH(int32_t, int64_t, int64_t);
      else RESIDENCY_LAUNCH(int32_t, int64_t, int32_t);
    } else {
      if (rpi_is_i64) RESIDENCY_LAUNCH(int32_t, int32_t, int64_t);
      else RESIDENCY_LAUNCH(int32_t, int32_t, int32_t);
    }
  }
#undef RESIDENCY_LAUNCH
}

// Page-level residency-aware head-wise swap-in (page_size > 1).
//
// One block handles one (batch, kv_head). Over the active page window
// [0:active_page_len) (active_page_len = active_page_lens[bid] = active_len /
// page_size, consumed not recomputed) it does a per-(request, kv_head) page set
// diff between the newly selected pages (new_pages, the deduped headwise union)
// and the currently resident page IDs (resident_pages):
//   - a selected page already resident in any fixed page slot is a hit: its H2D
//     copy is skipped, its slot kept;
//   - a missing page is loaded into a non-kept (evictable) or empty page slot;
//   - a miss page copies ALL page_size token slots (per-token host lookup).
// The identity is the request-local logical page ID (page_start_token =
// page_id * page_size is used only in copy math). One warp owns one miss page and
// copies all page_size offsets, so after a block barrier every page's K/V is
// complete before any slot is marked resident (a bare single-thread threadfence
// would be insufficient because a page's slots are written by a whole warp).
template <
    int BLOCK_SIZE,
    int PAGE_K,
    int HASH_SIZE,
    bool ENABLE_STATS,
    typename SeqLensT,
    typename PageLensT,
    typename ReqPoolIndicesT>
__global__ void residency_swap_in_pages_kernel(
    const int32_t* __restrict__ new_pages,           // [B, KVH, PAGE_K]
    int32_t* __restrict__ resident_pages,            // [max_req, KVH, PAGE_K] (layer slice)
    const int64_t* __restrict__ host_cache_locs,     // [max_req, ctx] per-token
    const int64_t* __restrict__ fixed_device_locs,   // [B, KVH, PAGE_K*page_size] token slots
    const void* __restrict__ host_cache_k,
    const void* __restrict__ host_cache_v,
    void* __restrict__ device_buffer_k,
    void* __restrict__ device_buffer_v,
    const ReqPoolIndicesT* __restrict__ req_pool_indices,  // [B]
    const SeqLensT* __restrict__ seq_lens,           // [B]
    const PageLensT* __restrict__ active_page_lens,  // [B]
    const int32_t* __restrict__ num_real_reqs,
    int64_t* __restrict__ counters,                  // [4] pages, or nullptr
    int page_size,
    int64_t new_pages_stride_0,
    int64_t new_pages_stride_1,
    int64_t resident_stride_0,
    int64_t resident_stride_1,
    int64_t fixed_locs_stride_0,
    int64_t fixed_locs_stride_1,
    int64_t host_cache_locs_stride_0,
    int64_t host_k_stride_0,
    int64_t host_k_stride_1,
    int64_t host_v_stride_0,
    int64_t host_v_stride_1,
    int64_t device_k_stride_0,
    int64_t device_k_stride_1,
    int64_t device_v_stride_0,
    int64_t device_v_stride_1,
    int64_t dtype_size_bytes,
    int64_t item_size_bytes) {
  const int bid = blockIdx.x;
  const int kv_head = blockIdx.y;
  if (bid >= num_real_reqs[0]) return;

  const int tid = threadIdx.x;
  const int lane_id = tid % WARP_SIZE;
  const int warp_id = tid / WARP_SIZE;
  constexpr int NUM_WARPS = BLOCK_SIZE / WARP_SIZE;

  extern __shared__ int32_t smem[];
  int32_t* s_new = smem;                 // [PAGE_K] selected page ids
  int32_t* s_res = s_new + PAGE_K;        // [PAGE_K] resident page id per slot
  int32_t* s_kept = s_res + PAGE_K;       // [PAGE_K] 1 if resident slot kept
  int32_t* s_hit = s_kept + PAGE_K;       // [PAGE_K] hit/written flag
  int32_t* s_miss = s_hit + PAGE_K;       // [PAGE_K] compacted miss page indices
  int32_t* s_evict = s_miss + PAGE_K;     // [PAGE_K] compacted evict slot indices
  int32_t* hkeys = s_evict + PAGE_K;      // [HASH_SIZE]
  int32_t* hvals = hkeys + HASH_SIZE;     // [HASH_SIZE]
  int32_t* s_ctr = hvals + HASH_SIZE;     // [1]

  const int64_t req_idx = req_pool_indices[bid];
  const int64_t seq_len = seq_lens[bid];
  int active_page_len = static_cast<int>(active_page_lens[bid]);
  if (active_page_len > PAGE_K) active_page_len = PAGE_K;

  for (int i = tid; i < HASH_SIZE; i += BLOCK_SIZE) {
    hkeys[i] = HASH_EMPTY;
    hvals[i] = -1;
  }
  for (int i = tid; i < active_page_len; i += BLOCK_SIZE) {
    s_kept[i] = 0;
    s_hit[i] = 0;
    s_new[i] = new_pages[bid * new_pages_stride_0 + kv_head * new_pages_stride_1 + i];
    s_res[i] = resident_pages[req_idx * resident_stride_0 + kv_head * resident_stride_1 + i];
  }
  if (tid == 0) s_ctr[0] = 0;
  __syncthreads();

  // Hash resident page ids -> slot.
  for (int s = tid; s < active_page_len; s += BLOCK_SIZE) {
    const int32_t pg = s_res[s];
    if (pg < 0) continue;
    int slot = hash_slot(pg, HASH_SIZE);
    for (int probe = 0; probe < HASH_SIZE; ++probe) {
      const int32_t old = atomicCAS(hkeys + slot, HASH_EMPTY, pg);
      if (old == HASH_EMPTY) { hvals[slot] = s; break; }
      if (old == pg) break;
      slot = (slot + 1 == HASH_SIZE) ? 0 : slot + 1;
    }
  }
  __syncthreads();

  // Probe selected pages: hit -> keep slot, skip copy.
  for (int j = tid; j < active_page_len; j += BLOCK_SIZE) {
    const int32_t pg = s_new[j];
    if (pg < 0) continue;
    int slot = hash_slot(pg, HASH_SIZE);
    bool hit = false;
    for (int probe = 0; probe < HASH_SIZE; ++probe) {
      const int32_t k = hkeys[slot];
      if (k == HASH_EMPTY) break;
      if (k == pg) { s_kept[hvals[slot]] = 1; hit = true; break; }
      slot = (slot + 1 == HASH_SIZE) ? 0 : slot + 1;
    }
    s_hit[j] = hit ? 1 : 0;
  }
  __syncthreads();

  // Deterministic ascending compaction: missing pages and evictable slots.
  if (tid == 0) {
    int mc = 0;
    for (int j = 0; j < active_page_len; ++j) {
      if (s_new[j] >= 0 && s_hit[j] == 0) s_miss[mc++] = j;
    }
    int ec = 0;
    for (int s = 0; s < active_page_len; ++s) {
      if (s_kept[s] == 0) s_evict[ec++] = s;
    }
    s_ctr[0] = mc;
  }
  __syncthreads();

  const int num_miss = s_ctr[0];
  for (int i = tid; i < num_miss; i += BLOCK_SIZE) s_hit[i] = 0;  // reuse as "page written"
  __syncthreads();

  // One warp owns one miss page and copies ALL page_size token slots of it.
  for (int i = warp_id; i < num_miss; i += NUM_WARPS) {
    const int j = s_miss[i];
    const int s = s_evict[i];
    const int32_t page = s_new[j];
    if (page < 0) continue;
    const int64_t page_start = (int64_t)page * page_size;
    int wrote_count = 0;
    for (int offset = 0; offset < page_size; ++offset) {
      const int64_t src_token = page_start + offset;
      if (src_token >= seq_len) continue;  // defensive per-token guard
      const int64_t host_loc = host_cache_locs[req_idx * host_cache_locs_stride_0 + src_token];
      if (host_loc < 0) continue;
      const int64_t device_loc =
          fixed_device_locs[bid * fixed_locs_stride_0 + kv_head * fixed_locs_stride_1 +
                            (int64_t)s * page_size + offset];
      if (device_loc < 0) continue;

      const auto src_k = static_cast<const char*>(host_cache_k) +
                         (host_loc * host_k_stride_0 + kv_head * host_k_stride_1) * dtype_size_bytes;
      auto dst_k = static_cast<char*>(device_buffer_k) +
                   (device_loc * device_k_stride_0 + kv_head * device_k_stride_1) * dtype_size_bytes;
      transfer_item_warp(lane_id, src_k, dst_k, item_size_bytes);
      if (host_cache_v != nullptr && device_buffer_v != nullptr) {
        const auto src_v = static_cast<const char*>(host_cache_v) +
                           (host_loc * host_v_stride_0 + kv_head * host_v_stride_1) * dtype_size_bytes;
        auto dst_v = static_cast<char*>(device_buffer_v) +
                     (device_loc * device_v_stride_0 + kv_head * device_v_stride_1) * dtype_size_bytes;
        transfer_item_warp(lane_id, src_v, dst_v, item_size_bytes);
      }
      ++wrote_count;
    }
    // Mark resident ONLY when the WHOLE page was written (all page_size slots),
    // strictly honoring "resident only after all K/V slots complete". A partial
    // page (some offsets guarded out) is never published, so a slot never becomes
    // resident over an incompletely written page.
    if (lane_id == 0 && wrote_count == page_size) s_hit[i] = 1;
  }

  // Block barrier: ALL warps' page copies complete; then make them globally
  // visible before any slot is marked resident (single-thread threadfence would
  // not cover a page written by a whole warp).
  __syncthreads();
  __threadfence();

  for (int i = tid; i < num_miss; i += BLOCK_SIZE) {
    const int s = s_evict[i];
    resident_pages[req_idx * resident_stride_0 + kv_head * resident_stride_1 + s] =
        (s_hit[i] != 0) ? s_new[s_miss[i]] : -1;
  }

  if (ENABLE_STATS && tid == 0 && counters != nullptr) {
    const int hits = active_page_len - num_miss;
    atomicAdd(reinterpret_cast<unsigned long long*>(counters + 0), (unsigned long long)hits);      // hit pages
    atomicAdd(reinterpret_cast<unsigned long long*>(counters + 1), (unsigned long long)num_miss);  // miss pages
    atomicAdd(reinterpret_cast<unsigned long long*>(counters + 2), (unsigned long long)hits);      // skipped-copy pages
    atomicAdd(reinterpret_cast<unsigned long long*>(counters + 3), (unsigned long long)num_miss);  // loaded-copy pages
  }
}

template <int BLOCK_SIZE, int PAGE_K, int HASH_SIZE, bool ENABLE_STATS>
void residency_swap_in_pages(
    tvm::ffi::TensorView new_pages,
    tvm::ffi::TensorView resident_pages,
    tvm::ffi::TensorView host_cache_locs,
    tvm::ffi::TensorView fixed_device_locs,
    tvm::ffi::TensorView host_cache_k,
    tvm::ffi::TensorView host_cache_v,
    tvm::ffi::TensorView device_buffer_k,
    tvm::ffi::TensorView device_buffer_v,
    tvm::ffi::TensorView req_pool_indices,
    tvm::ffi::TensorView seq_lens,
    tvm::ffi::TensorView active_page_lens,
    tvm::ffi::TensorView num_real_reqs,
    tvm::ffi::TensorView counters,
    int64_t page_size,
    int64_t item_size_bytes) {
  using namespace host;

  static_assert(HASH_SIZE >= 2 * PAGE_K,
                "page residency hash table must be at least 2x the page capacity");

  const int64_t bs = new_pages.shape()[0];
  const int64_t kv_heads = new_pages.shape()[1];
  const auto device = LaunchKernel::resolve_device(new_pages.device());
  const dim3 grid(bs, kv_heads);
  const int64_t dtype_size_bytes = host_cache_k.dtype().bits / 8;
  constexpr size_t smem_bytes = (6 * PAGE_K + 2 * HASH_SIZE + 1) * sizeof(int32_t);

  int64_t* counters_ptr =
      (ENABLE_STATS && counters.ndim() != 0)
          ? static_cast<int64_t*>(counters.data_ptr())
          : nullptr;

  auto launch = [&](auto kernel_fn, const auto* seq_ptr, const auto* page_ptr,
                    const auto* rpi_ptr) {
    if constexpr (smem_bytes > 48u * 1024u) {
      cudaFuncSetAttribute(kernel_fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
    }
    LaunchKernel(grid, BLOCK_SIZE, device, smem_bytes)(
        kernel_fn,
        static_cast<const int32_t*>(new_pages.data_ptr()),
        static_cast<int32_t*>(resident_pages.data_ptr()),
        static_cast<const int64_t*>(host_cache_locs.data_ptr()),
        static_cast<const int64_t*>(fixed_device_locs.data_ptr()),
        host_cache_k.data_ptr(),
        host_cache_v.ndim() == 0 ? (const void*)nullptr : host_cache_v.data_ptr(),
        device_buffer_k.data_ptr(),
        device_buffer_v.ndim() == 0 ? (void*)nullptr : device_buffer_v.data_ptr(),
        rpi_ptr,
        seq_ptr,
        page_ptr,
        static_cast<const int32_t*>(num_real_reqs.data_ptr()),
        counters_ptr,
        (int)page_size,
        new_pages.strides()[0],
        new_pages.strides()[1],
        resident_pages.strides()[0],
        resident_pages.strides()[1],
        fixed_device_locs.strides()[0],
        fixed_device_locs.strides()[1],
        host_cache_locs.strides()[0],
        host_cache_k.strides()[0],
        host_cache_k.strides()[1],
        host_cache_v.ndim() == 0 ? 0 : host_cache_v.strides()[0],
        host_cache_v.ndim() == 0 ? 0 : host_cache_v.strides()[1],
        device_buffer_k.strides()[0],
        device_buffer_k.strides()[1],
        device_buffer_v.ndim() == 0 ? 0 : device_buffer_v.strides()[0],
        device_buffer_v.ndim() == 0 ? 0 : device_buffer_v.strides()[1],
        dtype_size_bytes,
        item_size_bytes);
  };

  const auto seq_dtype = seq_lens.dtype();
  const auto page_dtype = active_page_lens.dtype();
  const auto rpi_dtype = req_pool_indices.dtype();
  const bool seq_i64 = (seq_dtype.code == kDLInt && seq_dtype.bits == 64);
  const bool page_i64 = (page_dtype.code == kDLInt && page_dtype.bits == 64);
  const bool rpi_i64 = (rpi_dtype.code == kDLInt && rpi_dtype.bits == 64);

#define PAGE_RES_LAUNCH(SEQT, PAGET, RPIT)                                        \
  launch(                                                                         \
      residency_swap_in_pages_kernel<BLOCK_SIZE, PAGE_K, HASH_SIZE, ENABLE_STATS, \
                                     SEQT, PAGET, RPIT>,                           \
      static_cast<const SEQT*>(seq_lens.data_ptr()),                              \
      static_cast<const PAGET*>(active_page_lens.data_ptr()),                     \
      static_cast<const RPIT*>(req_pool_indices.data_ptr()))

  if (seq_i64) {
    if (page_i64) {
      if (rpi_i64) PAGE_RES_LAUNCH(int64_t, int64_t, int64_t);
      else PAGE_RES_LAUNCH(int64_t, int64_t, int32_t);
    } else {
      if (rpi_i64) PAGE_RES_LAUNCH(int64_t, int32_t, int64_t);
      else PAGE_RES_LAUNCH(int64_t, int32_t, int32_t);
    }
  } else {
    if (page_i64) {
      if (rpi_i64) PAGE_RES_LAUNCH(int32_t, int64_t, int64_t);
      else PAGE_RES_LAUNCH(int32_t, int64_t, int32_t);
    } else {
      if (rpi_i64) PAGE_RES_LAUNCH(int32_t, int32_t, int64_t);
      else PAGE_RES_LAUNCH(int32_t, int32_t, int32_t);
    }
  }
#undef PAGE_RES_LAUNCH
}

// Fused page-level residency swap-in (page_size > 1) for the small target shape.
//
// One block handles one (batch, kv_head). It does, in a single launch, what the
// two-stage path (prepare_headwise_pages_cuda union + residency_swap_in_pages
// set-diff/copy) did:
//   Phase A (union): deterministic linear-scan q-head->kv-head dedup of
//     top_k_pages[b, kv_head*Q_PER_KV + g, 0:active_page_len] into selected_pages
//     (first-seen order; padding -1 ignored). The resulting SET equals the hash
//     oracle's set (order is irrelevant to the downstream set-diff).
//   Phase B (set-diff): for each selected page, linear-scan the resident pages;
//     a hit keeps that slot and skips the copy, a miss is recorded.
//   Phase C (assign): compact non-kept (evictable) slots ascending and pair them
//     with the misses; a kept slot is never a miss target.
//   Phase D (copy): one warp per miss page copies all PAGE_SIZE token slots
//     (per-token req_to_host_pool lookup; guards) into the fixed page slot.
//   Phase E (track): after a block barrier + threadfence, mark a page resident
//     only if its whole page (all PAGE_SIZE tokens, K and V) was written.
// The cheap control logic (A-C) runs in thread 0 (page_k is tiny); only the copy
// is parallel. PAGE_K / PAGE_SIZE / Q_PER_KV are template params (static shared
// arrays, unrolled copy). Correctness = order-independent page-set equality.
template <
    int BLOCK_SIZE,
    int PAGE_K,
    int PAGE_SIZE,
    int Q_PER_KV,
    bool ENABLE_STATS,
    typename SeqLensT,
    typename PageLensT,
    typename ReqPoolIndicesT>
__global__ void fused_page_residency_swap_in_kernel(
    const int32_t* __restrict__ top_k_pages,         // [B, QH, PAGE_K]
    int32_t* __restrict__ resident_pages,            // [max_req, KVH, PAGE_K] (layer slice)
    const int64_t* __restrict__ host_cache_locs,     // [max_req, ctx] per-token
    const int64_t* __restrict__ fixed_device_locs,   // [B, KVH, PAGE_K*PAGE_SIZE]
    const void* __restrict__ host_cache_k,
    const void* __restrict__ host_cache_v,
    void* __restrict__ device_buffer_k,
    void* __restrict__ device_buffer_v,
    const ReqPoolIndicesT* __restrict__ req_pool_indices,  // [B]
    const SeqLensT* __restrict__ seq_lens,           // [B]
    const PageLensT* __restrict__ active_page_lens,  // [B]
    const int32_t* __restrict__ num_real_reqs,
    int64_t* __restrict__ counters,                  // [4] pages, or nullptr
    int64_t top_k_stride_0,
    int64_t top_k_stride_1,
    int64_t resident_stride_0,
    int64_t resident_stride_1,
    int64_t fixed_locs_stride_0,
    int64_t fixed_locs_stride_1,
    int64_t host_cache_locs_stride_0,
    int64_t host_k_stride_0,
    int64_t host_k_stride_1,
    int64_t host_v_stride_0,
    int64_t host_v_stride_1,
    int64_t device_k_stride_0,
    int64_t device_k_stride_1,
    int64_t device_v_stride_0,
    int64_t device_v_stride_1,
    int64_t dtype_size_bytes,
    int64_t item_size_bytes) {
  const int bid = blockIdx.x;
  const int kv_head = blockIdx.y;
  if (bid >= num_real_reqs[0]) return;

  const int tid = threadIdx.x;
  const int lane_id = tid % WARP_SIZE;
  const int warp_id = tid / WARP_SIZE;
  constexpr int NUM_WARPS = BLOCK_SIZE / WARP_SIZE;

  __shared__ int32_t s_sel[PAGE_K];    // deduped selected page ids
  __shared__ int32_t s_res[PAGE_K];    // resident page id per slot
  __shared__ int32_t s_kept[PAGE_K];   // 1 if resident slot kept (hit)
  __shared__ int32_t s_hit[PAGE_K];    // per-miss "page written" flag
  __shared__ int32_t s_miss[PAGE_K];   // compacted miss selected-page indices
  __shared__ int32_t s_evict[PAGE_K];  // compacted evict slot indices
  __shared__ int s_count;              // number of unique selected pages
  __shared__ int s_nmiss;              // number of misses

  const int64_t req_idx = req_pool_indices[bid];
  const int64_t seq_len = seq_lens[bid];
  int active = static_cast<int>(active_page_lens[bid]);
  if (active > PAGE_K) active = PAGE_K;

  for (int i = tid; i < active; i += BLOCK_SIZE) {
    s_kept[i] = 0;
    s_res[i] = resident_pages[req_idx * resident_stride_0 + kv_head * resident_stride_1 + i];
  }
  __syncthreads();

  // Phase A-C: union + set-diff + miss/evict lists (serial, deterministic).
  if (tid == 0) {
    int count = 0;
    for (int g = 0; g < Q_PER_KV; ++g) {
      const int q = kv_head * Q_PER_KV + g;
      for (int ps = 0; ps < active; ++ps) {
        const int32_t page = top_k_pages[bid * top_k_stride_0 + q * top_k_stride_1 + ps];
        if (page < 0) continue;  // padding is never a page
        bool found = false;
        for (int k = 0; k < count; ++k) {
          if (s_sel[k] == page) { found = true; break; }
        }
        // Cap at `active` (not PAGE_K): under the all-pages-full precondition
        // unique == active, so this is a no-op; if the precondition were ever
        // violated (overflow), this makes the truncation a deterministic
        // first-seen cut and keeps num_miss <= |evict slots| so s_evict is never
        // read out of bounds.
        if (!found && count < active) s_sel[count++] = page;
      }
    }
    s_count = count;
    int nmiss = 0;
    for (int j = 0; j < count; ++j) {
      const int32_t page = s_sel[j];
      int slot = -1;
      for (int s = 0; s < active; ++s) {
        if (s_res[s] == page) { slot = s; break; }
      }
      if (slot >= 0) { s_kept[slot] = 1; }
      else { s_miss[nmiss++] = j; }
    }
    int ne = 0;
    for (int s = 0; s < active; ++s) {
      if (s_kept[s] == 0) s_evict[ne++] = s;
    }
    s_nmiss = nmiss;  // ne == nmiss when count == active (all-pages-full precondition)
  }
  __syncthreads();

  const int num_miss = s_nmiss;
  for (int i = tid; i < num_miss; i += BLOCK_SIZE) s_hit[i] = 0;
  __syncthreads();

  // Phase D: one warp per miss page copies all PAGE_SIZE token slots.
  for (int i = warp_id; i < num_miss; i += NUM_WARPS) {
    const int j = s_miss[i];
    const int s = s_evict[i];
    const int32_t page = s_sel[j];
    if (page < 0) continue;
    const int64_t page_start = (int64_t)page * PAGE_SIZE;
    int wrote_count = 0;
#pragma unroll
    for (int off = 0; off < PAGE_SIZE; ++off) {
      const int64_t src_token = page_start + off;
      if (src_token >= seq_len) continue;
      const int64_t host_loc = host_cache_locs[req_idx * host_cache_locs_stride_0 + src_token];
      if (host_loc < 0) continue;
      const int64_t device_loc =
          fixed_device_locs[bid * fixed_locs_stride_0 + kv_head * fixed_locs_stride_1 +
                            (int64_t)s * PAGE_SIZE + off];
      if (device_loc < 0) continue;

      const auto src_k = static_cast<const char*>(host_cache_k) +
                         (host_loc * host_k_stride_0 + kv_head * host_k_stride_1) * dtype_size_bytes;
      auto dst_k = static_cast<char*>(device_buffer_k) +
                   (device_loc * device_k_stride_0 + kv_head * device_k_stride_1) * dtype_size_bytes;
      transfer_item_warp(lane_id, src_k, dst_k, item_size_bytes);
      if (host_cache_v != nullptr && device_buffer_v != nullptr) {
        const auto src_v = static_cast<const char*>(host_cache_v) +
                           (host_loc * host_v_stride_0 + kv_head * host_v_stride_1) * dtype_size_bytes;
        auto dst_v = static_cast<char*>(device_buffer_v) +
                     (device_loc * device_v_stride_0 + kv_head * device_v_stride_1) * dtype_size_bytes;
        transfer_item_warp(lane_id, src_v, dst_v, item_size_bytes);
      }
      ++wrote_count;
    }
    if (lane_id == 0 && wrote_count == PAGE_SIZE) s_hit[i] = 1;
  }

  __syncthreads();
  __threadfence();

  // Phase E: a page is resident only after its whole page (all PAGE_SIZE tokens,
  // K and V) is written.
  for (int i = tid; i < num_miss; i += BLOCK_SIZE) {
    const int s = s_evict[i];
    resident_pages[req_idx * resident_stride_0 + kv_head * resident_stride_1 + s] =
        (s_hit[i] != 0) ? s_sel[s_miss[i]] : -1;
  }

  if (ENABLE_STATS && tid == 0 && counters != nullptr) {
    const int hits = s_count - num_miss;
    atomicAdd(reinterpret_cast<unsigned long long*>(counters + 0), (unsigned long long)hits);
    atomicAdd(reinterpret_cast<unsigned long long*>(counters + 1), (unsigned long long)num_miss);
    atomicAdd(reinterpret_cast<unsigned long long*>(counters + 2), (unsigned long long)hits);
    atomicAdd(reinterpret_cast<unsigned long long*>(counters + 3), (unsigned long long)num_miss);
  }
}

template <int BLOCK_SIZE, int PAGE_K, int PAGE_SIZE, int Q_PER_KV, bool ENABLE_STATS>
void fused_page_residency_swap_in(
    tvm::ffi::TensorView top_k_pages,
    tvm::ffi::TensorView resident_pages,
    tvm::ffi::TensorView host_cache_locs,
    tvm::ffi::TensorView fixed_device_locs,
    tvm::ffi::TensorView host_cache_k,
    tvm::ffi::TensorView host_cache_v,
    tvm::ffi::TensorView device_buffer_k,
    tvm::ffi::TensorView device_buffer_v,
    tvm::ffi::TensorView req_pool_indices,
    tvm::ffi::TensorView seq_lens,
    tvm::ffi::TensorView active_page_lens,
    tvm::ffi::TensorView num_real_reqs,
    tvm::ffi::TensorView counters,
    int64_t item_size_bytes) {
  using namespace host;

  const int64_t bs = top_k_pages.shape()[0];
  const int64_t kv_heads = fixed_device_locs.shape()[1];
  const auto device = LaunchKernel::resolve_device(top_k_pages.device());
  const dim3 grid(bs, kv_heads);
  const int64_t dtype_size_bytes = host_cache_k.dtype().bits / 8;

  int64_t* counters_ptr =
      (ENABLE_STATS && counters.ndim() != 0)
          ? static_cast<int64_t*>(counters.data_ptr())
          : nullptr;

  auto launch = [&](auto kernel_fn, const auto* seq_ptr, const auto* page_ptr,
                    const auto* rpi_ptr) {
    LaunchKernel(grid, BLOCK_SIZE, device, 0)(
        kernel_fn,
        static_cast<const int32_t*>(top_k_pages.data_ptr()),
        static_cast<int32_t*>(resident_pages.data_ptr()),
        static_cast<const int64_t*>(host_cache_locs.data_ptr()),
        static_cast<const int64_t*>(fixed_device_locs.data_ptr()),
        host_cache_k.data_ptr(),
        host_cache_v.ndim() == 0 ? (const void*)nullptr : host_cache_v.data_ptr(),
        device_buffer_k.data_ptr(),
        device_buffer_v.ndim() == 0 ? (void*)nullptr : device_buffer_v.data_ptr(),
        rpi_ptr,
        seq_ptr,
        page_ptr,
        static_cast<const int32_t*>(num_real_reqs.data_ptr()),
        counters_ptr,
        top_k_pages.strides()[0],
        top_k_pages.strides()[1],
        resident_pages.strides()[0],
        resident_pages.strides()[1],
        fixed_device_locs.strides()[0],
        fixed_device_locs.strides()[1],
        host_cache_locs.strides()[0],
        host_cache_k.strides()[0],
        host_cache_k.strides()[1],
        host_cache_v.ndim() == 0 ? 0 : host_cache_v.strides()[0],
        host_cache_v.ndim() == 0 ? 0 : host_cache_v.strides()[1],
        device_buffer_k.strides()[0],
        device_buffer_k.strides()[1],
        device_buffer_v.ndim() == 0 ? 0 : device_buffer_v.strides()[0],
        device_buffer_v.ndim() == 0 ? 0 : device_buffer_v.strides()[1],
        dtype_size_bytes,
        item_size_bytes);
  };

  const auto seq_dtype = seq_lens.dtype();
  const auto page_dtype = active_page_lens.dtype();
  const auto rpi_dtype = req_pool_indices.dtype();
  const bool seq_i64 = (seq_dtype.code == kDLInt && seq_dtype.bits == 64);
  const bool page_i64 = (page_dtype.code == kDLInt && page_dtype.bits == 64);
  const bool rpi_i64 = (rpi_dtype.code == kDLInt && rpi_dtype.bits == 64);

#define FUSED_PAGE_LAUNCH(SEQT, PAGET, RPIT)                                          \
  launch(                                                                            \
      fused_page_residency_swap_in_kernel<BLOCK_SIZE, PAGE_K, PAGE_SIZE, Q_PER_KV,   \
                                          ENABLE_STATS, SEQT, PAGET, RPIT>,          \
      static_cast<const SEQT*>(seq_lens.data_ptr()),                                 \
      static_cast<const PAGET*>(active_page_lens.data_ptr()),                        \
      static_cast<const RPIT*>(req_pool_indices.data_ptr()))

  if (seq_i64) {
    if (page_i64) {
      if (rpi_i64) FUSED_PAGE_LAUNCH(int64_t, int64_t, int64_t);
      else FUSED_PAGE_LAUNCH(int64_t, int64_t, int32_t);
    } else {
      if (rpi_i64) FUSED_PAGE_LAUNCH(int64_t, int32_t, int64_t);
      else FUSED_PAGE_LAUNCH(int64_t, int32_t, int32_t);
    }
  } else {
    if (page_i64) {
      if (rpi_i64) FUSED_PAGE_LAUNCH(int32_t, int64_t, int64_t);
      else FUSED_PAGE_LAUNCH(int32_t, int64_t, int32_t);
    } else {
      if (rpi_i64) FUSED_PAGE_LAUNCH(int32_t, int32_t, int64_t);
      else FUSED_PAGE_LAUNCH(int32_t, int32_t, int32_t);
    }
  }
#undef FUSED_PAGE_LAUNCH
}

template <int BLOCK_SIZE, int NUM_TOP_K, int Q_PER_KV_GROUP, int HASH_SIZE, typename ReqPoolIndicesT, typename SparseLensT>
__global__ void prepare_headwise_tokens_kernel(
    const int32_t* __restrict__ top_k_result,
    const ReqPoolIndicesT* __restrict__ req_pool_indices,
    const SparseLensT* __restrict__ sparse_lens,
    const int64_t* __restrict__ req_to_host_pool,
    int32_t* __restrict__ headwise_tokens,
    int32_t* __restrict__ missing_count,
    int64_t top_k_stride_0,
    int64_t top_k_stride_1,
    int64_t req_to_host_stride_0,
    int64_t headwise_stride_0,
    int64_t headwise_stride_1) {
  const int bid = blockIdx.x;
  const int kv_head = blockIdx.y;
  const int tid = threadIdx.x;

  extern __shared__ int32_t smem[];
  int32_t* hash_table = smem;
  int32_t* write_count = hash_table + HASH_SIZE;
  int32_t* miss_count = write_count + 1;

  for (int i = tid; i < HASH_SIZE; i += BLOCK_SIZE) {
    hash_table[i] = HASH_EMPTY;
  }
  if (tid == 0) {
    *write_count = 0;
    *miss_count = 0;
  }
  for (int i = tid; i < NUM_TOP_K; i += BLOCK_SIZE) {
    headwise_tokens[bid * headwise_stride_0 + kv_head * headwise_stride_1 + i] = -1;
  }
  __syncthreads();

  if (tid == 0) {
    missing_count[bid * gridDim.y + kv_head] = 0;
  }

  const int64_t req_idx = req_pool_indices[bid];
  const int selected_count =
      sparse_lens[bid] < NUM_TOP_K ? static_cast<int>(sparse_lens[bid]) : NUM_TOP_K;
  const int q_head_start = kv_head * Q_PER_KV_GROUP;
  const int total_candidates = Q_PER_KV_GROUP * selected_count;

  for (int linear_idx = tid; linear_idx < total_candidates; linear_idx += BLOCK_SIZE) {
    const int q_offset = linear_idx / selected_count;
    const int topk_idx = linear_idx - q_offset * selected_count;
    const int q_head = q_head_start + q_offset;
    const int32_t token =
        top_k_result[bid * top_k_stride_0 + q_head * top_k_stride_1 + topk_idx];
    if (token < 0) {
      continue;
    }

    bool inserted = false;
    int slot = hash_slot(token, HASH_SIZE);
    for (int probe = 0; probe < HASH_SIZE; ++probe) {
      int32_t old = atomicCAS(hash_table + slot, HASH_EMPTY, token);
      if (old == HASH_EMPTY) {
        inserted = true;
        break;
      }
      if (old == token) {
        break;
      }
      slot += 1;
      if (slot == HASH_SIZE) {
        slot = 0;
      }
    }

    if (!inserted) {
      continue;
    }

    const int64_t host_loc = req_to_host_pool[req_idx * req_to_host_stride_0 + token];
    if (host_loc < 0) {
      atomicAdd(miss_count, 1);
      continue;
    }

    const int out_idx = atomicAdd(write_count, 1);
    if (out_idx < selected_count) {
      headwise_tokens[bid * headwise_stride_0 + kv_head * headwise_stride_1 + out_idx] = token;
    }
  }
  __syncthreads();

  if (tid == 0) {
    missing_count[bid * gridDim.y + kv_head] = *miss_count;
  }
}

template <int BLOCK_SIZE, int NUM_TOP_K, int Q_PER_KV_GROUP, int HASH_SIZE>
void prepare_headwise_tokens_cuda(
    tvm::ffi::TensorView top_k_result,
    tvm::ffi::TensorView req_pool_indices,
    tvm::ffi::TensorView sparse_lens,
    tvm::ffi::TensorView req_to_host_pool,
    tvm::ffi::TensorView headwise_tokens,
    tvm::ffi::TensorView missing_count) {
  using namespace host;

  const int64_t bs = top_k_result.shape()[0];
  const int64_t q_heads = top_k_result.shape()[1];
  const int64_t kv_heads = q_heads / Q_PER_KV_GROUP;
  const auto device = LaunchKernel::resolve_device(top_k_result.device());
  const dim3 grid(bs, kv_heads);
  const size_t smem_bytes = (HASH_SIZE + 2) * sizeof(int32_t);

  auto launch = [&](auto kernel_fn, const auto* rpi_ptr, const auto* sparse_lens_ptr) {
    LaunchKernel(grid, BLOCK_SIZE, device, smem_bytes)(
        kernel_fn,
        static_cast<const int32_t*>(top_k_result.data_ptr()),
        rpi_ptr,
        sparse_lens_ptr,
        static_cast<const int64_t*>(req_to_host_pool.data_ptr()),
        static_cast<int32_t*>(headwise_tokens.data_ptr()),
        static_cast<int32_t*>(missing_count.data_ptr()),
        top_k_result.strides()[0],
        top_k_result.strides()[1],
        req_to_host_pool.strides()[0],
        headwise_tokens.strides()[0],
        headwise_tokens.strides()[1]);
  };

  const auto rpi_dtype = req_pool_indices.dtype();
  const auto lens_dtype = sparse_lens.dtype();
  const bool rpi_is_i64 = (rpi_dtype.code == kDLInt && rpi_dtype.bits == 64);
  const bool lens_is_i64 = (lens_dtype.code == kDLInt && lens_dtype.bits == 64);

  if (rpi_is_i64 && lens_is_i64) {
    launch(
        prepare_headwise_tokens_kernel<BLOCK_SIZE, NUM_TOP_K, Q_PER_KV_GROUP, HASH_SIZE, int64_t, int64_t>,
        static_cast<const int64_t*>(req_pool_indices.data_ptr()),
        static_cast<const int64_t*>(sparse_lens.data_ptr()));
  } else if (rpi_is_i64 && !lens_is_i64) {
    launch(
        prepare_headwise_tokens_kernel<BLOCK_SIZE, NUM_TOP_K, Q_PER_KV_GROUP, HASH_SIZE, int64_t, int32_t>,
        static_cast<const int64_t*>(req_pool_indices.data_ptr()),
        static_cast<const int32_t*>(sparse_lens.data_ptr()));
  } else if (!rpi_is_i64 && lens_is_i64) {
    launch(
        prepare_headwise_tokens_kernel<BLOCK_SIZE, NUM_TOP_K, Q_PER_KV_GROUP, HASH_SIZE, int32_t, int64_t>,
        static_cast<const int32_t*>(req_pool_indices.data_ptr()),
        static_cast<const int64_t*>(sparse_lens.data_ptr()));
  } else {
    launch(
        prepare_headwise_tokens_kernel<BLOCK_SIZE, NUM_TOP_K, Q_PER_KV_GROUP, HASH_SIZE, int32_t, int32_t>,
        static_cast<const int32_t*>(req_pool_indices.data_ptr()),
        static_cast<const int32_t*>(sparse_lens.data_ptr()));
  }
}

// Page-wise q-head -> kv-head union/dedup for page_size > 1 residency.
//
// One block handles one (batch, kv_head). It hash-dedups the selected page IDs
// from all q-heads in the kv group over `[0:page_len]` (page_len = page_lens[b],
// the active page count = active_len / page_size) into a compacted, `-1`-padded
// `headwise_pages [B, KVH, PAGE_K]`, and writes the unique page count to
// `headwise_page_lens [B, KVH]`. Padding `-1` is never inserted as a real page.
// The union key is the request-local logical page ID; duplicate pages within one
// (batch, kv_head) collapse to a single entry.
template <int BLOCK_SIZE, int PAGE_K, int Q_PER_KV_GROUP, int HASH_SIZE, typename PageLensT>
__global__ void prepare_headwise_pages_kernel(
    const int32_t* __restrict__ top_k_pages,
    const PageLensT* __restrict__ page_lens,
    int32_t* __restrict__ headwise_pages,
    int32_t* __restrict__ headwise_page_lens,
    int64_t top_k_stride_0,
    int64_t top_k_stride_1,
    int64_t headwise_stride_0,
    int64_t headwise_stride_1) {
  const int bid = blockIdx.x;
  const int kv_head = blockIdx.y;
  const int tid = threadIdx.x;

  extern __shared__ int32_t smem[];
  int32_t* hash_table = smem;
  int32_t* write_count = hash_table + HASH_SIZE;

  for (int i = tid; i < HASH_SIZE; i += BLOCK_SIZE) {
    hash_table[i] = HASH_EMPTY;
  }
  if (tid == 0) *write_count = 0;
  for (int i = tid; i < PAGE_K; i += BLOCK_SIZE) {
    headwise_pages[bid * headwise_stride_0 + kv_head * headwise_stride_1 + i] = -1;
  }
  __syncthreads();

  int page_len = static_cast<int>(page_lens[bid]);
  if (page_len > PAGE_K) page_len = PAGE_K;
  const int q_head_start = kv_head * Q_PER_KV_GROUP;
  const int total_candidates = Q_PER_KV_GROUP * page_len;

  for (int linear_idx = tid; linear_idx < total_candidates; linear_idx += BLOCK_SIZE) {
    const int q_offset = linear_idx / page_len;
    const int page_slot = linear_idx - q_offset * page_len;
    const int q_head = q_head_start + q_offset;
    const int32_t page = top_k_pages[bid * top_k_stride_0 + q_head * top_k_stride_1 + page_slot];
    if (page < 0) continue;  // padding is never a real page

    bool inserted = false;
    int slot = hash_slot(page, HASH_SIZE);
    for (int probe = 0; probe < HASH_SIZE; ++probe) {
      const int32_t old = atomicCAS(hash_table + slot, HASH_EMPTY, page);
      if (old == HASH_EMPTY) { inserted = true; break; }
      if (old == page) break;  // duplicate collapses
      slot = (slot + 1 == HASH_SIZE) ? 0 : slot + 1;
    }
    if (!inserted) continue;

    const int out_idx = atomicAdd(write_count, 1);
    if (out_idx < PAGE_K) {
      headwise_pages[bid * headwise_stride_0 + kv_head * headwise_stride_1 + out_idx] = page;
    }
  }
  __syncthreads();

  if (tid == 0) {
    int n = *write_count;
    headwise_page_lens[bid * gridDim.y + kv_head] = n < PAGE_K ? n : PAGE_K;
  }
}

template <int BLOCK_SIZE, int PAGE_K, int Q_PER_KV_GROUP, int HASH_SIZE>
void prepare_headwise_pages_cuda(
    tvm::ffi::TensorView top_k_pages,
    tvm::ffi::TensorView page_lens,
    tvm::ffi::TensorView headwise_pages,
    tvm::ffi::TensorView headwise_page_lens) {
  using namespace host;

  const int64_t bs = top_k_pages.shape()[0];
  const int64_t q_heads = top_k_pages.shape()[1];
  const int64_t kv_heads = q_heads / Q_PER_KV_GROUP;
  const auto device = LaunchKernel::resolve_device(top_k_pages.device());
  const dim3 grid(bs, kv_heads);
  const size_t smem_bytes = (HASH_SIZE + 1) * sizeof(int32_t);

  static_assert(HASH_SIZE >= 2 * PAGE_K,
                "page union hash table must be at least 2x the page capacity");

  auto launch = [&](auto kernel_fn, const auto* page_lens_ptr) {
    LaunchKernel(grid, BLOCK_SIZE, device, smem_bytes)(
        kernel_fn,
        static_cast<const int32_t*>(top_k_pages.data_ptr()),
        page_lens_ptr,
        static_cast<int32_t*>(headwise_pages.data_ptr()),
        static_cast<int32_t*>(headwise_page_lens.data_ptr()),
        top_k_pages.strides()[0],
        top_k_pages.strides()[1],
        headwise_pages.strides()[0],
        headwise_pages.strides()[1]);
  };

  const auto lens_dtype = page_lens.dtype();
  const bool lens_is_i64 = (lens_dtype.code == kDLInt && lens_dtype.bits == 64);
  if (lens_is_i64) {
    launch(prepare_headwise_pages_kernel<BLOCK_SIZE, PAGE_K, Q_PER_KV_GROUP, HASH_SIZE, int64_t>,
           static_cast<const int64_t*>(page_lens.data_ptr()));
  } else {
    launch(prepare_headwise_pages_kernel<BLOCK_SIZE, PAGE_K, Q_PER_KV_GROUP, HASH_SIZE, int32_t>,
           static_cast<const int32_t*>(page_lens.data_ptr()));
  }
}

}  // namespace
