CORE_RISKS:
- Main gap is real: `forward_decode()` only has projected `q`, not hidden states or next layer `qkv_proj`. Computing `hidden_L * Wq_{L+1}` inside the backend is not current-scope.
- Better current-scope choice: A, reuse current layer `q` to score against layer `L+1` page reps. It is approximate but localized to `sparseflashinfer_backend.py` / algorithm runtime.
- B is higher-risk: it touches model modules like `models/llama.py`, where `qkv_proj(hidden_states)` happens before `RadixAttention`, and would need cross-layer weight access plus hidden-state plumbing through the attention backend.

MISSING_REQUIREMENTS:
- Define prefetch as optional best-effort only. Correctness must still come from normal real top-k + verify swap-in before layer `L+1` attention.
- Add resident tracking shape effectively per `(layer, req, kv_head, slot)`. Existing `req_device_buffer_tokens[layer, req, slot]` is insufficient because packed MHA stores different tokens per KV head in the same physical slot row.
- Add lifecycle reset for the new tracking on request admit, direct admit, finish, and any buffer reallocation path.
- Add stream/event ownership in `MHAHiSparseCoordinator`, including waiting before request release.

TECHNICAL_GAPS:
- Per-layer device pools make prefetch into `k_buffer[L+1]` / `v_buffer[L+1]` safe from clobbering layer `L`; physical slot ids are shared, but storage is per layer.
- Skip logic must match FlashInfer metadata. `call_begin_forward()` builds one request-level `kv_indices` from fixed slots, so verification must guarantee every real selected token for each KV head is in one of those included fixed slots.
- Current headwise kernel `load_headwise_cache_to_device_buffer_mha` unconditionally copies `top_k_tokens[b, kv_head, i]` into `fixed_device_locs[b, kv_head, i]`; it has no resident-token input, no per-head tracking update, and no LRU.
- Async hazards: prefetch stream writes layer `L+1` buffers/tracking while verify may read/write them. Verify must wait on the prefetch event for that layer/batch before checking hits.
- Speculative top-k must still run host-pool validation like current `prepare_headwise_tokens_cuda`; missing host KV cannot be silently treated as a hit.
- Sparse edge cases must skip prefetch: no sparse requests, `sparse_mask` false, first/last layer boundary, empty candidate pages, and batch entries with short history.

ALTERNATIVE_DIRECTIONS:
- Start with A plus same-slot skip: only skip if `(layer, req, kv_head, topk_slot)` already contains the exact token. Simpler and metadata-safe, but lower hit rate.
- Stronger version: set-based per-head resident matching across the first `sparse_lens` slots. Higher hit rate, but requires assigning misses to remaining slots while preserving that all real selected tokens are inside FlashInfer’s fixed page table.
- Defer B until A proves useful; B should be a separate design because it changes model/backend ownership boundaries.

QUESTIONS_FOR_USER:
- Is approximate `q_L` reuse acceptable for the first implementation, with hit-rate measured before adding hidden-state plumbing?
- Should skip count only same-slot hits, or any-slot hits within the fixed top-k region?
- Is the initial target only packed headwise mode (`headwise_packed_optimal=True`), since non-packed per-head slots are currently unsupported?

CANDIDATE_CRITERIA:
- Correctness: outputs match baseline because real top-k verify always completes before attention.
- Safety: no races under a separate CUDA stream; request finish waits for pending prefetch.
- Metadata: FlashInfer `kv_indices` always point to slots containing the verified real selected KV set.
- Tracking: resident tokens are tracked per layer, request, KV head, and slot.
- Performance: report hit rate, skipped H2D bytes, prefetch overlap time, and TPOT change versus current unconditional swap-in.
