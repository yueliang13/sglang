CORE_RISKS:
- The proposed arrays conflate global physical KV slots with request-local token positions. Global representation state must be keyed by physical slot; returned IDs must be request-local positions.
- A global inverted list containing request-local IDs cannot safely represent multiple requests. Identical positions such as token `5` collide across requests.
- `token_valid` alone cannot prevent stale entries after physical-slot reuse. Generation/ownership metadata is required.
- Full IVF reconstruction after every token insertion, at every layer and decode step, is likely prohibitively expensive.
- FAISS is undeclared, while centroid loading depends on a machine-specific hard-coded path.
- Algorithm-side ownership filtering, deduplication, sorting, and `top_k` truncation duplicate runtime behavior for `page_size == 1` and may incorrectly remove runtime backfill candidates.

MISSING_REQUIREMENTS:
- Explicit invariant: internal IDs are physical token slots; output IDs are request-local token positions.
- A reverse mapping from physical slot to current `(request, request-local position)` or an equivalent request-scoped lookup.
- Slot allocation, eviction, request completion, rollback, prefix sharing, and reuse lifecycle hooks.
- Version/generation tags so stale IVF entries cannot become valid when a physical slot is reused.
- Defined behavior when physical translation is unavailable or non-bijective.
- Validation that `page_size == 1`; otherwise token IDs are interpreted downstream as page IDs.
- Centroid configuration: URI/path, format, dtype, dimensions, layer/head coverage, model identity, and failure policy.
- Optional dependency and backend policy when FAISS is unavailable.
- Exact semantics for `top_k`: cluster count, candidate-token cap, or final runtime token count.
- A precise `num_recent_tokens` policy and whether recent tokens bypass IVF.
- Handling of empty history, short sequences, partially initialized layers, duplicate candidates, invalid centroids, and non-divisible Q/KV head counts.
- Memory budget for per-layer metadata and temporary candidate buffers.

TECHNICAL_GAPS:
- `[total_tokens]` must mean physical pool capacity, not cumulative tokens or request-local sequence length. The draft does not preserve this distinction.
- `key_position_ids[kv_head, ...]` cannot store unqualified request-local positions in a shared pool. Store physical IDs in IVF lists and translate candidates per request.
- Filtering physical candidates using `start_len <= token < seq_len` is invalid; those bounds apply only to request-local positions.
- `req_to_token[req_idx, position]` provides local-to-physical mapping, but efficient physical-to-local conversion is not established.
- Rebuilding global lists from `token_valid` requires scanning the whole shared pool and synchronizing concurrent request updates.
- Independent writes to `key_ids`, validity, offsets, and list contents can expose inconsistent state without update ordering or synchronization.
- Algorithm-side truncation to `top_k` before runtime ownership filtering can return fewer valid tokens and force avoidable fallback.
- Returning all cluster members can create unbounded intermediate tensors even though the runtime ultimately keeps `target_lens`.
- Empty-cluster exclusion must occur before cluster selection; masking after top-cluster selection can reduce recall.
- The design does not explain centroid tensor extraction from FAISS, device placement, startup latency, or eliminating FAISS from the hot path.
- The base class still reads page-oriented configuration; merely adding `num_recent_tokens` does not define precedence over `num_recent_pages`.

ALTERNATIVE_DIRECTIONS:
- Use physical slot IDs for all persistent global metadata and IVF membership. At retrieval, derive the current request’s local-position-to-physical map and retain only matching physical candidates; return the corresponding local positions.
- Keep ownership filtering, deduplication, causal sorting, truncation, and fallback in `SparseAlgorithmRuntime`. The algorithm should return ranked candidate token positions plus valid lengths.
- Avoid a mutable global compact inverted list. Use per-physical-slot cluster assignments and request-scoped candidate extraction, or maintain deletion-capable/versioned bucket structures.
- Incrementally append/update one physical slot per decode step and compact lazily; never rebuild the entire pool synchronously per insertion.
- Load exported centroid tensors directly from configured artifacts, making FAISS an offline preparation tool rather than a runtime dependency.
- Make the algorithm explicitly token-only and reject `page_size != 1` during initialization.
- Bound candidates before materialization using a configurable candidate budget larger than final `top_k`, preserving room for runtime ownership filtering.
- Implement correctness first with request-scoped scans over physical assignments; add optimized inverted lists only after profiling proves the scan inadequate.

QUESTIONS_FOR_USER:
- Is `IVFTokenWiseAlgorithm` required to support concurrent requests, prefix sharing, and KV-slot reuse in v1?
- Can the implementation require `page_size == 1`?
- May centroid files be converted offline into framework-native tensor checkpoints?
- Does configured `top_k` mean final selected tokens, while cluster count is a separate parameter?
- Should persistent IVF entries store physical slots, with request-local positions produced only at the API boundary?
- What lifecycle notification can the algorithm receive when physical KV slots are freed or reassigned?
- Is a slower correctness-first request-scoped implementation acceptable before incremental global indexing?

CANDIDATE_CRITERIA:
- Persistent metadata is keyed exclusively by physical KV slot and protected against stale-slot reuse.
- Returned indices are request-local token positions satisfying `[start_len, seq_len)`.
- Multi-request tests demonstrate zero cross-request leakage under interleaved allocation, eviction, reuse, and shared prefixes.
- `page_size != 1` fails explicitly.
- Runtime retains responsibility for deduplication, sorting, final truncation, and fallback.
- No mandatory FAISS runtime dependency or hard-coded filesystem path exists.
- Centroid artifacts are validated against model, layer count, KV heads, head dimension, dtype, and cluster count.
- Decode updates are incremental and do not scan or rebuild the full global pool per layer.
- Candidate tensor sizes have explicit bounds independent of cluster occupancy.
- GQA expansion is correct and validates `q_heads % kv_heads == 0`.
- Empty, sparse-disabled, short-sequence, and fully stale-index cases return valid empty or fallback-compatible outputs.
- Peak memory and per-token update/retrieval latency are measured against an agreed baseline.
