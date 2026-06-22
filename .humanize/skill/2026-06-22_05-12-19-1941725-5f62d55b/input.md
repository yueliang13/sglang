# Ask Codex Input

## Question

You are doing a REASONABILITY REVIEW of a candidate implementation plan (an RLCR plan) for SGLang. Be skeptical and concrete. Do not write code. Output ONLY the structured format at the end.

# RLCR plan contract (apply strictly)
- `AC-*` items are the CURRENT RLCR completion gates. Deferred / future / out-of-scope / post-work / successor-loop goals MUST live under `## Future Work / Out of Scope` as `FUT-*`, optionally with a current-loop handoff AC.
- Inspect each AC for deferral semantics. If an AC's MEANING makes the real work happen OUTSIDE this loop, put it under REQUIRED_CHANGES (not OPTIONAL_IMPROVEMENTS).
- Handoff AC Pattern: when preserving a future goal, a current-loop AC may cover ONLY the handoff state/artifact/documentation; it may reference `FUT-*`, but its positive and negative tests must be fully verifiable in THIS loop without completing the future work.
- Semantic deferred-AC detection: treat strings like TODO, TBD, deferred, future, follow-up, subsequent, next phase, next iteration, v2, "left for", "to be implemented in", "see FUT-" as REVIEW HINTS, not automatic blockers. Block only when the AC's meaning defers the real work and it is not a valid handoff AC.
- AC/Task bidirectional coverage: every `AC-*` must be targeted by >=1 Task Breakdown row; every Task row must target >=1 current-scope `AC-*`; no task target may be empty, `-`, `FUT-*`, or `DEC-*`.

# Context (same subsystem as a prior first-pass you can assume)
SGLang HiSparse sparse-attention framework. `BaseSparseAlgorithmImpl` subclasses implement `_initialize_representation_pools`, `_compute_page_representations`, `_retrieve_page_scores`, and may override `retrieve_topk`. Representation pools are GLOBAL, keyed by physical KV slot, sized by the whole KV pool. With `page_size==1`, `algorithm_runtime` already does ownership filtering (`start_len<=token<seq_len`), dedup, sort, final truncation to `target_lens`, and fallback on the `retrieve_topk` output (treated as page ids). Downstream swap-in needs REQUEST-LOCAL token positions. `cluster_headwise_demo.py` is a non-functional snippet (no imports, HF LlamaConfig, batch==1, full IVF rebuild). faiss is undeclared in SGLang.

# Prior agreed findings (Claude and the first Codex pass agree on these)
Conflate-global-physical-vs-request-local is the core risk; runtime already does post-processing at page_size==1; full IVF rebuild per token/layer/step is prohibitive; faiss undeclared + hard-coded path is unacceptable; stale-slot reuse needs a generation guard; request-scoped membership scan is preferable to a global mutable inverted list for v1 correctness.

# Candidate plan to review
<<<CANDIDATE_PLAN
# Candidate Plan v1 — IVFTokenWiseAlgorithm (token-level IVF as a BaseSparseAlgorithmImpl)

## Goal
Add `IVFTokenWiseAlgorithm(BaseSparseAlgorithmImpl)` (registered as `"ivf_tokenwise"`) that ports the token-level IVF retrieval from the non-functional `cluster_headwise_demo.py` snippet into the HiSparse framework. It runs at `page_size==1`, loads per-layer centroids from a configured artifact, assigns each token (per KV head) to its nearest centroid during representation construction, and at `retrieve_topk` selects, per query head, the request-local token positions whose assigned cluster is among that head's top-k query·centroid clusters. Returns `selected_indices [batch, q_heads, max_selected]` (int32, request-local logical token positions, padded -1) and `valid_lengths [batch, q_heads]` (int32).

## Design reconciliation (draft intent vs framework reality)
Confirmed by first-hand reading of base_algorithm.py, quest_headwise_algorithm.py, algorithm_runtime.py, sparseflashinfer_backend.py, factory.py:

1. Representation pools are GLOBAL, sized by the whole KV pool (`total_num_pages` from `token_to_kv_pool.sparse_representation_num_tokens`), shared across all requests, and keyed by PHYSICAL token slot. QuestHeadWise writes `page_*[layer][physical_page]`.
2. With `page_size==1`, `algorithm_runtime._headwise_pages_to_fixed_token_positions` converts each returned "page id" to a token (`page*1+0`), then filters `start_lens<=token<seq_lens`, dedups (`torch.unique` sorted), and truncates/back-fills to `target_lens` (= `sparse_lens`, the per-request token budget). So ownership-filter + dedup + sort + final top_k truncation + fallback already happen in the runtime.
3. Downstream `_swap_in_layer_to_fixed_slots` requires REQUEST-LOCAL token positions in `[start_len, seq_len)` (`req_to_host_pool[req_idx, selected_tokens]`, validates `0<=token<seq_len`).
4. `cluster_headwise_demo.py` is a non-functional snippet (no imports; uses HF `LlamaConfig`, batch==1, full IVF rebuild per add). `faiss` is undeclared in SGLang and imported nowhere else.

Consequences adopted in this plan:
- Persistent IVF metadata is keyed by PHYSICAL KV slot; `retrieve_topk` emits REQUEST-LOCAL positions.
- The algorithm DELEGATES ownership-filter/dedup/sort/final-truncation to the runtime; it returns ranked candidate request-local positions + per-head valid lengths (bounded by a configurable candidate budget), never pre-truncating below what the runtime needs.
- Primary retrieval is a REQUEST-SCOPED membership scan over the request's own tokens (look up each request-local position's physical slot via `req_to_token`, read its cluster from `key_ids[layer][phys]`, keep positions whose cluster is in that head's top-k query·centroid set). This avoids a mutable global inverted list, is incremental by construction, and guarantees no cross-request leakage. The draft's inverted-list structures (`ivf_start/ivf_len/key_position_ids/cent_bin`) are preserved as a DEFERRED optimization (FUT), not on the v1 correctness path.
- A per-slot generation/version guard (alongside `token_valid`) prevents stale reused slots from being selected.
- Centroids load from a configured artifact (path in `sparse_extra_config`); `faiss` import is optional/lazy with a clear error; no hard-coded path.

## Acceptance Criteria (current-loop gates; positive + negative tests)
- AC-1: `IVFTokenWiseAlgorithm(BaseSparseAlgorithmImpl)` exists and is registered as `"ivf_tokenwise"`; `create_sparse_algorithm` returns it. Pos: registry lookup + construct succeeds. Neg: unknown-name still raises; importing the module does NOT require faiss installed.
- AC-2: Init requires `page_size==1`. Pos: page_size=1 constructs. Neg: page_size!=1 raises ValueError.
- AC-3: Per-layer centroid loading from configured artifact; `l1_cent[layer]` shape `[kv_heads, n_list, head_dim]`, `head_num/head_dim` inferred from `token_to_kv_pool.get_key_buffer(start_layer)`. Pos: valid artifact loads correct shapes for each layer in `[start_layer,end_layer)`. Neg: missing/mismatched-shape artifact raises a descriptive error; no hard-coded filesystem path remains.
- AC-4: `_compute_page_representations` assigns each (token, kv_head) to nearest centroid (argmin over centroids) and writes `key_ids` keyed by physical slot + sets validity/generation for those slots; update is incremental (only the new token range per decode step; no full global-pool rebuild per layer/step). Pos: after extend+decode, queried slot returns correct cluster id. Neg: untouched slots keep prior validity=false; a decode step does not rewrite the entire pool.
- AC-5: `retrieve_topk` returns `selected_indices [batch, q_heads, max_selected]` int32 (request-local positions, -1 pad) and `valid_lengths [batch, q_heads]` int32; GQA expansion uses `group=q_heads//kv_heads` and validates divisibility. Pos: GQA model returns per-q-head selections consistent with its KV head's clusters; shapes/dtypes match. Neg: `q_heads % kv_heads != 0` raises.
- AC-6: No cross-request leakage and no stale-slot selection. Pos: interleaved multi-request test — every returned position lies in `[start_len, seq_len)` of its OWN request. Neg: a position belonging to another request, or a freed/reused slot from a prior request, never appears in selections.
- AC-7: Empty clusters are excluded before cluster selection; sparse-disabled / short-sequence requests return per-head empty results that the runtime maps to fallback. Pos: empty-cluster head yields no candidates from that cluster; `sparse_mask[i]=False` yields empty for request i. Neg: an empty cluster is never chosen as a top cluster; disabled request never emits non-empty selections.
- AC-8: Candidate output is bounded by a configurable candidate budget (`>= top_k`), independent of cluster occupancy, and runtime stays responsible for final dedup/sort/truncation. Pos: a request with far more cluster members than `top_k` yields a bounded tensor and runtime truncates to `target_lens`. Neg: algorithm does not return an unbounded `max_selected` equal to total cluster occupancy; algorithm does not pre-truncate to fewer than the budget.

## Path Boundaries
- Upper bound: a registered token-only IVF algorithm with configured per-layer centroid artifacts, physical-slot-keyed assignments + generation guard, request-scoped membership-scan retrieval, correct GQA expansion, runtime-delegated post-processing, multi-request leak-free, with unit tests for AC-1..AC-8.
- Lower bound: same registered algorithm and contract, single + interleaved multi-request correctness at `page_size==1`, faiss optional, centroids from artifact, deferring the inverted-list fast path and any cross-CUDA-graph optimization.
- Allowed: torch ops, optional lazy faiss import, new keys in `sparse_extra_config` (e.g. `centroid_path`, `nlist`, `n_probe`/cluster count, `num_recent_tokens`, `candidate_budget`). Cannot: change `BaseSparseAlgorithmImpl` signatures, attention kernels, KV allocator, or `algorithm_runtime` post-processing; cannot add a mandatory faiss runtime dependency or hard-coded centroid path.

## Open decisions (to route to user)
- DEC-1: Retrieval mechanism — request-scoped membership scan (recommended) vs draft's global inverted list.
- DEC-2: Centroid source — offline-exported tensor artifact + optional faiss (recommended) vs runtime `faiss.read_index`.
- DEC-3: `top_k` semantics — final token count (runtime target_lens) with a SEPARATE cluster-probe count `n_probe` (recommended) vs `top_k` meaning cluster count.
- DEC-4: v1 scope — correctness-first (membership scan, page_size==1, single+multi request), deferring inverted-list fast path + incremental compaction to FUT (recommended) vs implementing inverted list now.
- DEC-5: `num_recent_tokens` policy — recent tokens always retained and bypass IVF (recommended default `top_k_recent` from config) vs none.

## Task Breakdown (each task -> AC, tag coding/analyze)
- task1 (coding, AC-1/AC-2): scaffold class + register `"ivf_tokenwise"`; page_size==1 guard.
- task2 (coding, AC-3): centroid artifact loader (optional faiss), per-layer `l1_cent`, shape validation.
- task3 (coding, AC-4): `_initialize_representation_pools` + `_compute_page_representations` physical-slot cluster assignment + generation/validity; incremental update.
- task4 (coding, AC-5/AC-8): `retrieve_topk` request-scoped membership scan, GQA expansion, bounded candidate output + valid_lengths.
- task5 (coding, AC-6/AC-7): ownership/generation guard, empty-cluster exclusion, sparse-disabled/short-seq handling.
- task6 (analyze, AC-6): Codex review of multi-request leakage + stale-slot correctness.
- task7 (coding, AC-1..AC-8): unit tests with synthetic pools/centroids.

## Future Work / Out of Scope
- FUT-1 (Source DEC: DEC-1/DEC-4): global inverted-list fast path (`ivf_start/ivf_len/key_position_ids/cent_bin`) + `_get_token_ids_from_clusters`, once membership scan proves a bottleneck.
- FUT-2: CUDA-graph support and triton-kernel acceleration of retrieval.
- FUT-3: token-level centroid retraining pipeline (page-mean vs token-level mismatch).

CANDIDATE_PLAN

# Your task
Challenge the plan's reasonability: are the ACs current-loop verifiable and free of improper deferral? Is AC/Task coverage bidirectional and complete? Are the open decisions (DEC-1..DEC-5) correctly scoped and is the recommended option in each actually the safer engineering choice? Are there missing ACs (e.g. the generation/stale-slot guard is asserted in AC-6 but is it tested independently of leakage; is `n_probe`/cluster-count validation covered; is centroid dtype/model/layer coverage validation covered)? Is anything in the plan internally contradictory with the framework reality above? Flag any AC whose tests are not deterministic.

Output ONLY in this structure:
AGREE:
DISAGREE:
REQUIRED_CHANGES:
OPTIONAL_IMPROVEMENTS:
UNRESOLVED:

## Configuration

- Model: gpt-5.5
- Effort: high
- Timeout: 3600s
- Timestamp: 2026-06-22_05-12-19
- Tool: codex
