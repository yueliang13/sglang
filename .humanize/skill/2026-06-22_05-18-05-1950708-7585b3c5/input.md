# Ask Codex Input

## Question

You are doing convergence round 2 of an RLCR plan reasonability review for SGLang. In round 1 you raised REQUIRED_CHANGES. Below is the revised candidate (v2). Verify whether each round-1 REQUIRED_CHANGE is resolved. Be concrete; do not write code.

Round-1 REQUIRED_CHANGES were: resolve DECs as design commitments; specify index domains (full allocator slot vs HiSparse device slot); add stale-slot mechanism AC tested independently of leakage; rewrite AC-6 ownership to verify mapping through current req_to_token + metadata; rewrite AC-8 with deterministic candidate policy + valid_length=min(occupancy,budget) and NOT claim runtime preserves ranking; add validation ACs (nlist>0, 1<=n_probe<=nlist, candidate_budget, recent constraints); expand centroid validation (dtype/finite/layer coverage/dims/kv_heads/nlist/device); define + test metric consistency; fix AC-4 untouched-slot negative test; AC-7 effective probe min(n_probe,occupied); add integration AC through runtime headwise path; deterministic tie handling.

Framework reality (unchanged): pools global keyed by physical slot; at page_size==1 the runtime sorts positions ASCENDING then truncates to target_lens (keeps earliest, not best-ranked); downstream needs request-local positions; faiss undeclared.

Output ONLY:
AGREE:
DISAGREE:
REQUIRED_CHANGES:
OPTIONAL_IMPROVEMENTS:
UNRESOLVED:

# Candidate plan v2:
# Candidate Plan v2 — IVFTokenWiseAlgorithm (addresses round-1 REQUIRED_CHANGES)

## Design commitments (resolving round-1)
- Persistent metadata keyed by the FULL ALLOCATOR slot obtained from `req_to_token[req, pos]`; key-buffer reads may translate to HiSparse device slot via `translate_loc_from_full_to_hisparse_device` (mirror QuestHeadWise). `retrieve_topk` emits REQUEST-LOCAL positions only.
- Algorithm performs its OWN final selection (count <= candidate_budget) because the runtime's `_headwise_pages_to_fixed_token_positions` sorts positions ASCENDING then truncates to `target_lens` — i.e. it keeps EARLIEST positions, NOT the highest-ranked. Quality-aware final token rerank is therefore explicitly FUT.
- Centroids load ONLY from a documented tensor artifact (e.g. .safetensors/.pt) with a declared schema and metric; NO faiss import in v1, NO hard-coded path.
- Assignment and query scoring use the SAME artifact-declared metric (default: L2 → argmin assignment; if metric=ip, normalized dot-product for both). Tests assert consistency.
- Stale-slot safety relies on the framework write-before-read lifecycle (construction precedes retrieval, gated by `states.repr_constructed` / `last_constructed_page` / `min_sparse_prompt_len`, same guarantee QuestHeadWise uses) plus `token_valid[slot]` set on assignment; the membership scan reads only the request's own `req_to_token` slots. An explicit generation counter is FUT.

## Acceptance Criteria (current-loop; deterministic positive+negative tests)
- AC-1: `IVFTokenWiseAlgorithm(BaseSparseAlgorithmImpl)` registered as `"ivf_tokenwise"`; `create_sparse_algorithm` returns it. Pos: registry construct succeeds; importing the module needs no faiss. Neg: unknown name raises.
- AC-2: Init validates `page_size==1` and config: `nlist>0`, `1<=n_probe<=nlist`, `candidate_budget>=top_k`, `num_recent_tokens>=0`. Pos: valid config constructs. Neg: each invalid value (page_size!=1, nlist=0, n_probe>nlist, candidate_budget<top_k, negative recent) raises ValueError.
- AC-3: Per-layer centroid tensor artifact loader validates: finite floating dtype, exact layer coverage/ids for `[start_layer,end_layer)`, kv_head count and head_dim matching `token_to_kv_pool.get_key_buffer(start_layer)`, `nlist`, device placement. `l1_cent[layer]` = `[kv_heads,n_list,head_dim]`. Pos: valid artifact loads correct shapes per layer. Neg: missing layer / wrong head_dim / wrong kv_heads / non-float / NaN raises descriptive error; no hard-coded path or faiss call present.
- AC-4: `_compute_page_representations` maps request-local positions -> allocator slots (`req_to_token`) -> device slots, reads `k_buffer`, assigns each (token,kv_head) to nearest centroid by the artifact metric, writes `key_ids[slot,kv_head]` and `token_valid[slot]=True`; updates ONLY the new token range (incremental; no full-pool rewrite per layer/step). Pos: after extend+decode, a queried slot returns its correct cluster id. Neg: a slot never written stays `token_valid=False`; a previously-valid untouched slot stays valid (decode does not flip it); a single decode step does not write the entire pool.
- AC-5: Metric consistency — artifact declares its metric; assignment and query·centroid scoring both use that metric (L2 or normalized-ip). Pos: with metric=L2, assignment uses argmin cdist and scoring ranks by negative-distance/ip consistently; a constructed token nearest centroid c is assigned c and centroid c scores highest for a query equal to that key. Neg: an artifact whose declared metric is unsupported raises; mixing metrics is not silently allowed.
- AC-6: `retrieve_topk` returns `selected_indices [batch,q_heads,max_selected]` int32 (request-local positions, -1 pad) and `valid_lengths [batch,q_heads]` int32; GQA `group=q_heads//kv_heads` expansion; validates divisibility. Pos: GQA model returns per-q-head selections matching its KV head's clusters; shapes/dtypes correct. Neg: `q_heads%kv_heads!=0` raises.
- AC-7: No cross-request leakage / no stale-slot selection. The scan reads only `req_to_token[req,start_len:seq_len]`; every returned position p satisfies that `req_to_token[req,p]` is a currently-valid slot assigned in this request's epoch. Pos: interleaved 2-request test — each request's selections all lie in its own `[start_len,seq_len)` and map to its own slots. Neg: a slot belonging to another request, or a freed slot reused but not yet reassigned by the new owner, never appears.
- AC-8: Empty-cluster handling per (request, kv_head): effective probe = `min(n_probe, occupied_cluster_count_for_request_head)`; clusters with zero of the request's own tokens are excluded BEFORE selection. Pos: a head whose request-tokens occupy k<n_probe clusters probes only those k. Neg: an empty cluster is never chosen; no token from an unoccupied cluster is returned.
- AC-9: Deterministic bounded candidate + recent + short-seq policy. Probe top clusters by query·centroid (desc, tie-break lower cluster id); collect the request's member positions; if total>candidate_budget, include whole higher-scoring clusters first, then within the boundary cluster by ascending position; `valid_length=min(matching_occupancy,candidate_budget)`. Recent `num_recent_tokens` positions are always retained and unioned. If candidate region length `<= num_recent_tokens` or `< min_sparse_prompt_len` or `sparse_mask[i]=False`, return empty for that request (runtime fallback supplies tokens). Pos: occupancy>budget yields exactly budget, higher-scoring clusters first, deterministic; long request includes recent tokens. Neg: output never exceeds candidate_budget; short/disabled request never emits non-empty selections.
- AC-10: Integration through `SparseAlgorithmRuntime.select_token_positions` / `_headwise_pages_to_fixed_token_positions`: 3D output is consumed, expanded at page_size=1 to request-local tokens, ownership-filtered, deduped, sorted, truncated/back-filled to `target_lens`, and feeds the swap-in path shape. Pos: end-to-end on synthetic pool yields a `[batch,q_heads,target_len]` tensor with valid positions and fallback when under-filled. Neg: returning a 2D tensor or out-of-range positions is caught (raises in swap-in validation).

## Path Boundaries
- Upper: registered token-only IVF algorithm, configured per-layer tensor centroids w/ schema validation, full-slot-keyed assignment + token_valid, request-scoped membership-scan retrieval, correct GQA, deterministic bounded candidate policy, recent-token + short-seq fallback, runtime integration, multi-request leak-free, unit + integration tests AC-1..AC-10.
- Lower: same registered algorithm + contract, single + interleaved multi-request correctness at page_size==1, tensor-artifact centroids, deferring inverted-list fast path, quality-aware rerank, explicit generation counter, CUDA-graph/triton.
- Allowed: torch ops; new `sparse_extra_config` keys (`centroid_path`, `nlist`, `n_probe`, `num_recent_tokens`, `candidate_budget`, `metric`). Cannot: change `BaseSparseAlgorithmImpl` signatures / attention kernels / KV allocator / runtime post-processing; no mandatory faiss; no hard-coded path.

## Decisions to confirm with user (deviations from draft + behavior semantics)
- DEC-1: retrieval = request-scoped membership scan (recommended) vs draft's global inverted list. Defers inverted list to FUT-1.
- DEC-2: centroids = offline tensor artifact, no runtime faiss (recommended) vs draft's runtime `faiss.read_index`. Defers faiss to FUT-2.
- DEC-3: `top_k` = final token budget with separate cluster-probe `n_probe` (recommended) vs `top_k` = cluster count.
- DEC-4: recent-token policy = always retain `num_recent_tokens`, short/disabled request returns empty for runtime fallback (recommended) vs no recent retention.

## Task Breakdown
- task1 coding AC-1,AC-2: scaffold + register + page_size/config validation.
- task2 coding AC-3: centroid tensor artifact loader + schema validation.
- task3 coding AC-4,AC-5: init pools + `_compute_page_representations` slot-keyed assignment, incremental, token_valid, metric consistency.
- task4 coding AC-6,AC-9: `retrieve_topk` membership scan, GQA expansion, deterministic bounded candidate + recent/short-seq.
- task5 coding AC-7,AC-8: anti-leakage/stale guard, empty-cluster + effective-probe handling.
- task6 coding AC-10: runtime headwise integration + fallback/truncation test.
- task7 coding AC-1..AC-10: deterministic unit tests (synthetic pools/centroids, strictly-unequal distances).
- task8 analyze AC-7,AC-8: Codex review of leakage/stale-reuse + empty-cluster correctness.

## Future Work / Out of Scope
- FUT-1 (Source DEC: DEC-1): global inverted-list fast path + `_get_token_ids_from_clusters`.
- FUT-2 (Source DEC: DEC-2): offline faiss→tensor conversion tool / optional runtime faiss.
- FUT-3: quality-aware final token rerank (runtime currently truncates by position).
- FUT-4: explicit per-slot generation counter for stale-slot safety.
- FUT-5: CUDA-graph + triton-kernel retrieval.
- FUT-6: token-level centroid retraining (page-mean vs token-level mismatch).

## Configuration

- Model: gpt-5.5
- Effort: high
- Timeout: 3600s
- Timestamp: 2026-06-22_05-18-05
- Tool: codex
