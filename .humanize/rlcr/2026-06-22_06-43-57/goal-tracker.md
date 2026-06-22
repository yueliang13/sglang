# Goal Tracker

<!--
This file tracks the ultimate goal, acceptance criteria, and plan evolution.
RULES:
- IMMUTABLE SECTION: Do not modify after Round 0 initialization
- MUTABLE SECTION: Update each round, document all changes
-->

## IMMUTABLE SECTION
<!-- Do not modify after initialization -->

### Ultimate Goal

Port the standalone token-level IVF clustering retrieval sketched in `python/sglang/srt/mem_cache/sparsity/algorithms/cluster_headwise_demo.py` (a non-functional demo) into a first-class framework algorithm `IVFTokenWiseAlgorithm(BaseSparseAlgorithmImpl)` registered as `"ivf_tokenwise"`. It implements the `BaseSparseAlgorithmImpl` lifecycle (`_initialize_representation_pools`, `_compute_page_representations`, `retrieve_topk`) with token-level IVF semantics at `page_size == 1`: load per-layer centroids from a tensor artifact, assign each token (per KV head) to its nearest centroid, and at retrieval select per query head the request's own token positions whose cluster is among that head's top-`n_probe` query·centroid clusters. `retrieve_topk` returns `selected_indices [batch, q_heads, max_selected]` (int32, request-local positions, -1 padded) and `valid_lengths [batch, q_heads]` (int32), consumed by `SparseAlgorithmRuntime`.

Four confirmed user decisions: (1) request-scoped membership scan, not a global inverted list; (2) tensor-artifact centroids, no runtime faiss; (3) `top_k` is the final token budget with a separate `n_probe`; (4) no recent-token retention.

### Acceptance Criteria
<!-- Full positive/negative tests in humanize_docs/ivf_plan.md; concise statements here -->

- AC-1: `IVFTokenWiseAlgorithm(BaseSparseAlgorithmImpl)` exists, registered as `"ivf_tokenwise"` in factory.py, constructible via `create_sparse_algorithm`; module imports without faiss installed.
- AC-2: Init validates `page_size == 1`, `nlist > 0`, `1 <= n_probe <= nlist`, `top_k >= 1`.
- AC-3: Per-layer centroids load from a configured tensor artifact with schema validation; `l1_cent[layer]` is `[kv_heads, n_list, head_dim]`; no hard-coded path, no faiss call.
- AC-4: `_compute_page_representations` maps request-local positions to allocator slots (`req_to_token`), translates for k_buffer reads, assigns nearest centroid, writes `key_ids[slot, kv_head]`, `token_valid[slot]`, `slot_epoch[slot]`; incremental (new range only).
- AC-5: Artifact-declared metric applied consistently for assignment and probing (l2: argmin / neg-distance; ip: normalized dot); unsupported metric raises.
- AC-6: `retrieve_topk` returns `selected_indices [batch, q_heads, max_selected]` int32 (-1 pad) and `valid_lengths [batch, q_heads]` int32; GQA `group = q_heads // kv_heads`, divisibility validated.
- AC-7: No cross-request leakage / no stale-slot selection; keep position only if `token_valid[s]` and `slot_epoch[s] == current_epoch[req]`.
- AC-8: Empty-cluster handling per `(request, kv_head)`; effective probe `min(n_probe, occupied_cluster_count)`; empty clusters excluded.
- AC-9: Deterministic bounded selection to a single `top_k` budget, clusters by score desc then position asc, no recent retention; short/disabled requests return empty.
- AC-10: Integration through `SparseAlgorithmRuntime._headwise_pages_to_fixed_token_positions`: 3D output expanded at page_size=1, ownership-filtered, deduped, sorted, truncated/back-filled to `target_lens`.

---

## MUTABLE SECTION
<!-- Update each round with justification for changes -->

### Plan Version: 1 (Updated: Round 0)

#### Plan Evolution Log
| Round | Change | Reason | Impact on AC |
|-------|--------|--------|--------------|
| 0 | Initial plan | - | - |
| 0 | Mask (not clamp) invalid req_to_token slot ids in construction + retrieval | task8 Codex review: clamping -1/out-of-range slots aliased them onto real boundary slots, risking metadata corruption / leakage | Strengthens AC-7 (added regression test test_ac7_invalid_slot_not_aliased) |

#### Active Tasks
<!-- Mainline tasks only -->
| Task | Target AC | Status | Tag | Owner | Notes |
|------|-----------|--------|-----|-------|-------|
| (all mainline tasks completed this round) | - | done | - | - | see Completed and Verified |

### Blocking Side Issues
| Issue | Discovered Round | Blocking AC | Resolution Path |
|-------|-----------------|-------------|-----------------|

### Queued Side Issues
| Issue | Discovered Round | Why Not Blocking | Revisit Trigger |
|-------|-----------------|------------------|-----------------|
| Per-(i,qh) Python loop in retrieve_topk (not vectorized/CUDA-graph) | 0 | Correctness-first v1; lower-bound permits it | FUT-5 promotion (latency bottleneck) |

### Completed and Verified
| AC | Task | Completed Round | Verified Round | Evidence |
|----|------|-----------------|----------------|----------|
| AC-1, AC-2 | task1 scaffold + register + config validation | 0 | pending verification | test_ac1*, test_ac2* pass |
| AC-3 | task2 centroid artifact loader | 0 | pending verification | test_ac3* pass |
| AC-4, AC-5 | task3 construction + metric | 0 | pending verification | test_ac4*, test_ac5* pass |
| AC-6, AC-9 | task4 retrieve_topk membership scan | 0 | pending verification | test_ac6*, test_ac9* pass |
| AC-7, AC-8 | task5 anti-leakage + empty-cluster | 0 | pending verification | test_ac7*, test_ac8 (in test_ac6_ac9) pass |
| AC-10 | task6 runtime integration | 0 | pending verification | test_ac10* pass |
| AC-1..AC-10 | task7 unit tests | 0 | pending verification | 12 tests pass |
| AC-7, AC-8 | task8 Codex review | 0 | pending verification | aliasing bug found+fixed; regression test added |

### Explicitly Deferred
| Task | Original AC | Deferred Since | Justification | When to Reconsider |
|------|-------------|----------------|---------------|-------------------|
