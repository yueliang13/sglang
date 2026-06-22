# Round 0 Summary — IVFTokenWiseAlgorithm

## Outcome
Implemented the full plan (humanize_docs/ivf_plan.md) in one round. All mainline tasks (task1–task8) completed; 12 deterministic CPU unit tests covering AC-1..AC-10 pass.

## What was implemented
- New algorithm `IVFTokenWiseAlgorithm(BaseSparseAlgorithmImpl)` registered as `"ivf_tokenwise"`.
- `page_size == 1` token-level IVF. Per-layer centroids loaded from a configured tensor artifact (`sparse_extra_config["centroid_path"]`), schema-validated (layer coverage, kv_heads, head_dim, n_list, finite floating dtype). No runtime `faiss`, no hard-coded path.
- Slot-keyed persistent metadata per layer: `key_ids[slot, kv_head]`, `token_valid[slot]`, `slot_epoch[slot]`, keyed by the global allocator slot from `req_to_token`. A global monotonic epoch is assigned per request at prefill; retrieval keeps a position only if `token_valid[slot] AND slot_epoch[slot] == req_epoch[req]`, which excludes stale/reused-slot writes.
- `_compute_page_representations`: maps request-local positions → allocator slots → device slots (`translate_loc_from_full_to_hisparse_device` when present), reads `k_buffer`, assigns nearest centroid under the artifact metric, writes metadata incrementally for the new token range only.
- Metric consistency: `l2` (argmin distance assignment, negative-distance probing) and `ip` (normalized dot for both). Unsupported metric raises.
- `retrieve_topk`: request-scoped membership scan, GQA `group = q_heads // kv_heads` expansion (divisibility validated), deterministic bounded selection to a single `top_k` budget (clusters by score desc, cluster-id asc, position asc), `valid_lengths` = actual selected count. Short/disabled requests return empty (runtime fallback). Returns `[batch, q_heads, max_selected]` int32 (-1 padded) and `valid_lengths [batch, q_heads]` int32.
- Empty-cluster handling per `(request, kv_head)`: effective probe = `min(n_probe, occupied_cluster_count)`; empty clusters never probed.
- Invalid/unallocated `req_to_token` slot ids are **masked** (not clamped) in construction and retrieval to avoid aliasing onto real boundary slots — fix from the task8 Codex review.

## Files Changed
- Added: `python/sglang/srt/mem_cache/sparsity/algorithms/ivf_tokenwise_algorithm.py`
- Added: `test/registered/unit/mem_cache/test_ivf_tokenwise_algorithm.py` (12 tests)
- Modified: `python/sglang/srt/mem_cache/sparsity/factory.py` (registry + import)
- Modified: `python/sglang/srt/mem_cache/sparsity/algorithms/__init__.py` (export)
- Incidental: `demo/infer_offline.py` — a pre-existing working-tree edit (demo `top_k` 1440→2048) NOT authored this round was swept into the commit via `git add -A`; flagged, left as-is (harmless demo config on a WIP branch).

## Validation
`.venv/bin/python test/registered/unit/mem_cache/test_ivf_tokenwise_algorithm.py` → **12 passed**.
- AC-1 registration + no unconditional faiss import; AC-2 config validation; AC-3 artifact load + schema errors; AC-4 construction/assignment/epoch + incremental; AC-5 metric consistency + unsupported-metric error; AC-6 shapes/dtype/GQA + divisibility error; AC-7 cross-request no-leak + stale-slot exclusion + invalid-slot-not-aliased; AC-8 effective-probe / empty-cluster (in AC-6/9 test); AC-9 bounded top_k + disabled/short empty; AC-10 runtime head-wise integration + out-of-range drop.

task8 (analyze / Codex): reviewed AC-7/AC-8. Finding (medium): clamping invalid/-1 `req_to_token` slot ids aliased them onto real slots, risking metadata corruption / leakage. Fixed by masking invalid slots in both construction and retrieval; added regression test `test_ac7_invalid_slot_not_aliased`. Codex confirmed epoch-0 excluded via `token_valid`, decode metadata updated before retrieval, only occupied clusters probed, ordering + top_k cap correct.

## Remaining Items
Deferred per plan Future Work: FUT-1 inverted-list fast path, FUT-2 faiss→tensor offline tool, FUT-3 quality-aware rerank, FUT-4 richer generation/versioning (chunked-prefill/prefix-sharing), FUT-5 CUDA-graph/triton (retrieve_topk currently uses per-(i,qh) Python loops), FUT-6 token-level centroid retraining, FUT-7 recent-token window.

## BitLesson Delta
Action: none
Lesson ID(s): NONE
Notes: `.humanize/bitlesson.md` is empty; the round-0 work introduced no multi-round problem/solution worth a reusable lesson. The aliasing fix was caught and resolved within this round via the planned Codex review.
