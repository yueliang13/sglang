Read and execute below with ultrathink

## Goal Tracker Setup (REQUIRED FIRST STEP)

Before starting implementation, you MUST initialize the Goal Tracker:

1. Read @/home/liangyue/project/mlsys/InferSys/sglang/.humanize/rlcr/2026-06-22_06-43-57/goal-tracker.md
2. If the "Ultimate Goal" section says "[To be extracted...]", extract a clear goal statement from the plan
3. If the "Acceptance Criteria" section says "[To be defined...]", define 3-7 specific, testable criteria
4. Populate the "Active Tasks" table with MAINLINE tasks from the plan, mapping each to an AC and filling Tag/Owner
5. Record any already-known side issues in either "Blocking Side Issues" or "Queued Side Issues"
6. Write the updated goal-tracker.md

## Round Contract Setup (REQUIRED BEFORE CODING)

Before starting implementation, create @/home/liangyue/project/mlsys/InferSys/sglang/.humanize/rlcr/2026-06-22_06-43-57/round-0-contract.md with:

1. **One mainline objective** for this round
2. **Target ACs** (1-2 ACs only)
3. **Blocking side issues in scope** for this round
4. **Queued side issues out of scope** for this round
5. **Round success criteria**

Use this contract to keep the round focused. Do NOT let non-blocking bugs or cleanup work replace the mainline objective.

**IMPORTANT**: The IMMUTABLE SECTION can only be modified in Round 0. After this round, it becomes read-only.

---

## Implementation Plan

For all tasks that need to be completed, please use the Task system (TaskCreate, TaskUpdate, TaskList).

Every task MUST start with exactly one lane tag:
- `[mainline]` for plan-derived work that directly advances the round objective
- `[blocking]` for issues that prevent the mainline objective from succeeding safely
- `[queued]` for non-blocking bugs, cleanup, or follow-up work

Rules:
- `[mainline]` tasks are the primary success condition for the round
- `[blocking]` tasks may be resolved in the round only if they truly block mainline progress
- `[queued]` tasks must NOT become the round objective and do NOT need to be cleared before moving on
- If a new issue is not blocking the current objective, tag it `[queued]` and keep moving on the mainline

## Task Tag Routing (MUST FOLLOW)

Each task must have one routing tag from the plan: `coding` or `analyze`.

- Tag `coding`: Claude executes the task directly.
- Tag `analyze`: Claude must execute via `/humanize:ask-codex`, then integrate Codex output.
- Keep Goal Tracker "Active Tasks" columns **Tag** and **Owner** aligned with execution (`coding -> claude`, `analyze -> codex`).
- If a task has no explicit tag, default to `coding` (Claude executes directly).

# Token-Level IVF Sparse Attention Algorithm (IVFTokenWiseAlgorithm) For HiSparse

## Goal Description

Port the standalone token-level IVF clustering retrieval currently sketched in `python/sglang/srt/mem_cache/sparsity/algorithms/cluster_headwise_demo.py` (a non-functional demo: it has no imports, uses an HF `LlamaConfig`, assumes batch size 1, and fully rebuilds its inverted list on every `add`) into a first-class framework algorithm `IVFTokenWiseAlgorithm(BaseSparseAlgorithmImpl)` registered as `"ivf_tokenwise"`.

The new algorithm implements the `BaseSparseAlgorithmImpl` lifecycle (`_initialize_representation_pools`, `_compute_page_representations`, `retrieve_topk`) with token-level IVF semantics: it loads per-layer centroids from a configured tensor artifact, assigns each token (per KV head) to its nearest centroid during representation construction, and at retrieval selects — per query head — the request's own token positions whose assigned cluster is among that head's top-`n_probe` query·centroid clusters. `retrieve_topk` returns `selected_indices [batch, q_heads, max_selected]` (int32, request-local logical token positions, padded with -1) and `valid_lengths [batch, q_heads]` (int32), which the existing `SparseAlgorithmRuntime` head-wise path consumes.

This goal description and the acceptance criteria incorporate four confirmed user decisions (see `## Pending User Decisions`): (1) retrieval is a request-scoped membership scan, not a global inverted list; (2) centroids load from a tensor artifact with no runtime faiss dependency; (3) `top_k` is the final selected-token budget with a separate `n_probe` cluster count; (4) there is no recent-token retention window in this loop.

## Acceptance Criteria

Following TDD philosophy, each criterion includes positive and negative tests for deterministic verification.
The `AC-*` items are current RLCR completion gates for this implementation loop. Tests are unit-level against synthetic `req_to_token` / KV buffers / centroid artifacts; all tie cases are constructed with strictly unequal distances/scores so outcomes are deterministic.

- AC-1: `IVFTokenWiseAlgorithm(BaseSparseAlgorithmImpl)` exists and is registered as `"ivf_tokenwise"` in `python/sglang/srt/mem_cache/sparsity/factory.py`, constructible via `create_sparse_algorithm`.
  - Positive Tests (expected to PASS):
    - `create_sparse_algorithm` with a `SparseConfig` whose `algorithm == "ivf_tokenwise"` returns an `IVFTokenWiseAlgorithm` instance.
    - Importing the algorithm module succeeds in an environment where `faiss` is not installed.
  - Negative Tests (expected to FAIL):
    - `create_sparse_algorithm` with an unregistered name still raises `ValueError`.
    - Importing the module does NOT trigger an unconditional top-level `import faiss`.
- AC-2: Initialization validates `page_size == 1` and the IVF config keys read from `config.sparse_extra_config`: `nlist > 0`, `1 <= n_probe <= nlist`, `top_k >= 1`.
  - Positive Tests:
    - Construction with `page_size == 1`, `nlist=N`, `1 <= n_probe <= N`, `top_k >= 1` succeeds.
  - Negative Tests:
    - `page_size != 1` raises `ValueError`.
    - Any of `nlist <= 0`, `n_probe < 1`, `n_probe > nlist`, `top_k < 1` raises `ValueError`.
- AC-3: Per-layer centroids load from a configured tensor artifact (path/URI in `sparse_extra_config`) with schema validation; `l1_cent[layer]` has shape `[kv_heads, n_list, head_dim]`, where `kv_heads`/`head_dim` are inferred from `token_to_kv_pool.get_key_buffer(start_layer)`. No hard-coded filesystem path and no faiss call exist in the load path.
  - Positive Tests:
    - A valid artifact covering every layer in `[start_layer, end_layer)` loads tensors with the expected dtype (finite floating point), `kv_heads`, `head_dim`, `n_list`, on the algorithm device.
  - Negative Tests:
    - An artifact missing a layer in `[start_layer, end_layer)`, or with mismatched `kv_heads`/`head_dim`/`n_list`, or non-floating/NaN values, raises a descriptive error.
    - The implementation contains no hard-coded centroid path and no `faiss.read_index` call.
- AC-4: `_compute_page_representations` maps request-local positions to allocator slots via `req_to_token_pool.req_to_token`, translates to device slots when `token_to_kv_pool.translate_loc_from_full_to_hisparse_device` exists, reads `k_buffer`, assigns each `(token, kv_head)` to its nearest centroid under the artifact metric, and writes `key_ids[slot, kv_head]`, `token_valid[slot] = True`, and `slot_epoch[slot]` = the request's current registration epoch. Updates touch ONLY the new token range (incremental); no full-pool rewrite per layer/step.
  - Positive Tests:
    - After an extend followed by a decode step, the slots backing a request's tokens return their correct cluster ids and `token_valid == True`.
  - Negative Tests:
    - A slot never written keeps `token_valid == False`.
    - A previously-valid slot that is NOT in the current update range keeps its prior value (a decode step does not flip or overwrite unrelated slots, and does not write the entire pool).
- AC-5: Centroid metric is declared by the artifact and applied consistently: assignment uses that metric (default L2 → `argmin` over centroid distances) and probing scores clusters with the matching metric (L2 → rank by negative distance; `ip` → normalized dot product). Assignment and scoring never mix metrics.
  - Positive Tests:
    - With metric L2, a token equal to centroid `c` is assigned `c`, and a query equal to that key ranks centroid `c` highest.
    - With metric `ip` and normalized inputs, assignment and scoring agree on the same top centroid for a matching query/key.
  - Negative Tests:
    - An artifact declaring an unsupported metric raises `ValueError`.
    - Assignment-by-L2 combined with scoring-by-raw-dot (metric mismatch) is rejected, not silently allowed.
- AC-6: `retrieve_topk` returns `selected_indices [batch, q_heads, max_selected]` (int32, request-local positions, -1 padded) and `valid_lengths [batch, q_heads]` (int32); KV heads expand to query heads with `group = q_heads // kv_heads` and the divisibility is validated.
  - Positive Tests:
    - For a GQA model (`q_heads > kv_heads`), each query head returns selections consistent with its KV head's cluster assignments; output dtypes and shapes match the contract.
    - Padding positions equal -1 and `valid_lengths` equals the per-head count of real entries.
  - Negative Tests:
    - `q_heads % kv_heads != 0` raises `ValueError`.
    - The returned tensors are not float and not 2D.
- AC-7: No cross-request leakage and no stale-slot selection. The membership scan reads only `req_to_token[req, start_len:seq_len]`; a returned position `p` is kept only when its slot `s = req_to_token[req, p]` satisfies `token_valid[s]` AND `slot_epoch[s] == current_epoch[req]`.
  - Positive Tests:
    - In an interleaved two-request scenario, every position returned for a request lies in its own `[start_len, seq_len)` and maps through that request's own `req_to_token` entries.
  - Negative Tests:
    - A slot belonging to another request never appears in a request's selections.
    - A freed slot reused by a new request, but not yet reassigned in the new request's epoch, is never selected (its `slot_epoch` mismatch excludes it).
- AC-8: Empty-cluster handling is per `(request, kv_head)`: the effective probe count is `min(n_probe, occupied_cluster_count_for_request_head)`, and clusters containing none of the request's own tokens are excluded before selection.
  - Positive Tests:
    - A head whose request tokens occupy `k < n_probe` clusters probes exactly those `k` clusters.
  - Negative Tests:
    - An empty cluster is never chosen as a probed cluster.
    - No token from an unoccupied cluster appears in the output.
- AC-9: Deterministic bounded selection with a single final budget `top_k` and no recent-token retention. Clusters are probed in descending query·centroid score (ties broken by lower cluster id); the request's member positions are collected, including whole higher-scoring clusters first and, within the budget-boundary cluster, by ascending position; the per-head result is capped at `top_k`. `valid_lengths[b, h]` equals the actual number of selected (deduplicated) positions for that head. If the candidate region is empty, `sparse_mask[i]` is False, or the prompt is below `min_sparse_prompt_len`, the request returns empty per-head results so the runtime fallback supplies tokens.
  - Positive Tests:
    - When occupancy exceeds `top_k`, exactly `top_k` positions are returned, higher-scoring clusters first, deterministically.
    - A request with occupancy below `top_k` returns exactly its occupancy with matching `valid_lengths`.
  - Negative Tests:
    - The per-head selection count never exceeds `top_k`.
    - A sparse-disabled or below-threshold request never emits non-empty selections.
- AC-10: Integration through `SparseAlgorithmRuntime.select_token_positions` / `_headwise_pages_to_fixed_token_positions`: the 3D output is consumed, expanded at `page_size == 1` so each "page id" equals a request-local token position, then ownership-filtered (`start_lens <= token < seq_lens`), deduplicated (`torch.unique` sorted), and truncated/back-filled to `target_lens`, producing a `[batch, q_heads, target_len]` tensor compatible with the swap-in path.
  - Positive Tests:
    - End-to-end on a synthetic pool, `select_token_positions` returns a `[batch, q_heads, target_len]` tensor whose entries are valid request-local positions, with fallback back-fill applied when selections under-fill `target_len`.
  - Negative Tests:
    - Any returned position outside `[start_lens, seq_lens)` is dropped by the runtime ownership filter and never reaches swap-in (verified: it does not appear in the final positions).
    - Returning a 2D tensor does not silently route through the head-wise path (the head-wise contract requires 3D).

## Path Boundaries

Path boundaries define the acceptable range of implementation quality and choices.

### Upper Bound (Maximum Acceptable Scope)
A registered `"ivf_tokenwise"` token-only IVF algorithm that: loads configured per-layer tensor centroid artifacts with full schema validation; keys persistent assignments by allocator/device slot with `token_valid` plus a per-slot epoch ownership tag; performs request-scoped membership-scan retrieval with metric-consistent assignment and probing; expands KV heads to query heads correctly; applies deterministic bounded selection to a single `top_k` budget; integrates through the existing `SparseAlgorithmRuntime` head-wise path; is leak-free across interleaved multi-request execution; and is covered by unit and integration tests for AC-1 through AC-10.

### Lower Bound (Minimum Acceptable Scope)
The same registered algorithm honoring the same contract, demonstrating single-request and interleaved multi-request correctness at `page_size == 1` with tensor-artifact centroids, while deferring the inverted-list fast path, quality-aware token reranking, richer generation/versioning, and CUDA-graph/triton acceleration to Future Work.

### Allowed Choices
- Can use: PyTorch tensor ops; new `sparse_extra_config` keys (`centroid_path`, `nlist`, `n_probe`, `top_k`, `metric`); the existing `BaseSparseAlgorithmImpl` lifecycle and `RequestTrackers` state; the existing `SparseAlgorithmRuntime` post-processing.
- Cannot use: changes to `BaseSparseAlgorithmImpl` method signatures, attention kernels, the KV-cache allocator, or `algorithm_runtime` post-processing; a mandatory runtime `faiss` dependency; a hard-coded centroid filesystem path; a global mutable inverted list on the v1 correctness path.

> **Note on Deterministic Designs**: The draft is prescriptive about data-structure names and intent but explicitly raises open risks (token-id semantics, rebuild cost, faiss granularity, recent-token policy). Those open points were resolved with the user (see `## Pending User Decisions`); the path boundaries above reflect the resolved, narrowed design rather than the draft's literal inverted-list/faiss wording, which is preserved as Future Work.

## Feasibility Hints and Suggestions

> **Note**: This section is for reference and understanding only. These are conceptual suggestions, not prescriptive requirements.

### Conceptual Approach
Mirror `QuestHeadWiseAlgorithm` for the lifecycle scaffold, swapping page-bbox representations for token-IVF cluster assignments:

```
# init (page_size must be 1)
infer kv_heads, head_dim from token_to_kv_pool.get_key_buffer(start_layer)
for layer in [start_layer, end_layer):
    l1_cent[layer] = load_centroid_artifact(layer)            # [kv_heads, n_list, head_dim], validated
allocate per-layer: key_ids[slot, kv_head], token_valid[slot], slot_epoch[slot]   # global, slot-keyed
maintain current_epoch[req_pool_index]   # bumped when states.register observes a (re)registration

# construct/update (_compute_page_representations), new token range only
slots   = translate(req_to_token[req, new_range])
keys    = k_buffer[slots]                                     # [n, kv_heads, head_dim]
cluster = nearest_centroid(keys, l1_cent[layer], metric)     # argmin L2 (or normalized ip)
key_ids[slots] = cluster; token_valid[slots] = True; slot_epoch[slots] = current_epoch[req]

# retrieve_topk (request-scoped membership scan; no global inverted list)
for each request (skip if disabled / below min_sparse_prompt_len -> empty):
    pos    = arange(start_len, seq_len)                       # request-local
    slots  = req_to_token[req, pos]
    keep   = token_valid[slots] & (slot_epoch[slots] == current_epoch[req])
    cl     = key_ids[slots]                                   # cluster per (token, kv_head)
    scores = metric_score(query, l1_cent[layer])             # [q_heads, n_list]
    expand kv_heads -> q_heads via group = q_heads // kv_heads
    for each q_head:
        probe = topk_clusters(scores[q_head], min(n_probe, occupied(cl, q_head)))
        cand  = pos where keep and cl in probe, ordered cluster-score-desc then position-asc
        select first top_k -> selected_indices[b, q_head]; valid_lengths[b, q_head] = len
# runtime then ownership-filters, dedups, sorts, truncates to target_lens, back-fills
```

### Relevant References
- `python/sglang/srt/mem_cache/sparsity/algorithms/quest_headwise_algorithm.py` - sibling lifecycle/GQA-expansion/return-shape scaffold to mirror.
- `python/sglang/srt/mem_cache/sparsity/algorithms/base_algorithm.py` - `BaseSparseAlgorithmImpl` abstract methods, construct/update state gating (`repr_constructed`, `last_constructed_page`, `min_sparse_prompt_len`).
- `python/sglang/srt/mem_cache/sparsity/algorithms/cluster_headwise_demo.py` - source IVF mechanics (nearest-centroid assignment, query·centroid scoring) to port.
- `python/sglang/srt/mem_cache/sparsity/core/algorithm_runtime.py` - `_headwise_pages_to_fixed_token_positions` ownership-filter/dedup/sort/truncate/fallback (consumes `retrieve_topk` output at `page_size == 1`).
- `python/sglang/srt/mem_cache/sparsity/factory.py` - `_ALGORITHM_REGISTRY`, `_parse_sparse_config` (`sparse_extra_config` plumbing) for registration.
- `python/sglang/srt/layers/attention/sparseflashinfer_backend.py` - `_select_top_k_token_positions` / `_swap_in_layer_to_fixed_slots` downstream consumer requiring request-local positions in `[start_len, seq_len)`.
- `python/sglang/srt/mem_cache/sparsity/core/sparse_coordinator.py` - `RequestTrackers.register` (epoch source for `slot_epoch`).

## Dependencies and Sequence

### Milestones
1. Scaffold and configuration: register `"ivf_tokenwise"`, enforce `page_size == 1`, validate IVF config, and load/validate per-layer centroid artifacts.
   - Phase A: class scaffold + registry entry + config validation (task1).
   - Phase B: centroid tensor-artifact loader + schema validation (task2).
2. Representation construction: slot-keyed cluster assignment with metric consistency and incremental updates.
   - Step 1: pool initialization + `_compute_page_representations` assignment, `token_valid`, `slot_epoch` (task3).
   - Step 2: metric-consistent assignment/probing wiring (task3, depends on Phase B).
3. Retrieval and safety: membership-scan `retrieve_topk`, GQA expansion, bounded selection, anti-leakage/empty-cluster handling.
   - Step 1: `retrieve_topk` membership scan + GQA + bounded `top_k` selection (task4, depends on Milestone 2).
   - Step 2: epoch/ownership guard + empty-cluster/effective-probe handling (task5).
4. Integration and verification: runtime head-wise integration plus unit/integration tests and an independent correctness review.
   - Step 1: runtime integration test through `_headwise_pages_to_fixed_token_positions` (task6).
   - Step 2: unit tests for all ACs (task7) and Codex review of leakage/stale/empty-cluster correctness (task8).

Dependencies: Milestone 2 depends on Milestone 1; Milestone 3 depends on Milestone 2; Milestone 4 depends on Milestone 3.

## Task Breakdown

Each task must include exactly one routing tag:
- `coding`: implemented by Claude
- `analyze`: executed via Codex (`/humanize:ask-codex`)

| Task ID | Description | Target AC | Tag (`coding`/`analyze`) | Depends On |
|---------|-------------|-----------|----------------------------|------------|
| task1 | Scaffold `IVFTokenWiseAlgorithm`, register `"ivf_tokenwise"`, enforce `page_size == 1`, validate `nlist`/`n_probe`/`top_k` | AC-1, AC-2 | coding | - |
| task2 | Per-layer centroid tensor-artifact loader with schema validation; no faiss/no hard-coded path | AC-3 | coding | task1 |
| task3 | `_initialize_representation_pools` + `_compute_page_representations`: slot-keyed assignment, `token_valid`, `slot_epoch`, incremental updates, metric consistency | AC-4, AC-5 | coding | task2 |
| task4 | `retrieve_topk`: request-scoped membership scan, GQA expansion, deterministic bounded `top_k` selection, short/disabled empty handling | AC-6, AC-9 | coding | task3 |
| task5 | Anti-leakage epoch/ownership guard and per-(request,kv_head) empty-cluster / effective-probe handling | AC-7, AC-8 | coding | task4 |
| task6 | Integration through `SparseAlgorithmRuntime` head-wise path incl. ownership filter, dedup, sort, truncation, fallback | AC-10 | coding | task5 |
| task7 | Deterministic unit tests (synthetic pools/centroids, strictly-unequal distances) covering all ACs | AC-1, AC-2, AC-3, AC-4, AC-5, AC-6, AC-7, AC-8, AC-9, AC-10 | coding | task6 |
| task8 | Codex review of multi-request leakage, stale-slot reuse, and empty-cluster correctness | AC-7, AC-8 | analyze | task5 |

## Future Work / Out of Scope

Future, deferred, post-work, successor-loop, and out-of-scope items belong here, not under `## Acceptance Criteria`.

- FUT-1: Global IVF inverted-list fast path (`ivf_start` / `ivf_len` / `key_position_ids` / `cent_bin`) plus a `_get_token_ids_from_clusters` helper, as the draft originally prescribed.
  - Source DEC: DEC-1
  - Promotion trigger: profiling shows the request-scoped membership scan is a retrieval bottleneck at target context lengths.
- FUT-2: Offline `faiss` → tensor-artifact conversion tool (and/or optional runtime `faiss` loading behind a guarded import).
  - Source DEC: DEC-2
  - Promotion trigger: a workflow requires generating/refreshing centroids from faiss indexes inside the serving environment.
- FUT-3: Quality-aware final token reranking. The runtime truncates by ascending position, so when selections exceed `target_lens` the earliest tokens are kept rather than the highest-scoring; a token-level rerank would preserve quality.
  - Promotion trigger: accuracy evaluation shows positional truncation degrades retrieval quality.
- FUT-4: Richer generation/versioning beyond the per-slot epoch tag (e.g. for prefix sharing and chunked-prefill edge cases).
  - Promotion trigger: prefix-sharing or chunked-prefill scenarios expose epoch-tag insufficiency.
- FUT-5: CUDA-graph support and triton-kernel acceleration of assignment/retrieval.
  - Promotion trigger: the Python retrieval path becomes a measured latency bottleneck.
- FUT-6: Token-level centroid retraining pipeline (the draft notes page-mean-trained centroids may not match token-level keys).
  - Promotion trigger: retrieval recall is poor with page-mean centroids applied to token-level keys.
- FUT-7: Optional recent-token retention window.
  - Source DEC: DEC-4
  - Promotion trigger: decode quality measurably suffers from dropping the most-recent context.

## Claude-Codex Deliberation

### Agreements
- The core risk is conflating the global physical/allocator KV slot space with per-request request-local positions; persistent metadata must be slot-keyed and outputs must be request-local.
- At `page_size == 1` the `SparseAlgorithmRuntime` head-wise path already performs ownership filtering, deduplication, sorting, final truncation to `target_lens`, and fallback; the algorithm should not duplicate or conflict with these.
- A request-scoped membership scan is preferable to a global mutable inverted list for v1 correctness and is incremental by construction.
- Centroids should load from a tensor artifact; `faiss` is undeclared in SGLang and must not become a runtime dependency, and the demo's hard-coded path is unacceptable.
- A per-slot epoch ownership tag (compared against the request's current registration epoch) is the concrete stale-slot mechanism, replacing the underspecified "generation guard."
- `top_k` is the final token budget; cluster count is a separate `n_probe`; assignment and probing must use the same artifact-declared metric; ACs must be deterministic (strictly-unequal ties).

### Resolved Disagreements
- Runtime ownership filtering (AC-10): Codex (round 2) asserted "the runtime does not perform ownership filtering" and that AC-10 should expect out-of-range positions to raise. Claude disagreed based on first-hand reading of `algorithm_runtime._pages_to_fixed_token_positions`, which filters `start_lens <= token < seq_lens` in BOTH the 2D and 3D branches. Resolution: AC-10's negative test asserts out-of-range positions are dropped by the runtime filter (not raised). Rationale: direct code evidence overrides the generic prior.
- Candidate budget: Codex initially accepted a `candidate_budget >= top_k`; round 2 noted that, because the runtime truncates by ascending position, a budget above `top_k` lets the runtime discard the algorithm's ranking. Resolution: drop `candidate_budget`; use a single final budget `top_k`, with quality-aware rerank deferred to FUT-3.
- Recent-token policy: Codex flagged a contradiction between recent retention and short-request-empty behavior. Resolution: the user chose no recent-token retention (DEC-4); short/disabled requests return empty for runtime fallback, and the retention window is FUT-7.

### Convergence Status
- Final Status: `converged`
- Convergence rounds executed: 2 (plus the Codex first-pass analysis).

## Pending User Decisions

All decisions below were resolved with the user during planning; none remain `PENDING`.

- DEC-1: Retrieval mechanism — global IVF inverted list vs request-scoped membership scan.
  - Claude Position: request-scoped membership scan (leak-free by construction, incremental, no global mutable list).
  - Codex Position: agreed; persistent metadata slot-keyed, request-scoped candidate extraction, inverted list only if profiling proves it necessary.
  - Tradeoff Summary: the draft prescribes a global inverted list, but a shared multi-request pool makes that collide across requests and incur rebuild cost; membership scan trades a potential future speedup for v1 correctness and simplicity.
  - Decision Status: Resolved — membership scan (inverted-list fast path deferred to FUT-1).
- DEC-2: Centroid source — runtime `faiss.read_index` vs offline tensor artifact.
  - Claude Position: load from a configured tensor artifact; no runtime faiss.
  - Codex Position: agreed; remove faiss from v1 scope, accept a documented tensor-artifact schema.
  - Tradeoff Summary: faiss is undeclared in SGLang and the demo path is hard-coded; a tensor artifact removes a fragile runtime dependency at the cost of an offline conversion step.
  - Decision Status: Resolved — tensor artifact, no runtime faiss (faiss conversion deferred to FUT-2).
- DEC-3: `top_k` semantics — final selected-token budget with a separate `n_probe` vs `top_k` as a cluster count.
  - Claude Position: `top_k` is the final token budget; `n_probe` separately controls probed cluster count.
  - Codex Position: agreed; decouple cluster count from token count to match the framework's token-budget semantics.
  - Tradeoff Summary: aligning `top_k` with the runtime `target_lens` token budget keeps semantics consistent with Quest and the runtime.
  - Decision Status: Resolved — final token budget + separate `n_probe`.
- DEC-4: Recent-token policy — always retain `num_recent_tokens` vs no recent retention.
  - Claude Position: recommended always retaining a recent window (mirrors QuestHeadWise).
  - Codex Position: flagged the recent-vs-short-request contradiction; either policy acceptable if specified.
  - Tradeoff Summary: a recent window protects the latest context but adds budget/edge-case complexity; the user prioritized a simpler pure-IVF selection for this loop.
  - Decision Status: Resolved — no recent-token retention (optional window deferred to FUT-7).

## Implementation Notes

### Code Style Requirements
- Implementation code and comments must NOT contain plan-specific terminology such as "AC-", "Milestone", "Step", "Phase", or similar workflow markers.
- These terms are for plan documentation only, not for the resulting codebase.
- Use descriptive, domain-appropriate naming in code instead (e.g. `slot_epoch`, `cluster_ids`, `probe_count`).
- Despite the inherited method name `_compute_page_representations`, the implementation builds token-level IVF representations; add a short code comment noting this name-vs-semantics distinction (the method signature must not change).

--- Original Design Draft Start ---

# 将 token-level IVF Index 改造成 QuestHeadWiseAlgorithm 接口形式

## Goal

将现有独立的 `Index` token-level IVF 聚类检索逻辑(python/sglang/srt/mem_cache/sparsity/algorithms/cluster_headwise_demo.py)，改造成与 `QuestHeadWiseAlgorithm`(python/sglang/srt/mem_cache/sparsity/algorithms/quest_headwise_algorithm.py) 类似的 `BaseSparseAlgorithmImpl`(python/sglang/srt/mem_cache/sparsity/algorithms/base_algorithm.py) 接口形式，使其可以在 SGLang sparse attention 框架中按 layer / request / head 返回候选 token ids。

## Current State

当前 `Index` 是一个独立索引类，主要流程是：

1. 初始化时从 FAISS index 中读取每个 KV head 的 centroid：

```python
self.l1_cent  # [n_kv_heads, n_list, head_dim]
```

2. `add(key)` 时对每个 token 的 key 做最近 centroid 分配：

```python
self.key_ids  # [n_kv_heads, total_tokens]
```

其中：

```python
key_ids[h, t] = token t 在 KV head h 上属于哪个 cluster
```

3. 通过 `_build_ivf_lists()` 构造 cluster 到 token 的倒排结构：

```python
self.key_position_ids  # [n_kv_heads, total_tokens]
self.ivf_start         # [n_kv_heads, n_list]
self.ivf_len           # [n_kv_heads, n_list]
```

4. query 时先取 top-k clusters：

```python
get_topk_clusters(query, topk)
```

5. 再根据 top-k clusters 返回其中所有 token ids：

```python
get_token_ids_from_clusters(topk_clusters)
```

当前问题是：
该类没有接入 `BaseSparseAlgorithmImpl` 的生命周期，也没有使用 `req_to_token_pool` / `token_to_kv_pool` / `forward_batch` 等 serving 框架中的 request/token 映射。

## Desired Behavior

改造后新增一个类似下面的类：

```python
class IVFTokenWiseAlgorithm(BaseSparseAlgorithmImpl):
    ...
```

它应当具备和 `QuestHeadWiseAlgorithm` 类似的接口：

```python
_initialize_representation_pools(...)
_compute_page_representations(...)
retrieve_topk(...)
```

但语义改为 token-level IVF：

1. 初始化阶段按 layer 加载 FAISS centroids。
2. 表示构建阶段从 `k_buffer` 中读取 token-level key。
3. 每个 token 分配到最近 centroid。
4. 为每个 layer 构建 token-level IVF 倒排表。
5. query 阶段先选 top-k clusters，再返回这些 clusters 中的 token ids。
6. 返回值格式对齐 sparse attention 框架：

```python
selected_indices  # [batch, q_heads, max_selected]
valid_lengths     # [batch, q_heads]
```

其中 `selected_indices` 存的是 logical token ids，而不是 page ids。

## Scope

本次修改包含以下模块。

### 1. 新增 algorithm class

新增：

```python
IVFTokenWiseAlgorithm(BaseSparseAlgorithmImpl)
```

职责是替代独立 `Index`，统一接入 sparse framework。

### 2. 初始化 per-layer 存储结构

将原来的单 layer 成员：

```python
self.l1_cent
self.key_ids
self.key_position_ids
self.ivf_start
self.ivf_len
self.cent_bin
```

改成按 layer 存储：

```python
self.l1_cent[layer_id]
self.key_ids[layer_id]
self.key_position_ids[layer_id]
self.ivf_start[layer_id]
self.ivf_len[layer_id]
self.cent_bin[layer_id]
self.token_valid[layer_id]
```

推荐形状：

```python
self.l1_cent[layer_id]          # [kv_heads, n_list, head_dim]
self.key_ids[layer_id]          # [total_tokens, kv_heads]
self.key_position_ids[layer_id] # [kv_heads, total_tokens]
self.ivf_start[layer_id]        # [kv_heads, n_list]
self.ivf_len[layer_id]          # [kv_heads, n_list]
self.cent_bin[layer_id]         # [kv_heads, n_list]
self.token_valid[layer_id]      # [total_tokens]
```

### 3. 改造 `_initialize_representation_pools`

对应 `QuestHeadWiseAlgorithm._initialize_representation_pools()`。

需要完成：

1. 从 `token_to_kv_pool.get_key_buffer(start_layer)` 推断：

```python
head_num
head_dim
```

2. 为每个 layer 加载 FAISS centroids：

```python
self.l1_cent[layer_id] = ...
```

3. 初始化 token-level metadata tensor：

```python
self.key_ids[layer_id]
self.token_valid[layer_id]
self.key_position_ids[layer_id]
self.ivf_start[layer_id]
self.ivf_len[layer_id]
self.cent_bin[layer_id]
```

### 4. 改造 `_compute_page_representations`

虽然接口名仍然叫 `_compute_page_representations`，但内部语义应改成 token-level representation update。

它应该：

1. 根据 `reqs`、`seq_lens`、`start_page`、`end_page` 找到需要更新的 token 范围。
2. 通过 `req_to_token_pool.req_to_token` 得到 logical token。
3. 通过 `token_to_kv_pool` 映射到 physical token。
4. 从 `k_buffer` 读取 key：

```python
keys = k_buffer[phys_tok]  # [num_tokens, kv_heads, head_dim]
```

5. 对每个 token、每个 KV head 分配最近 centroid：

```python
cluster_id = argmin(cdist(key, l1_cent))
```

6. 写入：

```python
self.key_ids[layer_id][logical_token] = cluster_id
self.token_valid[layer_id][logical_token] = True
```

7. 重建或增量更新 IVF 倒排结构。

### 5. 新增 cluster 到 token 的 retrieval helper

保留代码1中的核心能力：

```python
_get_token_ids_from_clusters(...)
```

输入：

```python
topk_clusters  # [batch, kv_heads, group, topk]
```

输出：

```python
token_ids   # padded token ids
token_lens  # valid length
```

但是在新框架中最终需要 reshape / expand 成：

```python
selected_indices  # [batch, q_heads, max_selected]
valid_lengths     # [batch, q_heads]
```

### 6. 改造 `retrieve_topk`

`retrieve_topk` 是最终对外接口。

它应该：

1. 读取：

```python
queries
layer_id
req_pool_indices
sparse_mask
forward_batch.seq_lens
forward_batch.sparse_start_lens
```

2. 对每个 request 计算 candidate token range：

```python
[start_len, seq_len)
```

3. 对 query 计算 top-k clusters：

```python
topk_clusters = query · centroid
```

4. 从 IVF 倒排表取出这些 clusters 内的 token ids。
5. 过滤掉不属于当前 request candidate range 的 token。
6. 按 query head 返回 token ids。
7. 返回：

```python
selected_indices, valid_lengths
```

## Out of Scope

本次不做以下事情：

1. 不修改 attention kernel。
2. 不修改 KV cache allocator。
3. 不重新设计 sparse attention 的 top-k 策略。
4. 不实现 page-level Quest bounding-box scoring。
5. 不保证与原 Quest page selection 结果一致。
6. 不在本次处理 FAISS index 的重新训练流程。
7. 不把 token-level IVF 强行转成 page-level 输出，除非下游 kernel 仍然只接受 page ids。

## Constraints

### 1. 不破坏 BaseSparseAlgorithmImpl 接口

新的类必须保留框架调用入口：

```python
_initialize_representation_pools(...)
_compute_page_representations(...)
retrieve_topk(...)
```

即使内部已经不是 page-level，也不要改外部调用签名。

### 2. 返回格式必须兼容下游

`retrieve_topk` 必须返回：

```python
selected_indices: torch.Tensor
valid_lengths: torch.Tensor
```

推荐 dtype：

```python
selected_indices.dtype == torch.int32
valid_lengths.dtype == torch.int32
```

### 3. GQA head mapping 不能错

KV head 和 Q head 的关系必须保持：

```python
group = q_heads // kv_heads
```

每个 KV head 的 IVF 结果要扩展到对应的 query heads。

### 4. token ownership 不能混

不同 request 的 token 不能互相泄漏。

从 IVF cluster 取出的 token ids 必须再用当前 request 的 token range 过滤：

```python
start_len <= token_id < seq_len
```

如果 token id 是 physical token，还需要映射回 logical token；如果返回 logical token，则必须保证下游接受 logical token。

### 5. recent token 策略需要明确

如果现有框架依赖 `num_recent_pages`，token-level IVF 需要定义对应策略，例如：

```python
num_recent_tokens = self.config.top_k_recent
```

或者临时将 recent 逻辑关闭。

不能继续直接使用：

```python
num_recent_pages
```

否则语义会错。

## Acceptance Criteria

完成后应满足：

1. 新增 `IVFTokenWiseAlgorithm`，继承 `BaseSparseAlgorithmImpl`。
2. 可以按 layer 初始化 FAISS centroid。
3. 可以从 `k_buffer` 中读取 token-level key 并完成聚类分配。
4. 每个 token 的 cluster id 可查询：

```python
self.key_ids[layer_id]
```

5. 每个 cluster 内的 token ids 可查询：

```python
self.key_position_ids[layer_id]
self.ivf_start[layer_id]
self.ivf_len[layer_id]
```

6. `retrieve_topk(...)` 能返回：

```python
selected_indices  # [batch, q_heads, max_selected]
valid_lengths     # [batch, q_heads]
```

7. `selected_indices` 中不包含其他 request 的 token。
8. 空 cluster 不会被选中。
9. sparse disabled 时返回空结果。
10. 对 GQA 模型，Q head 和 KV head 的映射正确。

## Notes / Risks

### 1. token id 类型最容易混淆

需要明确 `selected_indices` 返回的是：

* logical token id
* physical token id
* 还是 request-local token position

这三者不能混用。

建议优先返回 request-local logical token position，除非下游 kernel 明确需要 physical token id。

### 2. `_compute_page_representations` 名字和语义不一致

为了兼容框架，函数名可以不改，但内部实际做的是 token-level representation。

建议在注释里明确：

```python
# Despite the method name, this implementation builds token-level IVF reps.
```

### 3. IVF 倒排表重建成本

每次更新 token 后全量 `_build_ivf_lists()` 简单但可能贵。

第一版可以先全量重建，保证正确性；后续再做增量维护。

### 4. FAISS centroid 训练粒度要匹配

如果 FAISS index 原来是基于 page mean 训练的，现在直接用于 token-level key，分布可能不匹配。

最好重新训练 token-level centroid。

### 5. top-k cluster 不等于 top-k token

IVF 返回的是 cluster 内所有 token，数量可能远大于 `config.top_k`。

如果下游要求固定 top-k token，需要额外做 token-level rerank。

本次默认行为是：

```text
top-k clusters -> all tokens inside selected clusters -> 根据hisparse config的topk的数量，进行对all tokens inside selected clusters进行截断
```

### 6. ordering 需要稳定

返回 token ids 前建议排序：

```python
selected = selected.sort(dim=-1).values
```

这样可以保持 causal / position order，避免 attention kernel 侧出现顺序假设问题。

### 7. lifecycle 要和 KV cache 对齐

当 request 结束、KV cache slot 被复用时，对应 token 的 `token_valid` 和 IVF metadata 必须被清理或覆盖。

否则旧 request token 可能污染新 request 检索结果。

--- Original Design Draft End ---

---

## BitLesson Selection (REQUIRED FOR EACH TASK)

Before executing each task or sub-task, you MUST:

1. Read @/home/liangyue/project/mlsys/InferSys/sglang/.humanize/bitlesson.md
2. Run `bitlesson-selector` for each task/sub-task to select relevant lesson IDs
3. Follow the selected lesson IDs (or `NONE`) during implementation

Include a `## BitLesson Delta` section in your summary with:
- Action: none|add|update
- Lesson ID(s): NONE or comma-separated IDs
- Notes: what changed and why (required if action is add or update)

Reference: @/home/liangyue/project/mlsys/InferSys/sglang/.humanize/bitlesson.md

---

## Goal Tracker Rules

Throughout your work, you MUST maintain the Goal Tracker:

1. **Before starting a round**: Re-anchor on the original plan and current round contract
2. **Before starting a task**: Mark the relevant mainline task as "in_progress" in Active Tasks
   - Confirm Tag/Owner routing is correct before execution
3. **Active Tasks** are MAINLINE tasks only - side issues do not belong there
4. **Blocking Side Issues** are reserved for issues that truly stop mainline progress
5. **Queued Side Issues** are non-blocking and must not take over the round
6. **After completing a mainline task**: Move it to "Completed and Verified" with evidence (but mark as "pending verification")
7. **If you discover the plan has errors**:
   - Do NOT silently change direction
   - Add entry to "Plan Evolution Log" with justification
   - Explain how the change still serves the Ultimate Goal
8. **If you need to defer a task**:
   - Move it to "Explicitly Deferred" section
   - Provide strong justification
   - Explain impact on Acceptance Criteria
9. **If you discover new issues**:
   - Add to "Blocking Side Issues" only if mainline progress is blocked
   - Otherwise add to "Queued Side Issues" or keep them as `[queued]` tasks/backlog

---

Note: You MUST NOT try to exit `start-rlcr-loop` loop by lying or edit loop state file or try to execute `cancel-rlcr-loop`

After completing the work, please:
0. If you have access to the `code-simplifier` agent, use it to review and optimize the code you just wrote
1. Finalize @/home/liangyue/project/mlsys/InferSys/sglang/.humanize/rlcr/2026-06-22_06-43-57/goal-tracker.md (this is Round 0, so you are initializing it - see "Goal Tracker Setup" above)
2. Write your round contract into @/home/liangyue/project/mlsys/InferSys/sglang/.humanize/rlcr/2026-06-22_06-43-57/round-0-contract.md
3. Commit your changes with a descriptive commit message
4. Write your work summary into @/home/liangyue/project/mlsys/InferSys/sglang/.humanize/rlcr/2026-06-22_06-43-57/round-0-summary.md
