# BitLesson Knowledge Base

This file is project-specific. Keep entries precise and reusable for future rounds.

## Entry Template (Strict)

Use this exact field order for every entry:

```markdown
## Lesson: <unique-id>
Lesson ID: <BL-YYYYMMDD-short-name>
Scope: <component/subsystem/files>
Problem Description: <specific failure mode with trigger conditions>
Root Cause: <direct technical cause>
Solution: <exact fix that resolved the problem>
Constraints: <limits, assumptions, non-goals>
Validation Evidence: <tests/commands/logs/PR evidence>
Source Rounds: <round numbers where problem appeared and was solved>
```

## Entries

## Lesson: quest-headwise-cand-len-exceeds-page-num
Lesson ID: BL-20260703-cand-len-vs-page-num
Scope: Quest/quest/ops/csrc/quest_headwise_select.cu; python/sglang/srt/mem_cache/sparsity/algorithms/quest_headwise_algorithm.py
Problem Description: A fused decode kernel that loops candidate pages as `p < candidate_page_lens[b]` reads shared/global memory out of bounds. In the live runtime, `cached_candidate_page_lens` is set to the FULL candidate length (`end - start`) and only on the branch where `candidate_len > topk_pages`, while the Quest metadata cache stores only `topk_pages` page slots. So `candidate_page_lens > metadata_data.size(1)` is the common runtime case, not an edge case. Unit tests that build inputs with `cand_len <= page_num` never catch it.
Root Cause: The producer (`_cache_candidate_pages`) stores the untruncated candidate length in `cached_candidate_page_lens`, but the metadata producer (`_cache_quest_metadata`) truncates to `min(candidate_len, topk_pages)` pages. The consumer must clamp to the metadata page count.
Solution: In the kernel derive `eff_cand = min(candidate_page_lens[b], page_num)` and use it for all scoring and top-k selection loops (real pages are `p < eff_cand`; `target = min(topk_pages, eff_cand)`). Keep the original `candidate_page_lens` only for the reference page-offset mask in the expansion. This exactly mirrors the reference score kernel, whose grid is `page_num` and which marks `page_idx < candidate_page_lens` real. Verified with `compute-sanitizer memcheck` (0 errors) on `cand_len > page_num`.
Constraints: Assumes the metadata cache always holds the first `topk_pages` candidate pages (pages `[start, start+topk_pages)`), which is how `_cache_quest_metadata` fills it.
Validation Evidence: test_equivalence_cand_len_exceeds_page_num (bf16/fp16 x page_size/topk); compute-sanitizer memcheck ERROR SUMMARY: 0 errors.
Source Rounds: 0

## Lesson: block-topk-integer-sort-key
Lesson ID: BL-20260703-block-topk-int-key
Scope: Quest/quest/ops/csrc/quest_headwise_select.cu
Problem Description: A block-level top-k by float-threshold bisection can (a) produce a NaN midpoint or a too-wide tie band when scores contain +/-inf (fp16 score overflow reaches +inf), causing an underfilled selection buffer or dropping a strictly-higher finite page, and (b) never converge exactly on tied boundary values.
Root Cause: Float bisection midpoints are inexact and `(finite+inf)/2 == inf` never narrows the interval; "score == threshold" cannot be tested exactly against an interpolated float.
Solution: Map each score to a monotonic uint32 sort key (`b = float_as_uint(f); key = (b & 0x80000000) ? ~b : (b | 0x80000000)`), which orders all finite values and +/-inf without NaN. Bisect on the integer key to find the largest `tau` with `count(key >= tau) >= target`, then select all `key > tau` (guaranteed < target) and fill the rest from `key == tau` (exact tie handling). Guard every write with `pos < target` so the selection buffer never overflows.
Constraints: Page scores must contain no NaN (they don't: q,k are finite bf16/fp16). Selection buffer sized `topk_pages`.
Validation Evidence: test_equivalence_genuine_topk (P up to 1024, topk up to 256, bf16/fp16); tie-tolerant set-equality vs live torch.topk reference.
Source Rounds: 0

## Lesson: residency-tracking-must-match-actual-copy
Lesson ID: BL-20260705-residency-track-after-copy
Scope: python/sglang/jit_kernel/csrc/hisparse.cuh (residency_swap_in_kernel)
Problem Description: A residency-aware swap-in kernel that copies missing (token -> slot) pairs in one phase and then unconditionally writes the resident-tracking tensor for every miss in a later phase can mark a slot "resident" over K/V that was never written. The copy loop can early-`continue` on guard failures (`tok >= seq_len`, `host_loc < 0`, `device_loc < 0`), but the tracking phase still records the token for that slot -> a later decode step treats stale/garbage KV as a valid resident hit.
Root Cause: The tracking update and the copy have independent control flow; a skipped copy does not suppress the corresponding tracking write, breaking the "resident only after K/V written" invariant.
Solution: Record a per-miss "was actually written" flag in shared memory (reuse a scratch array; lane 0 sets it to 1 only after `transfer_item_warp` succeeds). In the tracking phase write `resident[slot] = written ? token : -1`, so a skipped slot becomes empty and is never reported resident. Keep the `__threadfence(); __syncthreads();` between copy and tracking so the K/V stores are globally visible first.
Constraints: Valid runtime inputs never trigger the guards (upstream validates host/device locs and `missing_count`), so this is a correctness-hardening fix, not a hot-path behavior change. Set-equality still holds for valid inputs.
Validation Evidence: test_skipped_copy_not_marked_resident (invalid token >= seq_len leaves slot -1, valid tokens resident); full suite 14 passed; compute-sanitizer memcheck/racecheck 0 errors on the cached build. Codex review issue #4.
Source Rounds: 0

## Lesson: page-residency-full-page-write-gate
Lesson ID: BL-20260705-page-full-write-gate
Scope: python/sglang/jit_kernel/csrc/hisparse.cuh (residency_swap_in_pages_kernel)
Problem Description: In a page-level residency kernel where one warp copies all page_size token slots of a miss page and then a separate phase marks the page resident, gating the tracking write on a "wrote_any" boolean (at least one offset copied) is too weak: a partially-copied page (some offsets guarded out by token>=seq_len or host_loc<0) would be marked resident over an incompletely written page, violating "resident only after ALL page_size K/V slots are written" and breaking page-set-equality (a partially-loaded page should NOT be published).
Root Cause: "wrote_any" conflates "some data written" with "whole page complete"; the invariant requires whole-page completion before publishing residency.
Solution: Count the offsets actually written (`wrote_count`) and publish residency only when `wrote_count == page_size` (the whole page). Keep the block barrier (`__syncthreads()` so all warps' pages finish) + `__threadfence()` (global visibility) before the tracking-store phase; a partial or fully-skipped page stays -1 (never resident). Under the all-pages-full precondition wrote_count always equals page_size, so behavior is unchanged on the happy path while the invariant is now strict.
Constraints: Assumes one warp owns one whole page (all its offsets). Precondition: active_len page-aligned (fail-fast elsewhere). Mirrors the token-kernel lesson [[BL-20260705-residency-track-after-copy]].
Validation Evidence: test_residency_swap_in_pages.py test_skipped_copy_not_marked_resident (page 100 fully out-of-range -> stays -1) + full suite 16 passed; compute-sanitizer memcheck/racecheck 0 errors/0 hazards. Codex review issues #1/#3.
Source Rounds: 0

## Lesson: fused-union-cap-at-active-not-capacity
Lesson ID: BL-20260706-fused-union-cap-active
Scope: python/sglang/jit_kernel/csrc/hisparse.cuh (fused_page_residency_swap_in_kernel)
Problem Description: A fused kernel that builds an in-block deduped `selected_pages` list and then pairs misses with a compacted `evict_slots` list can read `s_evict[i]` out of bounds if the number of selected (unique) pages exceeds the active window (`count > active`). The set-diff then produces more misses than there are evictable slots (`ne = active - kept`), so `s_evict[i]` for `i >= ne` reads uninitialized shared memory and copies to a wrong/garbage slot. This only triggers if the all-pages-full precondition (`unique == active_page_len`) is violated — an out-of-scope overflow case — but capping the union at the array capacity (PAGE_K) instead of `active` leaves the door open.
Root Cause: The union dedup was capped at `PAGE_K` (buffer capacity) rather than `active` (the attended window), allowing `count > active` and thus `num_miss > |evict slots|`.
Solution: Cap the union at `active`: `if (!found && count < active) s_sel[count++] = page;`. Under the precondition this is a no-op (`unique == active`); if the precondition is ever violated it makes truncation a deterministic first-seen cut and guarantees `num_miss = count - kept <= active - kept = ne`, so `s_evict` is never read out of bounds. Correctness for the in-scope case is unchanged.
Constraints: Assumes one block per (batch, kv_head); `active <= PAGE_K`. The real overflow semantics are still out of scope (guarded upstream by the page-alignment fail-fast); this is purely an OOB-hardening.
Validation Evidence: Codex review OOB caveat; 27 tests pass (11 fused + 16 two-stage regression) after the change; earlier memcheck/racecheck clean. Differential parity vs the two-stage oracle holds.
Source Rounds: 0

## Lesson: hoisted-per-step-int32-length-lifecycle
Lesson ID: BL-20260704-hoisted-length-lifecycle
Scope: python/sglang/srt/layers/attention/sparseflashinfer_backend.py
Problem Description: When per-layer `.to(int32)` casts are hoisted to once-per-decode-step persistent buffers to save launches, the hoisted buffer can be silently STALE if it is refreshed in a narrower code path than the one that consumes it. Here the int32 length views are refreshed only in the `spec_info is None` decode-metadata branch (alongside `sparse_decode_lens`), but `forward_decode` calls the fused top-k path unconditionally, so a `spec_info is not None` decode at the same batch size could reuse a prior step's lengths.
Root Cause: The hoisted derived state (int32 views) must share the EXACT lifecycle of the source state it is derived from; consuming it on a path where the source is not refreshed reuses stale values. Different-batch-size cases are caught by the op's `size(0) == B` guard, but same-batch-size stale reuse is silent.
Solution: Refresh the int32 views at the exact site where `sparse_decode_lens`/`sparse_prefill_lens` are set (identical cadence), and add a cheap host-only guard in the consumer that raises if the views are `None` or their `shape[0] != batch_size` — converting silent-stale/unbuilt into a clear error without a device sync. Full support for the unrefreshed (spec_info) path is a pre-existing assumption shared with `sparse_decode_lens`, not introduced here.
Constraints: The guard cannot catch same-batch-size staleness on a path that never refreshes the source; that path is unsupported by the surrounding HiSparse decode today.
Validation Evidence: backend syntax check; Codex review flagged the lifecycle risk and the guard addresses None/size cases; CUDA-graph capture test replays correctly with in-place input updates.
Source Rounds: 0 (wrap loop)
