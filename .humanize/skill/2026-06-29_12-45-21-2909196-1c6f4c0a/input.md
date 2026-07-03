# Ask Codex Input

## Question

You are doing a reasonability review of an RLCR implementation plan for an SGLang HiSparse feature. The candidate plan is below. You previously gave a first-pass analysis that recommended Option A (reuse current-layer q against next-layer page reps), per-(layer,req,kv_head,slot) resident tracking, best-effort prefetch with authoritative verify, and FlashInfer kv_indices consistency. The candidate plan adopts those.

RLCR plan contract:
- AC-* items are the CURRENT loop's completion gates. Deferred/future/out-of-scope work must be FUT-* under Future Work, optionally with a current-loop handoff AC whose tests are fully verifiable now without doing the future work.
- Inspect each AC for deferral semantics: if an AC's real work happens outside this loop and it is not a valid handoff AC, that is a REQUIRED_CHANGE.
- AC/Task bidirectional coverage: every AC covered by >=1 task; every task targets >=1 current-scope AC.

Review the candidate plan for reasonability and completeness. Focus on: missing ACs, ACs that are untestable or actually deferred, whether AC-4 baseline-parity is verifiable without CUDA graph and with the heavy logger.error debug currently in the code, whether DEC-1/DEC-2/DEC-3 are correctly left as user decisions or should be resolved, and any correctness/race hole not yet covered. Note: human review of decisions is required (not auto-start), so PENDING decisions are acceptable.

Return EXACTLY these sections:
AGREE:
DISAGREE:
REQUIRED_CHANGES:
OPTIONAL_IMPROVEMENTS:
UNRESOLVED:

--- CANDIDATE PLAN ---
# Candidate Plan v1 — HiSparse layer-wise speculative prefetch of Top-K KV

## Goal
Reduce TPOT in HiSparse head-wise Quest decode by speculatively prefetching the NEXT layer's top-k KV during the CURRENT layer's compute (exploiting cross-layer activation similarity), and by making the verify-time swap-in skip KV that is already resident. Correctness is unchanged: each layer's real top-k is always made resident before its attention.

## Key verified repo facts
- `forward_decode` (sparseflashinfer_backend.py) only sees projected current-layer `q`; no hidden activation, no next-layer Wq.
- Top-k via QuestHeadWiseAlgorithm.retrieve_topk (quest_headwise_score against page_k_min/max[layer_id]).
- Swap-in via load_headwise_cache_to_device_buffer_mha: unconditional H2D, no skip, no LRU.
- Device KV pool k_buffer[layer_id]/v_buffer[layer_id] is per-layer memory; physical slot ids (req_to_device_buffer) shared/time-reused per layer. Each slot stores a different token per kv-head.
- Packed "optimal" headwise mode is the only supported FlashInfer layout (non-packed raises NotImplementedError). FlashInfer kv_indices built from head-0 fixed slots in call_begin_forward.
- CUDA graph unsupported for this decode path (eager only) → async streams feasible.

## Acceptance Criteria (current-scope gates)
- AC-1: MHAHiSparseCoordinator tracks resident tokens per (layer, req, kv_head, slot), reset across admit/direct-admit/finish/abort/realloc.
- AC-2: Verify swap-in skips H2D copy for already-resident selected tokens; ALL real selected tokens resident before attention; FlashInfer kv_indices remain consistent.
- AC-3: Speculative prefetch runs asynchronously on a separate stream during layer L compute, predicting L+1 top-k (query-source per DEC-1) and loading into L+1 device buffer; best-effort; first layer not prefetched-into, last layer issues no successor prefetch; skipped when no sparse reqs / sparse_mask false / empty candidates.
- AC-4: With prefetch enabled, decode outputs match the no-prefetch baseline within numerical tolerance (verify path is authoritative).
- AC-5: Async safety: prefetch/verify ordered by events (no WAR/RAW races on per-layer buffer + tracking); request finish/abort waits for pending prefetch; runs with --disable-cuda-graph.
- AC-6: Observability: log per-step hit rate, skipped H2D bytes, prefetch/compute overlap, TPOT vs unconditional swap-in.

## Path boundaries
- Upper: A-strategy predicted query (reuse current q vs next-layer page reps), set-based any-slot skip, async double/per-layer prefetch, full observability, validated against baseline.
- Lower: A-strategy predicted query, same-slot skip, async prefetch on one extra stream, correctness parity, basic hit-rate logging.
- Fixed by draft: packed headwise mode only; do not break existing sparse flashinfer decode flow; do not break fixed-size-K buffer allocation.

## Pending decisions
- DEC-1: Predicted-query source: (A) reuse current-layer q against L+1 page reps [recommended, matches Scope, no model changes] vs (B) activation×next-Wq plumbing [matches Goal wording, invasive, model-code]. B deferred as FUT-1.
- DEC-2: Skip granularity: same-slot vs any-slot/content-addressed within top-k region (draft "复用预取正确的序号" implies any-slot; higher hit rate, more complex, must keep kv_indices consistent).
- DEC-3: Restrict initial scope to packed headwise mode (headwise_packed_optimal=True)? [recommended yes]

## Future / out of scope
- FUT-1: Option B (hidden-state + next-layer Wq) predicted query. Source DEC: DEC-1.
- FUT-2: Non-packed/MLA/dsv4 swap-in skip + prefetch.
- FUT-3: CUDA graph support for prefetch.

## Configuration

- Model: gpt-5.5
- Effort: high
- Timeout: 3600s
- Timestamp: 2026-06-29_12-45-21
- Tool: codex
