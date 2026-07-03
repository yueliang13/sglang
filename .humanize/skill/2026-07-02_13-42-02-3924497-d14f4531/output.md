CORE_RISKS:
- Positional equality with current reference is likely too strict. `torch.topk(sorted=False)` does not promise stable ordering, so equivalence should be set-equality of selected pages/tokens per `(batch, q_head)` unless downstream depends on order.
- Tie-breaking is underspecified. Equal Quest scores can select different valid pages across CUDA implementations; tests need either deterministic tie policy or tolerate any valid top-k set.
- `candidate_page_lens < topk_pages` is dangerous: `torch.topk` currently operates over full `candidate_pages` with invalid pages scored `-inf`, so it may still return padded indices. The fused kernel must reproduce the resulting `-1` token masking semantics.
- Padding correctness is central. Output must be `-1` for invalid page offsets, token offsets beyond `sparse_lens`, and tokens `>= seq_lens`.
- CUDA graph safety must be explicit: no allocation, no shape-dependent temporary tensors, no host sync, fixed launch config compatible with captured decode.
- BF16/FP16 numerical drift may change top-k near ties. “Match reference numerically” should define tolerance on scores separately from top-k acceptance.

MISSING_REQUIREMENTS:
- The proposed signature lacks `seq_lens` and `target_lens/sparse_lens`, both required to exactly reproduce `headwise_pages_to_tokens`.
- Need define input/output strides and contiguity requirements for `q`, `metadata_data`, lens tensors, and `out_token_positions`.
- Need specify whether `candidate_start_pages` is request-local page offset and whether output tokens are request-local absolute token positions, matching current swap-in expectations.
- Need define supported dtypes and accumulation type: likely accumulate in FP32 for both FP16/BF16 to match current kernel behavior.
- Need explicit behavior when `candidate_pages > 256`, `topk_pages > limit`, or `head_dim != 128`: fallback to existing path, not silent wrong output.
- Need pybind exposure and Python dispatch plan, including feature gating and fallback.

TECHNICAL_GAPS:
- One block per `(batch, q_head)` changes parallelism versus current `(page, q_head, batch)` score kernel. For large batch/head counts it may be fine, but for small batches it may underutilize SMs.
- Top-k inside one block needs a clear algorithm. For `candidate_pages <= 256`, full score array in registers/shared memory plus partial selection is reasonable, but shared-memory size and occupancy should be checked.
- GQA mapping must exactly preserve:
  `kv_head_idx = q_head_idx / (q_head_num / kv_head_num)`.
- Metadata indexing must exactly match `[B, page_num, 2, 1, kv_head, head_dim]`, including strides if not contiguous.
- Build note is important: adding `csrc/*.cu` via GLOB requires fresh CMake configure; otherwise CI/local incremental builds may miss the kernel.
- Tests should compare against the existing Python path, not a rewritten reference.

ALTERNATIVE_DIRECTIONS:
- First implement fused score + top-k page selection, then reuse existing `headwise_pages_to_tokens`. This reduces risk and isolates top-k equivalence before token expansion.
- Or implement fused top-k + token expansion only after existing `estimate_attn_score_fixed`, removing `torch.topk` and TileLang launch while preserving score kernel correctness.
- Keep the full fused kernel behind a runtime flag and fallback guard until correctness and graph capture are proven.
- Use deterministic page ordering as an optional mode for tests, but production can use set-equivalent unordered output if swap-in does not require order.

QUESTIONS_FOR_USER:
- Does `_swap_in_layer_to_fixed_slots` require token order, or only the set of token positions?
- Is `sparse_lens` available at the fused-call site, and should it be passed into the CUDA op?
- Should invalid selected pages produce `-1` tokens exactly as `headwise_pages_to_tokens`, even when top-k includes padded `-inf` pages?
- Is the first target correctness-only, or must the first version already beat the existing three-stage path?

CANDIDATE_CRITERIA:
- Exact output shape and dtype: `[B, q_head, topk_pages * page_size]`, `int32`.
- For non-tie cases, selected page sets match the reference per `(batch, q_head)`.
- For tie cases, selected pages are valid top-k members under a documented tie policy.
- All invalid/padded token positions are `-1` exactly matching reference semantics.
- BF16/FP16 score comparison uses FP32 accumulation and tolerates small dtype-level differences.
- CUDA graph capture works with preallocated `out_token_positions` and no dynamic allocation.
- Unsupported shapes/dtypes fall back to the current path.
- Unit tests cover GQA, short candidate lengths, partial last pages, padded pages, ties, BF16/FP16, and randomized comparison against the existing path.
