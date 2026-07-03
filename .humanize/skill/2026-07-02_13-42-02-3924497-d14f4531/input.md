# Ask Codex Input

## Question

You are performing a FIRST-PASS planning critique of a design draft for the SGLang inference runtime.

# Repository Context
- Repo: SGLang (LLM inference runtime), branch `sparsekvswap`. Active work on HiSparse / Quest sparse-attention KV swap.
- The decode sparse-attention path lives in `python/sglang/srt/layers/attention/sparseflashinfer_backend.py`, method `forward_decode` -> `_select_top_k_token_positions_fused_quest_headwise`.
- Current top-k path is multi-stage:
  1. `quest_kernels.estimate_attn_score_fixed(q_view, scores, batch_metadata, candidate_page_lens)` computes head-wise Quest page scores. scores: [B, q_head, candidate_pages].
  2. `torch.topk(scores, k=topk_pages, dim=-1, sorted=False).indices` -> then `+ candidate_start_pages` to get request-local page numbers.
  3. `headwise_pages_to_tokens(...)` (a TileLang kernel) expands selected pages into token positions -> `top_k_result: [B, q_head, token_k]` where token_k = topk_pages*page_size.
  4. `_swap_in_layer_to_fixed_slots(..., top_k_result=...)` consumes it.

# Key existing CUDA kernel (the score computation to fuse), from Quest/quest/ops/csrc/estimate.cu:
- `estimate_attn_score_fixed_kernel<T>`: grid=(page_num, q_head, batch), 256 threads. For page_idx < candidate_page_lens[batch]:
    kv_head_idx = q_head_idx / (q_head_num/kv_head_num)
    metadata_data layout: [B, page_num, 2, 1, kv_head, head_dim]; index 0 = k_max, index 1 = k_min.
    acc += q_val * (q_val >= 0 ? k_max : k_min), reduced over head_dim, block reduction.
    pages >= candidate_page_lens[batch] score = -INFINITY.
- Build: `Quest/quest/ops/CMakeLists.txt` uses `file(GLOB PYTORCH_SOURCES "csrc/*.cu")` so a NEW csrc/*.cu is auto-globbed but requires a fresh cmake configure (GLOB is not re-evaluated on incremental ninja build). `-DBSK_TORCH_CHECK` is defined (CHECK_INPUT/CHECK_DIM macros active). pybind in `csrc/bsk_ops.cu` via `m.def(...)`.

# headwise_pages_to_tokens semantics (reference to reproduce), per token index t in [0, token_k):
  page_offset = t // page_size; token_offset = t % page_size
  output = -1 if t >= target_lens[b] (target_lens = sparse_lens)
  output = -1 if page_offset >= valid_page_lens[b] (valid_page_lens = candidate_page_lens)
  token = selected_pages[b, qh, page_offset] * page_size + token_offset
  output = token if token < seq_lens[b] else -1
  selected_pages[b,qh,po] = topk_index + candidate_start_pages[b]  (request-local page number)

# The Draft (proposed change)
Add a single fused CUDA kernel `quest._kernels.quest_headwise_select_tokens(q, metadata_data, candidate_page_lens, candidate_start_pages, out_token_positions, page_size, topk_pages)` that internally does: (1) head-wise Quest score, (2) top-k page selection, (3) page->token expansion, writing `out_token_positions: [B, q_head, token_k] int32` directly usable by `_swap_in_layer_to_fixed_slots` with NO score tensor, NO torch.topk, NO headwise_pages_to_tokens. First version: small path only (candidate_pages<=256, topk_pages<=64/128, head_dim=128). One CUDA block per (batch, q_head). BF16/FP16. Must match reference numerically (with dtype tolerance). Reduce >=2 kernel launches. Do not change swap-in input format, metadata construction, or attention math. Out of scope: large-P radix path, fusing swap-in copy.

# Your task
Critique assumptions, identify missing requirements, and propose stronger plan directions. Pay special attention to:
- Correctness/equivalence definition: torch.topk(sorted=False) ordering vs kernel ordering; tie-breaking with equal scores; whether "match reference" should be SET-equality of token positions per (batch,q_head) rather than positional equality.
- Masking/padding edge cases (candidate_page_lens < topk_pages; token >= seq_lens; padding pages).
- CUDA-graph safety (no dynamic allocation), preallocated sliced output buffer.
- BF16 accumulation/tolerance.
- GQA mapping correctness.
- Build/CMake GLOB re-configure requirement.
- Testability against the existing reference path.

Respond STRICTLY in this format with these exact section headers:
CORE_RISKS:
MISSING_REQUIREMENTS:
TECHNICAL_GAPS:
ALTERNATIVE_DIRECTIONS:
QUESTIONS_FOR_USER:
CANDIDATE_CRITERIA:

## Configuration

- Model: gpt-5.5
- Effort: high
- Timeout: 900s
- Timestamp: 2026-07-02_13-42-02
- Tool: codex
