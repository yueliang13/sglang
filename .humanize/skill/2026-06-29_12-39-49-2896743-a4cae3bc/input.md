# Ask Codex Input

## Question

You are a planning reviewer for an SGLang fork. Critique the design draft below and return a structured analysis. You may inspect the repo (cwd is the sglang repo root's python/sglang/srt). Be concrete and grounded in the actual code.

# Repository context (verified by me)

This is an SGLang fork implementing "HiSparse" sparse-KV decode with head-wise Quest. Verified facts:

- Decode path: `layers/attention/sparseflashinfer_backend.py` -> `SparseFlashInferAttnBackend.forward_decode`. It receives the ALREADY-PROJECTED current-layer query tensor `q` (shape ~[tokens, q_head_num, head_dim]), `k`, `v`, the `layer` (RadixAttention) and `forward_batch`. It does NOT receive the residual-stream hidden activation, and it has NO access to the next layer's q_proj weight (Wq). Those live in the model module (`models/`) inside qkv_proj. The backend runs one layer at a time.
- Top-k selection: `forward_decode` calls `_select_top_k_token_positions` -> `SparseAlgorithmRuntime.select_token_positions` (in `mem_cache/sparsity/core/algorithm_runtime.py`) -> `QuestHeadWiseAlgorithm.retrieve_topk` (in `mem_cache/sparsity/algorithms/quest_headwise_algorithm.py`). `retrieve_topk` calls `quest_headwise_score(queries, page_k_min[layer_id], page_k_max[layer_id], candidate_pages, candidate_page_lens)` then torch.topk -> per-head selected logical pages. Page representations (page_k_min/page_k_max) are precomputed per layer; this is the `_retrieve_page_scores`-style scoring the draft refers to.
- Swap-in: `forward_decode` calls `_swap_in_layer_to_fixed_slots` -> JIT kernel `load_headwise_cache_to_device_buffer_mha` (in `jit_kernel/hisparse.py`). This kernel UNCONDITIONALLY copies the selected per-head K/V from the host pool into "plan-stable fixed device slots" (`sparse_fixed_device_locs`). Its docstring says it "does not update LRU state". There is currently NO skip of already-resident KV.
- Device buffer scheme: `managers/hisparse_coordinator.py`, classes `HiSparseCoordinator` and `MHAHiSparseCoordinator`. Fixed device slots come from `coordinator.req_to_device_buffer[req_pool_indices, :top_k]` (packed "optimal" layout), expanded across kv heads. The device KV pool `mem_pool_device.k_buffer[layer_id]` / `v_buffer[layer_id]` is PER-LAYER memory, but the physical slot indices (`req_to_device_buffer`) are shared across layers and time-reused per layer just before that layer's attention. Each physical slot's per-kv-head sub-row independently holds that head's selected token (so a slot stores a different token per head).
- There ALREADY exist (but only wired into the OLD non-headwise `swap_in_selected_pages` MLA/dsv4 path, NOT the headwise MHA kernel) per-layer tracking tensors in the coordinator: `req_device_buffer_tokens[layer, req, slot]`, `req_device_buffer_token_locs[layer, req, slot]`, and `lru_slots[layer, req, slot]`. The OLD python reference `MHAHiSparseCoordinator.swap_in_selected_pages` already implements LRU hit/miss skip logic, but it lacks a kv-head dimension and is not used by the headwise kernel path.
- CUDA graph is explicitly UNSUPPORTED for this decode path (`init_forward_metadata_capture_cuda_graph` raises RuntimeError for decode; must run with --disable-cuda-graph). So we are in eager mode; separate CUDA streams for async prefetch are feasible.
- The FlashInfer decode wrapper consumes ONE request-level KV page table (kv_indices built in `call_begin_forward` from head-0's fixed slots in packed/optimal mode). Non-packed per-head physical slots raise NotImplementedError.

# The design draft (translated summary; full Chinese draft is authoritative)

Goal: In HiSparse decode, the top-k KV set needed for a layer can only be known after that layer's query is produced, which serializes top-k-selection + swap-in before attention and inflates TPOT. Proposal: exploit cross-layer activation similarity to SPECULATIVELY PREFETCH next layer's top-k KV. While layer L computes, asynchronously launch a kernel that (1) predicts layer L+1's query from layer L's activation times layer L+1's Wq, (2) scores it against layer L+1's Quest page representations (_retrieve_page_scores) to get predicted top-k page/token indices, (3) issues swap-in of those into layer L+1's device buffer. Then when layer L+1 actually runs, compute the REAL query, REAL top-k, and swap-in again — but the swap-in kernel can SKIP KV already correctly resident (from the speculative prefetch), reducing swap-in volume and hiding swap-in latency behind compute. First layer has no predecessor (no prefetch into it); last layer needs no prefetch for a successor. The current-layer "speculative verification" is just the normal execution path.

Current state per draft: quest _retrieve_page_scores done; swap-in kernel done. NOT done: swap-in skip of already-resident KV; speculative prefetch; speculative verification.

Scope per draft:
1. Add a data structure in MHAHiSparseCoordinator recording, per gpu-buffer token slot, which KV-head's token currently occupies it.
2. Using that structure, add skip-already-resident capability to the swap-in kernel.
3. Implement async in `sparseflashinfer_backend.py` forward_decode.

Constraints per draft: must not break the existing sparse flashinfer decode flow; must not break the fixed-size-K GPU buffer allocation scheme.

# Your task

Critically review the draft against the verified repo facts. In particular assess:
- The central feasibility gap: forward_decode has neither the hidden activation nor the next layer's Wq. How should the predicted next-layer query be obtained? Options: (A) approximate by reusing the current layer's query q directly against L+1's page reps (no Wq, no hidden-state plumbing); (B) plumb hidden states + next-layer q_proj weights into the coordinator/backend (invasive, touches model code). Which is the better current-scope choice and what are the tradeoffs/risks?
- Whether per-layer device pools (k_buffer[layer_id]) make next-layer prefetch safe from clobbering the current layer, and whether the skip/resident-tracking must be per (req, kv_head, slot).
- Correctness of speculate-then-verify: the verify swap-in must still guarantee the EXACT real top-k is resident before attention (mispredicted tokens loaded, wrongly-prefetched tokens irrelevant). The benefit is only fewer H2D copies on hits.
- Async mechanism risks: separate CUDA stream + events, write-after-read / read-after-write hazards on the per-layer device buffer and on the resident-tracking tensors, host-pool availability of speculatively chosen tokens, batch/sparse_mask edge cases, request lifecycle (admit/finish) resetting the new tracking structure.
- Whether the skip logic must also keep FlashInfer's kv_indices consistent with where each selected token physically resides.

Return EXACTLY these sections:
CORE_RISKS:
MISSING_REQUIREMENTS:
TECHNICAL_GAPS:
ALTERNATIVE_DIRECTIONS:
QUESTIONS_FOR_USER:
CANDIDATE_CRITERIA:

## Configuration

- Model: gpt-5.5
- Effort: high
- Timeout: 3600s
- Timestamp: 2026-06-29_12-39-49
- Tool: codex
