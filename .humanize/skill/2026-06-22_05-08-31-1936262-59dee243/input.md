# Ask Codex Input

## Question

You are a senior ML systems reviewer doing a FIRST-PASS planning critique of a design draft before an implementation plan is written. Be rigorous and skeptical. Do not write code. Output ONLY the structured format requested at the end.

# Repository context

This is SGLang (an LLM serving framework). The relevant subsystem is the HiSparse sparse-attention framework under `python/sglang/srt/mem_cache/sparsity/`:

- `algorithms/base_algorithm.py`: `BaseSparseAlgorithm` (abstract) and `BaseSparseAlgorithmImpl`. Subclasses implement `_initialize_representation_pools(start_layer, end_layer, total_num_pages)`, `_compute_page_representations(layer_id, reqs, seq_lens, start_page, end_page, k_buffer)`, `_retrieve_page_scores(...)`, and may override `retrieve_topk(queries, layer_id, req_pool_indices, sparse_mask, **kwargs)`. The base docstring states "Token-wise sparsity is treated as page-wise with page_size=1." `BaseSparseAlgorithmImpl.__init__` reads `num_recent_pages` and `sparsity_ratio` from `config.sparse_extra_config`, and `page_size` from `config.page_size`. Representation pools are GLOBAL, sized `total_num_pages` derived from `token_to_kv_pool.sparse_representation_num_tokens` (the whole KV pool, shared across all requests).
- `algorithms/quest_headwise_algorithm.py`: `QuestHeadWiseAlgorithm` — the sibling to mimic. Stores per-layer global `page_k_min/page_k_max/page_valid` keyed by PHYSICAL page index. `_compute_page_representations` maps request-local pages -> logical tokens via `req_to_token_pool.req_to_token`, then logical->physical via `token_to_kv_pool.translate_loc_from_full_to_hisparse_device` (if present), reads `k_buffer[phys_tok]`, computes page min/max. `retrieve_topk` returns `selected_indices [batch, q_heads, max_selected]` (REQUEST-LOCAL page indices, int32, padded with -1) and `valid_lengths [batch, q_heads]` (int32). It expands KV heads to Q heads via `group = q_heads // kv_heads` and `repeat_interleave`. It reserves `num_recent_pages` recent pages and tops up the rest from scored history.
- `core/algorithm_runtime.py`: `SparseAlgorithmRuntime.select_token_positions` calls `retrieve_topk`, then `_pages_to_fixed_token_positions`. If the returned tensor is 3D it dispatches to `_headwise_pages_to_fixed_token_positions`, which converts each "page" id to tokens via `pages * page_size + page_offsets`, then FILTERS by `start_lens <= token < seq_lens`, dedups (`torch.unique` sorted), and truncates/back-fills to `target_lens[batch]`. KEY CONSEQUENCE: with `page_size == 1`, a returned "page id" equals a request-local token position, and ownership-filtering + dedup + sort + truncation-to-top_k + fallback are all done by the runtime, NOT by the algorithm.
- `layers/attention/sparseflashinfer_backend.py`: `_select_top_k_token_positions` calls `select_token_positions(..., target_lens=sparse_lens, ...)`. The resulting per-(batch,head) REQUEST-LOCAL token positions feed `_swap_in_layer_to_fixed_slots`, which per KV-head unions the q-head group, requires `0 <= token < seq_lens[batch]`, and indexes `coordinator.req_to_host_pool[req_idx, selected_tokens]`. So the contract downstream is REQUEST-LOCAL logical token positions in `[start_len, seq_len)`.
- `factory.py`: `_ALGORITHM_REGISTRY` maps an algorithm name string (from `hisparse_config` JSON `"algorithm"`) to a constructor. `top_k` and other known keys are popped; everything else lands in `sparse_extra_config`. Adding a new algorithm = add a registry entry + import.

Additional confirmed facts:
- `algorithms/cluster_headwise_demo.py` is a NON-FUNCTIONAL snippet: it has NO imports and references `faiss`, `torch`, and an HF `LlamaConfig` (NOT the framework `SparseConfig`). It uses `config.nlist`, `config.sparse_ratio`, `config.model_name`, `config.hidden_size`, `config.num_attention_heads`, `config.num_key_value_heads`, and reads centroids from a hard-coded path `/home/liangyue/project/spare-attention/index/pg19/{model_name}/IVF{nlist}/key_{layer}_{head}.index`. Its `Index` is single-layer, single-request (asserts batch==1), and rebuilds the full IVF inverted list on every `add()`.
- `faiss` is NOT a declared dependency of SGLang and is imported nowhere else in `python/sglang`.
- The demo's inverted lists (`key_position_ids`, `ivf_start`, `ivf_len`) and `key_ids` use token ids in `0..total_tokens`, which only equal request-local positions because batch==1.

# The raw design draft (authoritative human input; treat as prescriptive)

The draft proposes a new class `IVFTokenWiseAlgorithm(BaseSparseAlgorithmImpl)` that ports the demo's token-level IVF retrieval into the framework, implementing `_initialize_representation_pools` / `_compute_page_representations` / `retrieve_topk` with token-level IVF semantics. Per-layer storage: `l1_cent[layer] [kv_heads,n_list,head_dim]`, `key_ids[layer] [total_tokens,kv_heads]`, `key_position_ids[layer] [kv_heads,total_tokens]`, `ivf_start[layer] [kv_heads,n_list]`, `ivf_len[layer] [kv_heads,n_list]`, `cent_bin[layer] [kv_heads,n_list]`, `token_valid[layer] [total_tokens]`. Flow: load FAISS centroids per layer at init; in `_compute_page_representations` find token range from reqs/seq_lens, map req_to_token logical -> token_to_kv_pool physical, read `k_buffer[phys]`, assign each token+kv_head to nearest centroid (argmin cdist), write `key_ids`/`token_valid`, rebuild (v1 full) IVF lists; `retrieve_topk` computes top-k clusters (query·centroid), gathers all token ids in those clusters via `_get_token_ids_from_clusters`, filters to current request range `start_len <= token < seq_len`, expands kv->q heads, returns `selected_indices [batch, q_heads, max_selected]` (logical token ids, int32) and `valid_lengths [batch, q_heads]` (int32). Constraints: do not change `BaseSparseAlgorithmImpl` signatures; GQA group = q_heads//kv_heads must be correct; no cross-request token leakage; define a `num_recent_tokens` strategy instead of `num_recent_pages`; empty clusters not selected; sparse-disabled returns empty; sort results for causal order; top-k clusters yield ALL tokens in them (possibly >> top_k) then truncate to hisparse config top_k. Out of scope: changing attention kernels, KV allocator, top-k strategy redesign, page-level Quest bbox scoring, FAISS retraining, forcing token->page conversion unless downstream requires page ids. Notes/risks called out by the author: token-id-type confusion (logical vs physical vs request-local — author recommends request-local logical position); `_compute_page_representations` name vs token-level semantics mismatch; full IVF rebuild cost; FAISS centroid training-granularity mismatch (page-mean vs token-level); top-k cluster != top-k token; ordering stability; lifecycle cleanup of `token_valid`/IVF metadata on KV slot reuse.

# Your task

Critique the assumptions, find missing requirements/edge cases, identify feasibility/architecture gaps, and propose stronger directions. Pay special attention to: (a) global representation pool keyed by physical token vs the draft's per-layer `[total_tokens]` arrays and whether the inverted-list approach even fits a shared multi-request pool; (b) whether the runtime already does ownership filtering + dedup + sort + top_k truncation when page_size==1, making large parts of the draft's `retrieve_topk` redundant or even conflicting; (c) request-local vs physical token id semantics end-to-end; (d) faiss being an undeclared dependency and a hard-coded centroid path; (e) lifecycle/cleanup when KV slots are reused; (f) cost of full IVF rebuild per decode step at every layer.

Output ONLY in this exact structure:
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
- Timestamp: 2026-06-22_05-08-31
- Tool: codex
