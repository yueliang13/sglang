# Ask Codex Input

## Question

Second reasonability round. The user RESOLVED the open decisions: DEC-1 = Option B (compute predicted next-layer query from the residual hidden activation times the next layer's q_proj weight, i.e. true projection, NOT reuse of current q); DEC-2 = any-slot/content-addressed skip (a real selected token is resident if it sits in ANY of that kv-head's fixed top-k slots, and FlashInfer kv_indices are rebuilt from real residency); DEC-3 = packed headwise mode only (non-packed already raises NotImplementedError).

Given B is chosen, validate THIS revised AC set for the SGLang HiSparse speculative-prefetch RLCR loop. Repo facts: forward_decode (sparseflashinfer_backend.py) currently only receives the projected current-layer q; hidden states + next-layer input_layernorm/q_proj/RoPE live in model code (models/*.py) and qkv_proj runs before RadixAttention. Per-layer device pools k_buffer[layer_id] make next-layer prefetch non-clobbering. CUDA graph unsupported (eager). Heavy logger.error debug currently in the hot path.

Revised ACs:
- AC-1: MHAHiSparseCoordinator tracks resident tokens per (layer, req, kv_head, slot); reset on admit/direct-admit/finish/abort/realloc.
- AC-2: Verify swap-in does any-slot content-addressed skip; ALL real selected tokens resident before attention; kv_indices rebuilt to match real residency.
- AC-3: Predicted next-layer query via B: a plumbing/registration mechanism exposes per layer the input hidden activation + next-layer input_layernorm + q_proj weight (+RoPE) so the prefetch path computes predicted_q(L+1) and scores it via quest_headwise_score against L+1 page reps to get predicted top-k. Layer 0 not prefetched-into; last layer issues no successor prefetch.
- AC-4: Async prefetch on a separate CUDA stream during layer L compute loads predicted top-k into L+1 device buffer; best-effort; skipped on no-sparse-reqs / sparse_mask false / empty candidates; does not break existing decode flow or fixed-size-K buffer allocation.
- AC-5: Output parity: prefetch-on outputs == no-prefetch baseline within tolerance (both --disable-cuda-graph); verify authoritative.
- AC-6: Async safety + stale protection: prefetch/verify ordered by events; resident marked only AFTER copy-completion event; req/slot ownership (generation) validated before marking resident; finish/abort wait for pending prefetch; verify still correct if prefetch is skipped/incomplete/stale/errored.
- AC-7: Hot-path debug logging gated/removed; lightweight counters (hit rate, skipped H2D items/bytes, overlap) emitted; deterministic reduction in H2D copy COUNT on hits (count-based assertion, not wall-clock).

Assess specifically: (1) For B, which hidden activation is correct to use as the L+1-query proxy (layer L's input residual normalized by L+1's input_layernorm) and is RoPE needed for page scoring? (2) TP weight sharding correctness when accessing next-layer q_proj. (3) Any AC that is actually deferred/untestable. (4) AC/Task coverage feasibility. (5) Remaining race/correctness holes specific to B. Note: human review already done; decisions are resolved, so no PENDING needed.

Return EXACTLY:
AGREE:
DISAGREE:
REQUIRED_CHANGES:
OPTIONAL_IMPROVEMENTS:
UNRESOLVED:

## Configuration

- Model: gpt-5.5
- Effort: high
- Timeout: 3600s
- Timestamp: 2026-06-29_12-53-15
- Tool: codex
