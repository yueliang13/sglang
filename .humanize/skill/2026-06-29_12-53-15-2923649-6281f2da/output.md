AGREE:
Mostly agree. AC-1/2/4/6/7 are directionally correct, and B makes AC-3 the right place to add model-layer plumbing.

DISAGREE:
AC-3 must be tightened: the B query is a proxy, not the exact L+1 query if launched during layer L compute. Use the unnormalized residual stream entering layer L, then apply L+1 `input_layernorm`, L+1 local q projection, and L+1 RoPE. Do not use layer L’s already-normalized attention input.

REQUIRED_CHANGES:
- Say explicitly: `predicted_q(L+1) = RoPE_{L+1}(q_proj_{L+1}(input_layernorm_{L+1}(residual_stream_proxy)))`.
- RoPE is required for Quest page scoring because cached/page K reps are in post-RoPE key space for RoPE models.
- Do not access raw `q_proj.weight` generically. Use a registered per-layer callable/module path that respects fused `qkv_proj`, quantization, bias, LoRA, and TP-local sharding; split out the local q shard.
- TP: score only local TP q heads against local TP kv-head page reps. No all-gather should be needed for packed headwise local attention.
- AC-5 should define the authoritative baseline as verify-time real selected top-k plus rebuilt `kv_indices`; prefetch prediction quality must not affect output parity.
- AC-6 should include lifetime/stream safety for the proxy hidden tensor and predicted q tensor: event-order before side-stream use and keep tensors alive/`record_stream`.

OPTIONAL_IMPROVEMENTS:
- Scope AC-3 initially to registered supported model blocks, not all `models/*.py`.
- Add counters separating predicted-prefetch hits, verify-time misses, stale drops, and skipped content-addressed copies.

UNRESOLVED:
None.
