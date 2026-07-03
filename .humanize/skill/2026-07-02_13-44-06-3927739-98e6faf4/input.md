# Ask Codex Input

## Question

You are performing a REASONABILITY REVIEW of a candidate implementation plan (RLCR loop). Enforce the RLCR plan contract below.

# RLCR PLAN CONTRACT
- `AC-*` items are current-loop completion gates. Any deferred/future/out-of-scope/successor-loop goal must be a `FUT-*` under `## Future Work / Out of Scope`, optionally with a current-loop Handoff AC.
- Inspect each AC for deferral semantics. If an AC's real work happens OUTSIDE this loop, put it under REQUIRED_CHANGES (not OPTIONAL). Marker terms (TODO/TBD/deferred/future/follow-up/next phase/v2/...) are review hints, not automatic blockers; do not block current-scope domain wording just for containing a marker.
- Handoff AC Pattern: a current-loop AC may cover only the handoff state/artifact/documentation; it may reference FUT-*, but its positive+negative tests must be fully verifiable in THIS loop without completing the future work.
- AC/Task bidirectional coverage: every AC-* is targeted by >=1 Task row; every Task row targets >=1 current-scope AC-*; no task target may be empty, `-`, FUT-*, or DEC-*.

# CONTEXT (established facts, verified in repo)
- Reference top-k path in sparseflashinfer_backend.py `_select_top_k_token_positions_fused_quest_headwise`: estimate_attn_score_fixed -> torch.topk(sorted=False) -> (+candidate_start_pages) -> headwise_pages_to_tokens -> top_k_result [B,QH,token_k], token_k=topk_pages*page_size.
- Downstream `prepare_headwise_tokens` collects the UNION (set) of selected tokens per (batch,kv_head); token ORDER does NOT matter. So equivalence = set-equality of valid token positions per (batch,q_head); -1 padding count must match.
- Score kernel (estimate.cu): score(page)=sum_d q[d]*(q[d]>=0?k_max:k_min), FP32 accumulate; metadata_data [B,P,2,1,KVH,D] idx0=k_max idx1=k_min; kv_head_idx=q_head_idx/(QH/KVH); pages>=candidate_page_lens -> -inf.
- headwise_pages_to_tokens masks: t>=sparse_lens(target_lens) -> -1; page_offset(=t//page_size)>=candidate_page_lens -> -1; token=page*page_size+t%page_size; token>=seq_lens -> -1.
- Build: Quest/quest/ops/CMakeLists.txt `file(GLOB csrc/*.cu)` auto-includes a new .cu BUT needs a fresh cmake configure (GLOB not re-evaluated on incremental ninja). -DBSK_TORCH_CHECK on. pybind in bsk_ops.cu.

# CANDIDATE PLAN v1
Goal: Add fused CUDA op `quest._kernels.quest_headwise_select_tokens` producing top_k_result [B,q_head,token_k] int32 directly; replace estimate_attn_score_fixed + torch.topk + headwise_pages_to_tokens in the decode path.

Augmented signature (adds seq_lens+sparse_lens vs draft, required to reproduce masking):
  quest_headwise_select_tokens(q[B,QH,D], metadata_data[B,P,2,1,KVH,D], candidate_page_lens[B]i32, candidate_start_pages[B]i32, seq_lens[B], sparse_lens[B], out_token_positions[B,QH,token_k]i32, page_size:int, topk_pages:int)

Internal: 1 block per (batch,q_head): compute per-page score (FP32 acc, GQA map), block-level top-k of topk_pages page indices into candidate array, page=idx+start_page, expand each selected page into page_size tokens with the three masks above.

Scope: new csrc/quest_headwise_select.cu; decl in bsk_ops.h; m.def in bsk_ops.cu; wire python call in sparseflashinfer_backend.py; new test test_quest_headwise_select_tokens.py. Preallocated sliced output buffer (CUDA-graph safe, no dynamic alloc). Fallback to existing 3-stage path when unsupported (candidate_pages>256 OR topk_pages>128 OR head_dim!=128 OR dtype not in {bf16,fp16}).

Path boundaries: first version small-path only (candidate_pages<=256, topk_pages<=64/128, head_dim=128). Out of scope: large-P radix/streaming path, fusing swap-in copy, changing swap-in format / metadata semantics / attention math.

Draft acceptance intent: (1) new op exists; (2) decode path is single fused call; (3) no longer calls the 3 old ops; (4) output equals reference (set-equality, dtype tolerance); (5) swap-in unchanged consumes it; (6) top_k_ms is single fused kernel; (7) profile shows >=2 fewer kernel launches.

Candidate ACs (draft):
- AC-1 new op registered & importable.
- AC-2 fused output set-equals reference per (batch,q_head) incl. masking, across GQA/short-candidate/partial-last-page/padded/tie/bf16/fp16 cases.
- AC-3 decode path uses single fused call; 3 old ops removed from that path.
- AC-4 unsupported shape/dtype falls back to old path (no silent wrong output).
- AC-5 CUDA-graph capture works with preallocated sliced out buffer, no dynamic alloc.
- AC-6 profile: >=2 fewer kernel launches vs baseline; top_k stage is one kernel.

Proposed decisions to surface to user (DEC): tie-breaking policy accepted as set-equality; whether AC-6 launch-count is hard requirement; whether numeric threshold constants (256/128/head_dim=128) are hard caps or first-version-only.

# YOUR TASK
Review reasonability. Respond STRICTLY with these headers:
AGREE:
DISAGREE:
REQUIRED_CHANGES:
OPTIONAL_IMPROVEMENTS:
UNRESOLVED:

## Configuration

- Model: gpt-5.5
- Effort: high
- Timeout: 900s
- Timestamp: 2026-07-02_13-44-06
- Tool: codex
