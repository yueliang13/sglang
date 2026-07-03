AGREE:
Plan is mostly reasonable. The added `seq_lens` and `sparse_lens` are necessary, and the fallback boundary is appropriate for a first fused small-path implementation.

DISAGREE:
AC-2 tie coverage is not well-defined. If scores tie at the top-k boundary, `torch.topk(sorted=False)` may choose a different valid set than the fused kernel, so strict set-equality to reference can be unstable unless tie-breaking is specified.

REQUIRED_CHANGES:
- Add a `## Future Work / Out of Scope` section and move large-P radix/streaming path, swap-in fusion, swap-in format changes, metadata changes, and attention math changes into `FUT-*` items.
- Add a Task table. Every task must target at least one current `AC-*`, and every `AC-*` must be covered by at least one task. No task may target `FUT-*`, `DEC-*`, `-`, or empty.
- Clarify AC-3 as “supported fused path uses one fused call”; fallback paths may still call the old 3-stage path.
- Fix AC-2 tie semantics: either implement deterministic tie-breaking matching the reference, or define the oracle as “any valid top-k set by score” for boundary ties.
- Resolve AC-6 before approval: either make launch-count/profile a hard current-loop AC with exact measurement method, or move it to `FUT-*` with only a current-loop handoff AC.
- Resolve numeric caps before approval: state whether `candidate_pages<=256`, `topk_pages<=128`, `head_dim=128` are current hard support limits.

OPTIONAL_IMPROVEMENTS:
- Split AC-2 into correctness cases and masking cases for easier test mapping.
- Add one explicit negative test for each fallback condition.

UNRESOLVED:
- Exact tie-breaking policy.
- Whether AC-6 is a hard completion gate.
- Whether support caps are contractual current-loop limits or provisional implementation choices.
