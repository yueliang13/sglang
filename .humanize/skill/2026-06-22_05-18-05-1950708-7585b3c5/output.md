AGREE:
Index domains, centroid validation, untouched-slot test, effective probe, runtime integration coverage, and deterministic tie-breaking are addressed.

DISAGREE:
v2 does not resolve all round-1 REQUIRED_CHANGES.

REQUIRED_CHANGES:
- Convert DEC-1..4 into final commitments; remove “Decisions to confirm.”
- Add generation/ownership metadata or explicit invalidation on slot reuse. `token_valid` alone cannot distinguish stale data from a previous owner.
- AC-6/7 must verify each returned `p` through current `req_to_token[req,p]` against validity, assignment metadata, and generation.
- Fix AC-9 budgeting. `candidate_budget>=top_k` permits runtime truncation that destroys ranking. Define one final budget—preferably `top_k`—and keep recent tokens within it.
- Define `valid_length` as the actual deduplicated union size after probing, recent retention, and budgeting.
- Use metric-specific probing: negative L2 distance for L2, normalized dot product for IP—not unconditional `query·centroid`.
- Add validation for `n_probe=0`, nonpositive budgets/top_k, and `num_recent_tokens <= final_budget`.
- Correct AC-10: runtime accepts 2D output and does not perform ownership filtering. Test required 3D output directly and separately test out-of-range rejection.

OPTIONAL_IMPROVEMENTS:
Remove `candidate_budget` entirely if it is intended to equal `top_k`.

UNRESOLVED:
Design commitments, stale-slot safety, ownership verification, final-budget/ranking semantics, recent-token union semantics, metric-specific probing, and AC-10’s incorrect runtime claims.
