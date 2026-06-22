AGREE:
- No AC improperly defers real work; inverted-list optimization is correctly under FUT-1.
- AC/Task bidirectional coverage is formally complete.
- Membership scan, offline centroid artifacts, separate `n_probe`, and correctness-first v1 are safer choices.

DISAGREE:
- AC-8 contradicts runtime behavior: runtime sorts token positions before truncation, so ranked candidates above `target_lens` lose ranking and become lowest-position selection.
- AC-4’s negative test is wrong: previously written untouched slots should remain valid, not become `false`.
- AC-6’s range check does not prove request ownership; different requests share the same local-position range.
- “Generation guard” is unspecified and cannot be validated independently. A request-index/position tag alone fails when both are reused.
- “Nearest centroid” is ambiguous: assignment uses distance while retrieval uses dot product. Metric and normalization must match artifact training.
- AC-7 must define empty clusters per request and KV head, not globally.
- Optional Faiss support is unnecessary v1 scope expansion; offline tensor artifacts alone are safer.
- DEC-5’s recent-token policy conflicts with AC-7’s short-request-empty behavior and is absent from concrete AC semantics.

REQUIRED_CHANGES:
- Resolve DEC-1 through DEC-5 before implementation. DEC-1 through DEC-4 are already assumed by the design and should not remain open.
- Specify exact index domains: metadata indexed by the full allocator slot from `req_to_token`; key reads may require translation to the HiSparse device slot.
- Add an AC defining the stale-slot mechanism, lifecycle source, behavior under request-pool/physical-slot reuse, and chunked prefill. Test stale reuse independently from cross-request leakage.
- Rewrite AC-6 to verify selected positions map through the current request’s `req_to_token` entries and have matching current ownership/generation metadata.
- Rewrite AC-8 with a deterministic candidate policy. Define `valid_length=min(matching_occupancy,candidate_budget)` and how candidates are chosen when occupancy exceeds the budget. Do not claim runtime preserves ranking.
- Add validation ACs for `nlist > 0`, `1 <= n_probe <= nlist`, positive candidate budget, recent-token constraints, and candidate-budget relationship to the runtime target.
- Expand AC-3 to validate floating/finite centroid dtype, exact layer coverage/IDs, model dimensions, KV-head count, `nlist`, device conversion, and malformed/extra/missing layers.
- Define centroid metric and normalization in an AC and test assignment/query scoring consistently.
- Fix AC-4 negative test to distinguish initially untouched slots from previously valid untouched slots.
- Make AC-7 use effective probe count `min(n_probe, occupied_cluster_count)` so `topk` cannot select masked empty clusters.
- Add an integration AC exercising `retrieve_topk` through `SparseAlgorithmRuntime._headwise_pages_to_fixed_token_positions`, including fallback and final truncation.
- Make tie cases deterministic by defining tie-breaking or constructing tests with strictly unequal distances/scores.

OPTIONAL_IMPROVEMENTS:
- Remove Faiss support entirely from v1 and accept only a documented tensor artifact schema.
- Split task7 by artifact/config, representation lifecycle, retrieval, stale reuse, and runtime integration for clearer ownership.

UNRESOLVED:
- A reliable generation source is not identified within the stated boundaries.
- The intended behavior for recent tokens and short sequences remains contradictory.
- The bounded-candidate selection policy when a probed cluster exceeds the budget is undefined.
