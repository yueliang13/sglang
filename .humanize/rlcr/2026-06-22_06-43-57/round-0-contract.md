# Round 0 Contract

## Mainline Objective
Implement `IVFTokenWiseAlgorithm(BaseSparseAlgorithmImpl)` end-to-end: registered as `"ivf_tokenwise"`, token-level IVF at `page_size == 1`, with tensor-artifact centroids, slot-keyed assignment + epoch ownership guard, request-scoped membership-scan retrieval, GQA expansion, deterministic bounded `top_k` selection, runtime head-wise integration, and deterministic unit tests covering AC-1..AC-10.

## Target ACs (this round)
All current-loop gates AC-1 through AC-10 (the plan is a single cohesive feature; partial delivery would not be runnable). Primary focus for verification: AC-7 (leakage/stale) and AC-8 (empty cluster).

## Blocking Side Issues In Scope
- None identified at round start.

## Queued Side Issues Out Of Scope
- FUT-1 inverted-list fast path, FUT-2 faiss conversion, FUT-3 quality rerank, FUT-4 richer versioning, FUT-5 CUDA-graph/triton, FUT-6 centroid retraining, FUT-7 recent-token window — all deferred per plan.

## Round Success Criteria
- New algorithm module created and registered; importable without faiss.
- Deterministic unit tests for AC-1..AC-10 pass under the project venv (CPU).
- Codex `analyze` review (task8) of leakage/stale/empty-cluster correctness completed and addressed.
- goal-tracker.md, round-0-summary.md written; changes committed.
