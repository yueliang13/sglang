FINDINGS: 1. Clamping invalid positions/slot IDs aliases them to real entries. Negative/out-of-range `req_to_token` values can overwrite boundary-slot metadata with the current epoch and later be selected, breaking stale/reused-slot safety.

EDGE_CASES_OK: 1. Epoch 0 is excluded because `token_valid` starts false. 2. Decode metadata is updated before retrieval. 3. Only occupied clusters are probed. 4. Ordering and per-head `top_k` cap are correct.

RISK: medium
