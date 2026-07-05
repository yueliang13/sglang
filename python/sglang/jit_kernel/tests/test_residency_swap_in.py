"""Tests for the residency-aware head-wise MHA swap-in kernel.

The residency kernel reuses already-resident Top-K KV across decode steps: it
skips the H2D copy for tokens already present, evicts tokens no longer selected,
and loads only the missing ones, keeping the resident token set over the attended
window ``[0:active_len)`` per ``(request, kv_head)`` equal to the new selected set.

The unconditional ``load_headwise_cache_to_device_buffer_mha`` is used as the
equivalence oracle: both paths must leave the same *set* of KV vectors in the
attended slots, which is what FlashInfer attention consumes (attention is
order-independent over the slot set). Greedy-token / logits equivalence at the
model level follows from this per-(request, kv_head) set equivalence.
"""

import sys

import pytest
import torch

from sglang.jit_kernel.hisparse import (
    load_headwise_cache_to_device_buffer_mha,
    prepare_headwise_tokens_cuda,
    residency_swap_in_mha,
)

DEVICE = "cuda"

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"
)


class Scenario:
    """A synthetic head-wise swap-in scenario with a persistent fixed buffer."""

    def __init__(
        self,
        B=3,
        KVH=2,
        D=128,
        K=8,
        active=5,
        max_req=8,
        n_host=64,
        host_stride=128,
        dtype=torch.bfloat16,
        req_pool_indices=None,
        seed=0,
    ):
        torch.manual_seed(seed)
        self.B, self.KVH, self.D, self.K, self.active = B, KVH, D, K, active
        self.dtype = dtype
        # Distinct random host K/V rows so a slot's contents identify their token.
        self.host_k = torch.randn(n_host, KVH, D, dtype=dtype, device=DEVICE)
        self.host_v = torch.randn(n_host, KVH, D, dtype=dtype, device=DEVICE)
        self.dev_k = torch.zeros(
            2 + B * KVH * K, KVH, D, dtype=dtype, device=DEVICE
        )
        self.dev_v = torch.zeros_like(self.dev_k)
        self.host_cache_locs = torch.full(
            (max_req, host_stride), -1, dtype=torch.int64, device=DEVICE
        )
        for r in range(max_req):
            self.host_cache_locs[r, :n_host] = torch.arange(n_host, device=DEVICE)
        if req_pool_indices is None:
            req_pool_indices = list(range(B))
        self.req_pool_indices = torch.tensor(
            req_pool_indices, dtype=torch.int64, device=DEVICE
        )
        self.seq_lens = torch.full(
            (B,), host_stride, dtype=torch.int64, device=DEVICE
        )
        self.sparse_lens = torch.full(
            (B,), active, dtype=torch.int64, device=DEVICE
        )
        # Distinct positive device slots per (b, kv_head, slot).
        self.fixed = torch.arange(
            1, 1 + B * KVH * K, dtype=torch.int64, device=DEVICE
        ).reshape(B, KVH, K)
        # Resident tracking (single-layer slice) starts empty.
        self.resident = torch.full(
            (max_req, KVH, K), -1, dtype=torch.int32, device=DEVICE
        )
        self.item = D * self.host_k.element_size()

    def selection(self, token_lists):
        """Build a [B, KVH, K] selection padded with -1 from per-(b,h) token lists."""
        nt = torch.full(
            (self.B, self.KVH, self.K), -1, dtype=torch.int32, device=DEVICE
        )
        for b in range(self.B):
            for h in range(self.KVH):
                toks = token_lists[b][h]
                nt[b, h, : len(toks)] = torch.tensor(
                    toks, dtype=torch.int32, device=DEVICE
                )
        return nt

    def run_residency(self, new_tokens, counters=None):
        residency_swap_in_mha(
            new_tokens=new_tokens,
            resident_tokens=self.resident,
            host_cache_locs=self.host_cache_locs,
            fixed_device_locs=self.fixed,
            host_cache_k=self.host_k,
            host_cache_v=self.host_v,
            device_buffer_k=self.dev_k,
            device_buffer_v=self.dev_v,
            req_pool_indices=self.req_pool_indices,
            seq_lens=self.seq_lens,
            sparse_lens=self.sparse_lens,
            item_size_bytes=self.item,
            num_top_k=self.K,
            counters=counters,
        )
        torch.cuda.synchronize()

    def run_baseline(self, new_tokens, dev_k, dev_v):
        load_headwise_cache_to_device_buffer_mha(
            top_k_tokens=new_tokens,
            host_cache_locs=self.host_cache_locs,
            fixed_device_locs=self.fixed,
            host_cache_k=self.host_k,
            host_cache_v=self.host_v,
            device_buffer_k=dev_k,
            device_buffer_v=dev_v,
            req_pool_indices=self.req_pool_indices,
            seq_lens=self.seq_lens,
            item_size_bytes=self.item,
            num_top_k=self.K,
            block_size=128,
        )
        torch.cuda.synchronize()

    def assert_correct(self, new_tokens):
        """resident set == new set, and every attended slot holds the tracked token's KV."""
        for b in range(self.B):
            r = int(self.req_pool_indices[b])
            for h in range(self.KVH):
                want = {
                    int(x)
                    for x in new_tokens[b, h, : self.active].tolist()
                    if x >= 0
                }
                got = set(self.resident[r, h, : self.active].tolist())
                assert want == got, f"set mismatch b={b} h={h}: {want} vs {got}"
                for s in range(self.active):
                    tok = int(self.resident[r, h, s])
                    dloc = int(self.fixed[b, h, s])
                    hloc = int(self.host_cache_locs[r, tok])
                    assert torch.equal(self.dev_k[dloc, h], self.host_k[hloc, h])
                    assert torch.equal(self.dev_v[dloc, h], self.host_v[hloc, h])


def _uniform(sc, tokens):
    """Same token list for every (b, h)."""
    return sc.selection([[tokens for _ in range(sc.KVH)] for _ in range(sc.B)])


# --- AC-1 / AC-2 / AC-5: first load is all-miss -----------------------------


def test_first_load_all_miss():
    sc = Scenario()
    sel = _uniform(sc, [0, 1, 2, 3, 4])
    counters = torch.zeros(4, dtype=torch.int64, device=DEVICE)
    sc.run_residency(sel, counters)
    sc.assert_correct(sel)
    hit, miss, skip, load = counters.tolist()
    assert miss == sc.B * sc.KVH * sc.active
    assert hit == 0 and load == miss and skip == hit


# --- AC-2 / AC-5: partial hit -> skip/evict/load and copy-count drop ---------


def test_partial_hit_setdiff_and_copycount_drop():
    sc = Scenario(seed=1)
    step1 = _uniform(sc, [0, 1, 2, 3, 4])
    sc.run_residency(step1)
    sc.assert_correct(step1)

    # Keep {0,1,2}, drop {3,4}, add {20,21}: 3 hits + 2 misses per (b, h).
    step2 = _uniform(sc, [0, 1, 2, 20, 21])
    c2 = torch.zeros(4, dtype=torch.int64, device=DEVICE)
    sc.run_residency(step2, c2)
    sc.assert_correct(step2)
    hit, miss, skip, load = c2.tolist()
    assert hit == sc.B * sc.KVH * 3
    assert miss == sc.B * sc.KVH * 2
    assert load == miss and skip == hit
    # Deterministic copy-count reduction vs the unconditional baseline
    # (which would copy all active_len tokens every step).
    assert load < sc.B * sc.KVH * sc.active


def test_all_hit_zero_copy():
    sc = Scenario(seed=2)
    sel = _uniform(sc, [5, 6, 7, 8, 9])
    sc.run_residency(sel)
    c = torch.zeros(4, dtype=torch.int64, device=DEVICE)
    sc.run_residency(sel, c)  # identical selection -> no copies
    sc.assert_correct(sel)
    hit, miss, skip, load = c.tolist()
    assert miss == 0 and load == 0
    assert hit == sc.B * sc.KVH * sc.active


# --- AC-1: kv-head isolation ------------------------------------------------


def test_kv_head_isolation():
    sc = Scenario(B=1, KVH=2, seed=3)
    # Same physical (b) but disjoint token sets per kv_head.
    sel = sc.selection([[[0, 1, 2, 3, 4], [10, 11, 12, 13, 14]]])
    sc.run_residency(sel)
    sc.assert_correct(sel)
    r = int(sc.req_pool_indices[0])
    set_h0 = set(sc.resident[r, 0, : sc.active].tolist())
    set_h1 = set(sc.resident[r, 1, : sc.active].tolist())
    assert set_h0 == {0, 1, 2, 3, 4}
    assert set_h1 == {10, 11, 12, 13, 14}
    assert set_h0.isdisjoint(set_h1)  # heads never conflated


# --- AC-1 / AC-6: residency indexed by req_pool_idx, not batch position -----


def test_shuffled_req_pool_indices():
    sc = Scenario(B=3, req_pool_indices=[5, 0, 3], seed=4)
    sel = sc.selection(
        [
            [[0, 1, 2, 3, 4]] * sc.KVH,
            [[10, 11, 12, 13, 14]] * sc.KVH,
            [[20, 21, 22, 23, 24]] * sc.KVH,
        ]
    )
    sc.run_residency(sel)
    sc.assert_correct(sel)
    # Tracking lives at the req_pool_idx rows, not the batch rows.
    assert set(sc.resident[5, 0, : sc.active].tolist()) == {0, 1, 2, 3, 4}
    assert set(sc.resident[0, 0, : sc.active].tolist()) == {10, 11, 12, 13, 14}
    assert set(sc.resident[3, 0, : sc.active].tolist()) == {20, 21, 22, 23, 24}


# --- AC-6: pool-slot reuse starts from clean ownership (no stale hit) --------


def test_pool_slot_reuse_no_stale_hit():
    sc = Scenario(B=1, req_pool_indices=[2], seed=5)
    first = _uniform(sc, [0, 1, 2, 3, 4])
    sc.run_residency(first)
    # Emulate request_finished / pool-slot reuse: the coordinator clears the
    # tracking row for the reused req_pool_idx.
    sc.resident[2, :, :] = -1
    reuse = _uniform(sc, [0, 1, 30, 31, 32])  # shares tokens {0,1} by position
    c = torch.zeros(4, dtype=torch.int64, device=DEVICE)
    sc.run_residency(reuse, c)
    sc.assert_correct(reuse)
    # With a cleared tracking row, nothing is treated as resident: all miss.
    assert int(c[0]) == 0  # zero hits
    assert int(c[1]) == sc.KVH * sc.active  # all loaded


# --- AC-4: set-equivalence to the unconditional baseline --------------------


def _attended_token_set(sc, new_tokens):
    """Set of host tokens present in attended slots per (b, h), from tracking."""
    out = {}
    for b in range(sc.B):
        r = int(sc.req_pool_indices[b])
        for h in range(sc.KVH):
            out[(b, h)] = set(sc.resident[r, h, : sc.active].tolist())
    return out


def test_baseline_equivalence_no_hit_and_partial_hit():
    sc = Scenario(seed=6)
    # Baseline buffer for step-2 selection, computed unconditionally.
    base_k = torch.zeros_like(sc.dev_k)
    base_v = torch.zeros_like(sc.dev_v)

    step1 = _uniform(sc, [0, 1, 2, 3, 4])
    sc.run_residency(step1)  # establishes residents (no-hit warmup)
    step2 = _uniform(sc, [1, 2, 3, 40, 41])  # partial hit
    sc.run_residency(step2)
    sc.assert_correct(step2)
    sc.run_baseline(step2, base_k, base_v)

    # Both paths must leave the same *set* of KV in the attended slots per (b,h).
    for b in range(sc.B):
        r = int(sc.req_pool_indices[b])
        for h in range(sc.KVH):
            want = {int(x) for x in step2[b, h, : sc.active].tolist()}
            # residency: tracked token per slot must resolve to correct KV
            res_tokens = set(sc.resident[r, h, : sc.active].tolist())
            assert res_tokens == want
            # baseline writes slot s = step2[b,h,s]; verify its attended KV set
            base_tokens = {int(x) for x in step2[b, h, : sc.active].tolist()}
            assert base_tokens == want
            for s in range(sc.active):
                # residency slot KV
                tok = int(sc.resident[r, h, s])
                dloc = int(sc.fixed[b, h, s])
                hloc = int(sc.host_cache_locs[r, tok])
                assert torch.equal(sc.dev_k[dloc, h], sc.host_k[hloc, h])
                # baseline slot KV
                btok = int(step2[b, h, s])
                bloc = int(sc.host_cache_locs[r, btok])
                assert torch.equal(base_k[dloc, h], sc.host_k[bloc, h])


# --- AC-5: no-stats variant runs with no counters ---------------------------


def test_no_stats_variant():
    sc = Scenario(seed=7)
    sel = _uniform(sc, [0, 1, 2, 3, 4])
    sc.run_residency(sel, counters=None)  # no-stats path
    sc.assert_correct(sel)


# --- dtype coverage ---------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("lens_dtype", [torch.int32, torch.int64])
def test_dtype_variants(dtype, lens_dtype):
    sc = Scenario(dtype=dtype, seed=8)
    sc.sparse_lens = sc.sparse_lens.to(lens_dtype)
    sc.seq_lens = sc.seq_lens.to(lens_dtype)
    sc.req_pool_indices = sc.req_pool_indices.to(lens_dtype)
    sel = _uniform(sc, [0, 1, 2, 3, 4])
    sc.run_residency(sel)
    sc.assert_correct(sel)


# --- AC-2: duplicate q-head tokens collapse via prepare -> residency --------


def test_duplicate_collapse_via_prepare():
    """q-heads in a kv-group selecting the same token collapse to one slot."""
    B, q_head, kv_head, K, active, max_req = 1, 4, 2, 8, 4, 4
    q_per_kv = q_head // kv_head
    torch.manual_seed(9)
    # Every q-head in each kv-group selects the SAME 4 tokens -> dedup to 4.
    top_k_result = torch.full(
        (B, q_head, K), -1, dtype=torch.int32, device=DEVICE
    )
    for h in range(kv_head):
        toks = torch.tensor(
            [h * 5 + 0, h * 5 + 1, h * 5 + 2, h * 5 + 3],
            dtype=torch.int32,
            device=DEVICE,
        )
        for g in range(q_per_kv):
            top_k_result[0, h * q_per_kv + g, :active] = toks
    req_pool_indices = torch.tensor([1], dtype=torch.int64, device=DEVICE)
    sparse_lens = torch.tensor([active], dtype=torch.int64, device=DEVICE)
    req_to_host = torch.full((max_req, 128), -1, dtype=torch.int64, device=DEVICE)
    for r in range(max_req):
        req_to_host[r, :64] = torch.arange(64, device=DEVICE)

    headwise_tokens, missing = prepare_headwise_tokens_cuda(
        top_k_result=top_k_result,
        req_pool_indices=req_pool_indices,
        sparse_lens=sparse_lens,
        req_to_host_pool=req_to_host,
        kv_head_num=kv_head,
    )
    torch.cuda.synchronize()
    assert int(missing.sum()) == 0
    # Each kv_head's dedup union has exactly `active` unique tokens.
    for h in range(kv_head):
        uniq = {int(x) for x in headwise_tokens[0, h, :active].tolist() if x >= 0}
        assert uniq == {h * 5 + 0, h * 5 + 1, h * 5 + 2, h * 5 + 3}

    # Feed the deduped union to residency: one slot per unique token.
    D = 128
    host_k = torch.randn(64, kv_head, D, dtype=torch.bfloat16, device=DEVICE)
    host_v = torch.randn(64, kv_head, D, dtype=torch.bfloat16, device=DEVICE)
    dev_k = torch.zeros(2 + kv_head * K, kv_head, D, dtype=torch.bfloat16, device=DEVICE)
    dev_v = torch.zeros_like(dev_k)
    fixed = torch.arange(
        1, 1 + B * kv_head * K, dtype=torch.int64, device=DEVICE
    ).reshape(B, kv_head, K)
    resident = torch.full((max_req, kv_head, K), -1, dtype=torch.int32, device=DEVICE)
    seq_lens = torch.tensor([128], dtype=torch.int64, device=DEVICE)
    residency_swap_in_mha(
        new_tokens=headwise_tokens,
        resident_tokens=resident,
        host_cache_locs=req_to_host,
        fixed_device_locs=fixed,
        host_cache_k=host_k,
        host_cache_v=host_v,
        device_buffer_k=dev_k,
        device_buffer_v=dev_v,
        req_pool_indices=req_pool_indices,
        seq_lens=seq_lens,
        sparse_lens=sparse_lens,
        item_size_bytes=D * host_k.element_size(),
        num_top_k=K,
    )
    torch.cuda.synchronize()
    for h in range(kv_head):
        got = set(resident[1, h, :active].tolist())
        assert got == {h * 5 + 0, h * 5 + 1, h * 5 + 2, h * 5 + 3}


def test_skipped_copy_not_marked_resident():
    """A miss whose K/V copy is skipped (invalid token >= seq_len) must leave its
    slot empty, never resident over unwritten data (Codex review issue #4)."""
    sc = Scenario(B=1, active=3, req_pool_indices=[1], seed=11)
    sc.seq_lens = torch.tensor([50], dtype=torch.int64, device=DEVICE)  # tokens must be < 50
    # One valid token, one valid token, one INVALID token (>= seq_len).
    sel = _uniform(sc, [0, 1, 999])
    sc.run_residency(sel)
    r = int(sc.req_pool_indices[0])
    for h in range(sc.KVH):
        row = sc.resident[r, h, : sc.active].tolist()
        assert 999 not in row, f"invalid token marked resident: {row}"
        # the two valid tokens are resident; the skipped slot is empty (-1)
        assert set(t for t in row if t >= 0) == {0, 1}
        assert row.count(-1) == 1


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
