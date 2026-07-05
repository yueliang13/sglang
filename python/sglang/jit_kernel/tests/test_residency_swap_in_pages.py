"""Tests for page-level (page_size > 1) residency-aware head-wise MHA swap-in.

The page path keeps page identity through the q->kv union and the residency set
diff, and expands a miss page into its ``page_size`` token copies (per-token host
lookup) only inside the swap-in kernel. Correctness is order-independent page-set
equality per ``(request, kv_head)``; each miss page must copy ALL of its token
slots, and a page is marked resident only after its full K/V is written.
"""

import sys

import pytest
import torch

from sglang.jit_kernel.hisparse import (
    prepare_headwise_pages_cuda,
    residency_swap_in_pages_mha,
)

DEVICE = "cuda"

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"
)


class PageScenario:
    def __init__(
        self,
        B=2,
        KVH=2,
        D=128,
        PAGE_K=8,
        page_size=16,
        active_page=5,
        max_req=6,
        n_host=2048,
        ctx=8192,
        dtype=torch.bfloat16,
        req_pool_indices=None,
        seed=0,
    ):
        torch.manual_seed(seed)
        self.B, self.KVH, self.D = B, KVH, D
        self.PAGE_K, self.page_size, self.active_page = PAGE_K, page_size, active_page
        self.top_k = PAGE_K * page_size
        self.host_k = torch.randn(n_host, KVH, D, dtype=dtype, device=DEVICE)
        self.host_v = torch.randn(n_host, KVH, D, dtype=dtype, device=DEVICE)
        self.dev_k = torch.zeros(
            2 + B * KVH * self.top_k, KVH, D, dtype=dtype, device=DEVICE
        )
        self.dev_v = torch.zeros_like(self.dev_k)
        # per-token host mapping, shuffled -> NOT page-contiguous
        self.host_cache_locs = torch.full(
            (max_req, ctx), -1, dtype=torch.int64, device=DEVICE
        )
        for r in range(max_req):
            self.host_cache_locs[r, :n_host] = torch.randperm(n_host, device=DEVICE)
        if req_pool_indices is None:
            req_pool_indices = list(range(B))
        self.req_pool_indices = torch.tensor(
            req_pool_indices, dtype=torch.int64, device=DEVICE
        )
        self.seq_lens = torch.full((B,), ctx, dtype=torch.int64, device=DEVICE)
        self.active_page_lens = torch.full(
            (B,), active_page, dtype=torch.int64, device=DEVICE
        )
        self.fixed = torch.arange(
            1, 1 + B * KVH * self.top_k, dtype=torch.int64, device=DEVICE
        ).reshape(B, KVH, self.top_k)
        self.resident = torch.full(
            (max_req, KVH, PAGE_K), -1, dtype=torch.int32, device=DEVICE
        )
        self.item = D * self.host_k.element_size()

    def selection(self, pagelist):
        nt = torch.full(
            (self.B, self.KVH, self.PAGE_K), -1, dtype=torch.int32, device=DEVICE
        )
        for b in range(self.B):
            for h in range(self.KVH):
                nt[b, h, : len(pagelist)] = torch.tensor(
                    pagelist, dtype=torch.int32, device=DEVICE
                )
        return nt

    def run(self, new_pages, counters=None):
        residency_swap_in_pages_mha(
            new_pages=new_pages,
            resident_pages=self.resident,
            host_cache_locs=self.host_cache_locs,
            fixed_device_locs=self.fixed,
            host_cache_k=self.host_k,
            host_cache_v=self.host_v,
            device_buffer_k=self.dev_k,
            device_buffer_v=self.dev_v,
            req_pool_indices=self.req_pool_indices,
            seq_lens=self.seq_lens,
            active_page_lens=self.active_page_lens,
            item_size_bytes=self.item,
            page_k=self.PAGE_K,
            page_size=self.page_size,
            counters=counters,
        )
        torch.cuda.synchronize()

    def assert_correct(self, new_pages):
        for b in range(self.B):
            r = int(self.req_pool_indices[b])
            for h in range(self.KVH):
                want = {
                    int(x)
                    for x in new_pages[b, h, : self.active_page].tolist()
                    if x >= 0
                }
                got = set(self.resident[r, h, : self.active_page].tolist())
                assert want == got, f"page set b={b} h={h}: {want} vs {got}"
                # every resident page must have ALL page_size token slots copied
                for s in range(self.active_page):
                    pg = int(self.resident[r, h, s])
                    if pg < 0:
                        continue
                    for off in range(self.page_size):
                        tok = pg * self.page_size + off
                        dloc = int(self.fixed[b, h, s * self.page_size + off])
                        hloc = int(self.host_cache_locs[r, tok])
                        assert torch.equal(self.dev_k[dloc, h], self.host_k[hloc, h])
                        assert torch.equal(self.dev_v[dloc, h], self.host_v[hloc, h])


def _uniform(sc, pages):
    return sc.selection(pages)


# --- AC-3 / AC-4 / AC-7 ------------------------------------------------------


def test_first_load_all_miss_full_page_copy():
    sc = PageScenario()
    sel = _uniform(sc, [0, 1, 2, 3, 4])
    c = torch.zeros(4, dtype=torch.int64, device=DEVICE)
    sc.run(sel, c)
    sc.assert_correct(sel)
    hit, miss, skip, load = c.tolist()
    assert miss == sc.B * sc.KVH * sc.active_page and hit == 0 and load == miss


def test_partial_hit_page_copycount_drop():
    sc = PageScenario(seed=1)
    sc.run(_uniform(sc, [0, 1, 2, 3, 4]))
    step2 = _uniform(sc, [0, 1, 2, 20, 21])  # 3 hit + 2 miss per (b,h)
    c = torch.zeros(4, dtype=torch.int64, device=DEVICE)
    sc.run(step2, c)
    sc.assert_correct(step2)
    hit, miss, skip, load = c.tolist()
    assert hit == sc.B * sc.KVH * 3 and miss == sc.B * sc.KVH * 2
    assert load < sc.B * sc.KVH * sc.active_page  # deterministic page-copy drop


def test_all_hit_zero_page_copy():
    sc = PageScenario(seed=2)
    sel = _uniform(sc, [5, 6, 7, 8, 9])
    sc.run(sel)
    c = torch.zeros(4, dtype=torch.int64, device=DEVICE)
    sc.run(sel, c)
    sc.assert_correct(sel)
    assert int(c[1]) == 0 and int(c[3]) == 0


def test_whole_page_identity_not_single_token():
    """A page is resident only as a whole; a different page that happens to share
    no page id must be a miss (never 'resident because one token matched')."""
    sc = PageScenario(seed=3, active_page=3)
    sc.run(_uniform(sc, [0, 1, 2]))
    # pages {10,11,12} share NO page id with {0,1,2} -> all miss
    step2 = _uniform(sc, [10, 11, 12])
    c = torch.zeros(4, dtype=torch.int64, device=DEVICE)
    sc.run(step2, c)
    sc.assert_correct(step2)
    assert int(c[0]) == 0  # zero hits
    assert int(c[1]) == sc.B * sc.KVH * 3  # all miss


# --- AC-3 kv-head isolation --------------------------------------------------


def test_kv_head_isolation():
    sc = PageScenario(B=1, KVH=2, seed=4)
    sel = sc.selection([0, 1, 2, 3, 4])
    sel[0, 1, : sc.active_page] = torch.tensor(
        [10, 11, 12, 13, 14], dtype=torch.int32, device=DEVICE
    )
    sc.run(sel)
    sc.assert_correct(sel)
    r = int(sc.req_pool_indices[0])
    s0 = set(sc.resident[r, 0, : sc.active_page].tolist())
    s1 = set(sc.resident[r, 1, : sc.active_page].tolist())
    assert s0 == {0, 1, 2, 3, 4} and s1 == {10, 11, 12, 13, 14}


# --- AC-8 lifecycle: shuffled req_pool_indices + pool-slot reuse --------------


def test_shuffled_req_pool_indices():
    sc = PageScenario(B=3, req_pool_indices=[5, 0, 3], seed=5)
    # page bases kept small so page*page_size stays within the host mapping
    # (page 84 -> token 1359 < n_host=2048).
    sel = sc.selection([0, 1, 2, 3, 4])
    for b, base in enumerate([0, 40, 80]):
        for h in range(sc.KVH):
            sel[b, h, : sc.active_page] = torch.arange(
                base, base + sc.active_page, dtype=torch.int32, device=DEVICE
            )
    sc.run(sel)
    sc.assert_correct(sel)
    assert set(sc.resident[5, 0, : sc.active_page].tolist()) == {0, 1, 2, 3, 4}
    assert set(sc.resident[0, 0, : sc.active_page].tolist()) == {40, 41, 42, 43, 44}


def test_pool_slot_reuse_no_stale_hit():
    sc = PageScenario(B=1, req_pool_indices=[2], seed=6)
    sc.run(_uniform(sc, [0, 1, 2, 3, 4]))
    sc.resident[2, :, :] = -1  # coordinator clear on finish/reuse
    reuse = _uniform(sc, [0, 1, 40, 41, 42])
    c = torch.zeros(4, dtype=torch.int64, device=DEVICE)
    sc.run(reuse, c)
    sc.assert_correct(reuse)
    assert int(c[0]) == 0  # cleared -> zero hits


# --- AC-4 skipped copy (invalid page beyond seq) not marked resident ---------


def test_skipped_copy_not_marked_resident():
    sc = PageScenario(B=1, req_pool_indices=[1], active_page=3, seed=7)
    sc.seq_lens = torch.tensor([40], dtype=torch.int64, device=DEVICE)  # tokens < 40
    # page 100 -> token 1600..1615, all >= 40 -> fully guarded out
    sel = _uniform(sc, [0, 1, 100])
    sc.run(sel)
    r = 1
    for h in range(sc.KVH):
        row = sc.resident[r, h, : sc.active_page].tolist()
        assert 100 not in row  # never resident over unwritten data
        assert set(t for t in row if t >= 0) == {0, 1}


# --- dtype coverage ----------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("page_size", [2, 16, 32])
def test_dtype_and_pagesize_variants(dtype, page_size):
    sc = PageScenario(dtype=dtype, page_size=page_size, seed=8)
    sel = _uniform(sc, [0, 1, 2, 3, 4])
    sc.run(sel)
    sc.assert_correct(sel)


# --- AC-1 / AC-2: page union ------------------------------------------------


def test_page_union_dedup_and_padding():
    B, q_head, kv_head, PAGE_K = 1, 4, 2, 8
    q_per_kv = q_head // kv_head
    active_page = 4
    tp = torch.full((B, q_head, PAGE_K), -1, dtype=torch.int32, device=DEVICE)
    for h in range(kv_head):
        pages = torch.tensor(
            [h * 10, h * 10 + 1, h * 10 + 2, h * 10 + 3],
            dtype=torch.int32,
            device=DEVICE,
        )
        for g in range(q_per_kv):
            tp[0, h * q_per_kv + g, :active_page] = pages
    page_lens = torch.tensor([active_page], dtype=torch.int32, device=DEVICE)
    hp, hpl = prepare_headwise_pages_cuda(tp, page_lens, kv_head_num=kv_head)
    torch.cuda.synchronize()
    for h in range(kv_head):
        n = int(hpl[0, h])
        assert n == 4
        assert set(hp[0, h, :n].tolist()) == {h * 10, h * 10 + 1, h * 10 + 2, h * 10 + 3}
        assert all(x == -1 for x in hp[0, h, n:].tolist())  # padding


def test_page_union_ignores_negative_padding():
    B, q_head, kv_head, PAGE_K = 1, 2, 1, 8
    tp = torch.full((B, q_head, PAGE_K), -1, dtype=torch.int32, device=DEVICE)
    tp[0, 0, :3] = torch.tensor([1, -1, 2], dtype=torch.int32, device=DEVICE)
    tp[0, 1, :3] = torch.tensor([2, 3, -1], dtype=torch.int32, device=DEVICE)
    page_lens = torch.tensor([3], dtype=torch.int32, device=DEVICE)
    hp, hpl = prepare_headwise_pages_cuda(tp, page_lens, kv_head_num=kv_head)
    torch.cuda.synchronize()
    n = int(hpl[0, 0])
    assert set(hp[0, 0, :n].tolist()) == {1, 2, 3}  # -1 never a real page


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
