"""Tests for the fused page-level (page_size > 1) residency-aware MHA swap-in.

The fused kernel does q-head->kv-head page union/dedup + page set-diff + full-page
copy + resident_pages update in ONE launch, replacing the two-stage
`prepare_headwise_pages_cuda` + `residency_swap_in_pages_mha` path. The two-stage
path is retained as the differential oracle: on the same inputs, the fused path's
final resident-page SET and device-buffer K/V must equal the two-stage path's.

Correctness is order-independent page-set equality per `(request, kv_head)`. Inputs
respect the all-pages-full precondition (unique selected pages == active_page_len);
union overflow/truncation is out of scope (DEC-1).
"""

import sys

import pytest
import torch

from sglang.jit_kernel.hisparse import (
    FUSED_PAGE_SUPPORTED_PAGE_SIZES,
    fused_page_residency_swap_in_mha,
    prepare_headwise_pages_cuda,
    residency_swap_in_pages_mha,
)

DEVICE = "cuda"

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"
)


class FusedScenario:
    def __init__(
        self,
        B=1,
        KVH=8,
        D=128,
        q_per_kv=4,
        PAGE_K=16,
        page_size=16,
        active_page=10,
        max_req=4,
        n_host=4096,
        ctx=8192,
        dtype=torch.bfloat16,
        req_pool_indices=None,
        seed=0,
    ):
        torch.manual_seed(seed)
        self.B, self.KVH, self.D, self.q_per_kv = B, KVH, D, q_per_kv
        self.QH = KVH * q_per_kv
        self.PAGE_K, self.page_size, self.active = PAGE_K, page_size, active_page
        self.top_k = PAGE_K * page_size
        self.dtype = dtype
        self.host_k = torch.randn(n_host, KVH, D, dtype=dtype, device=DEVICE)
        self.host_v = torch.randn(n_host, KVH, D, dtype=dtype, device=DEVICE)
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
        self.item = D * self.host_k.element_size()
        self.max_req = max_req

    def new_buffers(self):
        return (
            torch.full((self.max_req, self.KVH, self.PAGE_K), -1, dtype=torch.int32, device=DEVICE),
            torch.zeros(2 + self.B * self.KVH * self.top_k, self.KVH, self.D, dtype=self.dtype, device=DEVICE),
            torch.zeros(2 + self.B * self.KVH * self.top_k, self.KVH, self.D, dtype=self.dtype, device=DEVICE),
        )

    def make_topk_precond(self, seed):
        """Per (b, kv_head) the UNION has exactly `active` unique pages (precondition).
        q-head 0 carries all `active` distinct base pages (shuffled); the other
        q-heads carry duplicate-heavy samples of the SAME base set."""
        g = torch.Generator(device=DEVICE)
        g.manual_seed(seed)
        tp = torch.full((self.B, self.QH, self.PAGE_K), -1, dtype=torch.int32, device=DEVICE)
        for b in range(self.B):
            for h in range(self.KVH):
                base = torch.randperm(self.active * 3, generator=g, device=DEVICE)[: self.active].to(torch.int32)
                for gi in range(self.q_per_kv):
                    q = h * self.q_per_kv + gi
                    if gi == 0:
                        tp[b, q, : self.active] = base[torch.randperm(self.active, generator=g, device=DEVICE)]
                    else:
                        idx = torch.randint(0, self.active, (self.active,), generator=g, device=DEVICE)
                        tp[b, q, : self.active] = base[idx]
        return tp

    def run_two_stage(self, tp, res, dk, dv):
        hp, _ = prepare_headwise_pages_cuda(tp, self.active_page_lens.clone(), kv_head_num=self.KVH)
        residency_swap_in_pages_mha(
            new_pages=hp, resident_pages=res, host_cache_locs=self.host_cache_locs,
            fixed_device_locs=self.fixed, host_cache_k=self.host_k, host_cache_v=self.host_v,
            device_buffer_k=dk, device_buffer_v=dv, req_pool_indices=self.req_pool_indices,
            seq_lens=self.seq_lens, active_page_lens=self.active_page_lens,
            item_size_bytes=self.item, page_k=self.PAGE_K, page_size=self.page_size, counters=None)
        torch.cuda.synchronize()

    def run_fused(self, tp, res, dk, dv, counters=None, num_real_reqs=None):
        fused_page_residency_swap_in_mha(
            top_k_pages=tp, resident_pages=res, host_cache_locs=self.host_cache_locs,
            fixed_device_locs=self.fixed, host_cache_k=self.host_k, host_cache_v=self.host_v,
            device_buffer_k=dk, device_buffer_v=dv, req_pool_indices=self.req_pool_indices,
            seq_lens=self.seq_lens, active_page_lens=self.active_page_lens,
            item_size_bytes=self.item, page_k=self.PAGE_K, page_size=self.page_size,
            q_per_kv=self.q_per_kv, counters=counters, num_real_reqs=num_real_reqs)
        torch.cuda.synchronize()

    def assert_full_page_kv(self, res, dk, dv):
        for b in range(self.B):
            r = int(self.req_pool_indices[b])
            for h in range(self.KVH):
                for s in range(self.active):
                    pg = int(res[r, h, s])
                    if pg < 0:
                        continue
                    for off in range(self.page_size):
                        tok = pg * self.page_size + off
                        dloc = int(self.fixed[b, h, s * self.page_size + off])
                        hloc = int(self.host_cache_locs[r, tok])
                        assert torch.equal(dk[dloc, h], self.host_k[hloc, h])
                        assert torch.equal(dv[dloc, h], self.host_v[hloc, h])


# --- AC-8 / AC-2 / AC-5: differential parity vs the two-stage oracle ---------


def test_differential_vs_two_stage_dup_heavy():
    sc = FusedScenario(seed=1)
    res_a, dk_a, dv_a = sc.new_buffers()
    res_b, dk_b, dv_b = sc.new_buffers()
    for step in range(5):
        tp = sc.make_topk_precond(100 + step)
        sc.run_two_stage(tp, res_a, dk_a, dv_a)
        sc.run_fused(tp, res_b, dk_b, dv_b)
        for b in range(sc.B):
            r = int(sc.req_pool_indices[b])
            for h in range(sc.KVH):
                set_a = set(res_a[r, h, : sc.active].tolist())
                set_b = set(res_b[r, h, : sc.active].tolist())
                assert set_a == set_b, f"step{step} h{h}: {sorted(set_a)} vs {sorted(set_b)}"
        sc.assert_full_page_kv(res_b, dk_b, dv_b)


# --- AC-4 / AC-7 counters: all-miss then all-hit -----------------------------


def test_first_load_all_miss_then_all_hit():
    sc = FusedScenario(seed=2)
    res, dk, dv = sc.new_buffers()
    tp = sc.make_topk_precond(3)
    c1 = torch.zeros(4, dtype=torch.int64, device=DEVICE)
    sc.run_fused(tp, res, dk, dv, counters=c1)
    sc.assert_full_page_kv(res, dk, dv)
    assert int(c1[1]) == sc.B * sc.KVH * sc.active and int(c1[0]) == 0
    c2 = torch.zeros(4, dtype=torch.int64, device=DEVICE)
    sc.run_fused(tp, res, dk, dv, counters=c2)  # identical -> all hit
    assert int(c2[1]) == 0 and int(c2[0]) == sc.B * sc.KVH * sc.active


# --- AC-4: partial-hit set-diff + page-copy-count drop -----------------------


def test_partial_hit_copycount_drop():
    sc = FusedScenario(seed=4, KVH=2, active_page=5)
    res, dk, dv = sc.new_buffers()

    def sel(pages):
        tp = torch.full((sc.B, sc.QH, sc.PAGE_K), -1, dtype=torch.int32, device=DEVICE)
        for h in range(sc.KVH):
            for g in range(sc.q_per_kv):
                tp[0, h * sc.q_per_kv + g, : len(pages)] = torch.tensor(pages, dtype=torch.int32, device=DEVICE)
        return tp

    sc.run_fused(sel([0, 1, 2, 3, 4]), res, dk, dv)
    c = torch.zeros(4, dtype=torch.int64, device=DEVICE)
    sc.run_fused(sel([0, 1, 2, 20, 21]), res, dk, dv, counters=c)  # 3 hit + 2 miss / kvhead
    assert int(c[0]) == sc.KVH * 3 and int(c[1]) == sc.KVH * 2
    for h in range(sc.KVH):
        assert set(res[int(sc.req_pool_indices[0]), h, : sc.active].tolist()) == {0, 1, 2, 20, 21}


# --- AC-5: a fully out-of-range page is never marked resident ----------------


def test_skipped_page_not_marked_resident():
    sc = FusedScenario(seed=5, KVH=2, active_page=3, page_size=16)
    sc.seq_lens = torch.tensor([40], dtype=torch.int64, device=DEVICE)  # tokens < 40
    res, dk, dv = sc.new_buffers()
    tp = torch.full((sc.B, sc.QH, sc.PAGE_K), -1, dtype=torch.int32, device=DEVICE)
    for h in range(sc.KVH):
        for g in range(sc.q_per_kv):
            tp[0, h * sc.q_per_kv + g, :3] = torch.tensor([0, 1, 100], dtype=torch.int32, device=DEVICE)
    sc.run_fused(tp, res, dk, dv)  # page 100 -> tokens 1600.. all >= 40 -> guarded out
    for h in range(sc.KVH):
        row = res[int(sc.req_pool_indices[0]), h, : sc.active].tolist()
        assert 100 not in row
        assert set(t for t in row if t >= 0) == {0, 1}


# --- AC-8 lifecycle: pool-slot reuse no stale hit ----------------------------


def test_pool_slot_reuse_no_stale_hit():
    sc = FusedScenario(seed=6, KVH=2, active_page=4, req_pool_indices=[2])
    res, dk, dv = sc.new_buffers()

    def sel(pages):
        tp = torch.full((sc.B, sc.QH, sc.PAGE_K), -1, dtype=torch.int32, device=DEVICE)
        for h in range(sc.KVH):
            for g in range(sc.q_per_kv):
                tp[0, h * sc.q_per_kv + g, : len(pages)] = torch.tensor(pages, dtype=torch.int32, device=DEVICE)
        return tp

    sc.run_fused(sel([0, 1, 2, 3]), res, dk, dv)
    res[2, :, :] = -1  # coordinator clear on finish/reuse
    c = torch.zeros(4, dtype=torch.int64, device=DEVICE)
    sc.run_fused(sel([0, 1, 30, 31]), res, dk, dv, counters=c)
    assert int(c[0]) == 0  # cleared -> zero hits


# --- dtype x page_size variants ----------------------------------------------


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("page_size", list(FUSED_PAGE_SUPPORTED_PAGE_SIZES))
def test_dtype_and_supported_pagesizes(dtype, page_size):
    sc = FusedScenario(seed=8, dtype=dtype, page_size=page_size, active_page=6)
    res, dk, dv = sc.new_buffers()
    tp = sc.make_topk_precond(9)
    sc.run_fused(tp, res, dk, dv)
    sc.assert_full_page_kv(res, dk, dv)


# --- AC-3 / DEC-4: unsupported page_size fails fast --------------------------


def test_unsupported_page_size_fails_fast():
    sc = FusedScenario(seed=10, page_size=16, active_page=4)
    res, dk, dv = sc.new_buffers()
    tp = sc.make_topk_precond(11)
    with pytest.raises(RuntimeError, match="unsupported page_size"):
        fused_page_residency_swap_in_mha(
            top_k_pages=tp, resident_pages=res, host_cache_locs=sc.host_cache_locs,
            fixed_device_locs=sc.fixed, host_cache_k=sc.host_k, host_cache_v=sc.host_v,
            device_buffer_k=dk, device_buffer_v=dv, req_pool_indices=sc.req_pool_indices,
            seq_lens=sc.seq_lens, active_page_lens=sc.active_page_lens,
            item_size_bytes=sc.item, page_k=sc.PAGE_K, page_size=7, q_per_kv=sc.q_per_kv)


# --- AC-6: CUDA-graph capture + replay ---------------------------------------


def test_cuda_graph_capture_replay():
    sc = FusedScenario(seed=12, KVH=8, active_page=8)
    res, dk, dv = sc.new_buffers()
    tp = sc.make_topk_precond(13)
    num_real = torch.tensor([sc.B], dtype=torch.int32, device=DEVICE)
    # Warmup (JIT compile + first run) BEFORE capture.
    sc.run_fused(tp, res, dk, dv, num_real_reqs=num_real)
    res.fill_(-1); dk.zero_(); dv.zero_()
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        sc.run_fused(tp, res, dk, dv, num_real_reqs=num_real)
    torch.cuda.current_stream().wait_stream(s)
    res.fill_(-1); dk.zero_(); dv.zero_()
    with torch.cuda.graph(g):
        # no allocation / .item() / sync inside the wrapper on the no-stats path
        fused_page_residency_swap_in_mha(
            top_k_pages=tp, resident_pages=res, host_cache_locs=sc.host_cache_locs,
            fixed_device_locs=sc.fixed, host_cache_k=sc.host_k, host_cache_v=sc.host_v,
            device_buffer_k=dk, device_buffer_v=dv, req_pool_indices=sc.req_pool_indices,
            seq_lens=sc.seq_lens, active_page_lens=sc.active_page_lens,
            item_size_bytes=sc.item, page_k=sc.PAGE_K, page_size=sc.page_size,
            q_per_kv=sc.q_per_kv, counters=None, num_real_reqs=num_real)
    res.fill_(-1)
    g.replay()
    torch.cuda.synchronize()
    sc.assert_full_page_kv(res, dk, dv)
    for h in range(sc.KVH):
        got = set(res[int(sc.req_pool_indices[0]), h, : sc.active].tolist())
        assert len([x for x in got if x >= 0]) == sc.active  # window filled after replay


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
