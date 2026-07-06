"""AC-7 performance gate: the fused page-residency swap-in must be faster than the
two-stage `prepare_headwise_pages_cuda + residency_swap_in_pages_mha` path at the
target shape B=1, KVH=8, page_k=16.

Deterministic sub-gates (no prepare launch / no hot-path intermediate tensor
allocation) are covered by the backend wiring + the CUDA-graph capture test; this
module measures the median/p50 wall time with warmup + CUDA-event timing and
asserts the fused no-stats path's p50 is strictly below the two-stage sum.
"""

import statistics
import sys

import pytest
import torch

from sglang.jit_kernel.hisparse import (
    fused_page_residency_swap_in_mha,
    prepare_headwise_pages_cuda,
    residency_swap_in_pages_mha,
)

DEVICE = "cuda"

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"
)


def test_fused_p50_below_two_stage_sum():
    torch.manual_seed(0)
    B, KVH, D, q_per_kv = 1, 8, 128, 4
    QH = KVH * q_per_kv
    PAGE_K, page_size = 16, 16
    top_k = PAGE_K * page_size
    active = PAGE_K
    dtype = torch.bfloat16
    ctx, max_req, n_host = 8192, 4, 4096

    hk = torch.randn(n_host, KVH, D, dtype=dtype, device=DEVICE)
    hv = torch.randn(n_host, KVH, D, dtype=dtype, device=DEVICE)
    hcl = torch.full((max_req, ctx), -1, dtype=torch.int64, device=DEVICE)
    for r in range(max_req):
        hcl[r, :n_host] = torch.randperm(n_host, device=DEVICE)
    rpi = torch.tensor([2], dtype=torch.int64, device=DEVICE)
    seq = torch.full((B,), ctx, dtype=torch.int64, device=DEVICE)
    apl = torch.tensor([active], dtype=torch.int64, device=DEVICE)
    fixed = torch.arange(1, 1 + B * KVH * top_k, dtype=torch.int64, device=DEVICE).reshape(B, KVH, top_k)
    item = D * hk.element_size()
    num_real = torch.tensor([B], dtype=torch.int32, device=DEVICE)
    res_ts = torch.full((max_req, KVH, PAGE_K), -1, dtype=torch.int32, device=DEVICE)
    res_fu = torch.full((max_req, KVH, PAGE_K), -1, dtype=torch.int32, device=DEVICE)
    dk = torch.zeros(2 + B * KVH * top_k, KVH, D, dtype=dtype, device=DEVICE)
    dv = torch.zeros_like(dk)

    def sel(shift):
        tp = torch.full((B, QH, PAGE_K), -1, dtype=torch.int32, device=DEVICE)
        base = torch.arange(shift, shift + active, dtype=torch.int32, device=DEVICE)
        for h in range(KVH):
            for g in range(q_per_kv):
                tp[0, h * q_per_kv + g, :active] = base
        return tp

    def two_stage(tp):
        hp, _ = prepare_headwise_pages_cuda(tp, apl.clone(), kv_head_num=KVH)
        residency_swap_in_pages_mha(
            new_pages=hp, resident_pages=res_ts, host_cache_locs=hcl, fixed_device_locs=fixed,
            host_cache_k=hk, host_cache_v=hv, device_buffer_k=dk, device_buffer_v=dv,
            req_pool_indices=rpi, seq_lens=seq, active_page_lens=apl, item_size_bytes=item,
            page_k=PAGE_K, page_size=page_size, counters=None)

    def fused(tp):
        fused_page_residency_swap_in_mha(
            top_k_pages=tp, resident_pages=res_fu, host_cache_locs=hcl, fixed_device_locs=fixed,
            host_cache_k=hk, host_cache_v=hv, device_buffer_k=dk, device_buffer_v=dv,
            req_pool_indices=rpi, seq_lens=seq, active_page_lens=apl, item_size_bytes=item,
            page_k=PAGE_K, page_size=page_size, q_per_kv=q_per_kv, counters=None, num_real_reqs=num_real)

    # Warmup: JIT compile + caches.
    for i in range(20):
        two_stage(sel(i % 4))
        fused(sel(i % 4))
    torch.cuda.synchronize()

    def bench(fn, n=200):
        times = []
        for i in range(n):
            tp = sel(i % 8)
            st = torch.cuda.Event(enable_timing=True)
            en = torch.cuda.Event(enable_timing=True)
            st.record()
            fn(tp)
            en.record()
            en.synchronize()
            times.append(st.elapsed_time(en))
        return statistics.median(times)

    ts_p50 = bench(two_stage)
    fu_p50 = bench(fused)
    print(f"\ntwo-stage p50 = {ts_p50*1000:.2f} us | fused p50 = {fu_p50*1000:.2f} us "
          f"| speedup = {ts_p50/fu_p50:.2f}x")
    assert fu_p50 < ts_p50, (
        f"fused p50 {fu_p50*1000:.2f}us must be < two-stage sum {ts_p50*1000:.2f}us"
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
