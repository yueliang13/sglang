import sys

import pytest
import torch

from sglang.jit_kernel.hisparse import load_headwise_cache_to_device_buffer_mha

DEVICE = "cuda"


def _make_inputs(
    batch_size: int = 2,
    kv_head_num: int = 8,
    top_k: int = 128,
    head_dim: int = 128,
    max_req: int = 16,
    max_context_len: int = 4096,
    host_slots: int = 8192,
    device_slots: int = 8192,
    dtype: torch.dtype = torch.bfloat16,
):
    torch.manual_seed(0)
    top_k_tokens = torch.randint(
        0, max_context_len // 2, (batch_size, kv_head_num, top_k), device=DEVICE, dtype=torch.int32
    )
    req_pool_indices = torch.arange(batch_size, device=DEVICE, dtype=torch.int32) % max_req
    seq_lens = torch.full(
        (batch_size,), max_context_len // 2, device=DEVICE, dtype=torch.int32
    )
    host_cache_locs = torch.randint(
        0, host_slots, (max_req, max_context_len), device=DEVICE, dtype=torch.int64
    )
    total_copies = batch_size * kv_head_num * top_k
    if total_copies > device_slots:
        raise ValueError(
            f"device_slots={device_slots} is too small for {total_copies} unique destinations"
        )
    fixed_device_locs = torch.arange(
        total_copies, device=DEVICE, dtype=torch.int64
    ).view(batch_size, kv_head_num, top_k)
    host_k = torch.randn(host_slots, kv_head_num, head_dim, device=DEVICE, dtype=dtype)
    host_v = torch.randn_like(host_k)
    device_k = torch.zeros(device_slots, kv_head_num, head_dim, device=DEVICE, dtype=dtype)
    device_v = torch.zeros_like(device_k)
    return (
        top_k_tokens,
        host_cache_locs,
        fixed_device_locs,
        host_k,
        host_v,
        device_k,
        device_v,
        req_pool_indices,
        seq_lens,
    )


def _python_copy(
    top_k_tokens,
    host_cache_locs,
    fixed_device_locs,
    host_k,
    host_v,
    device_k,
    device_v,
    req_pool_indices,
    seq_lens,
):
    batch_size, kv_head_num, top_k = top_k_tokens.shape
    for b in range(batch_size):
        req_idx = int(req_pool_indices[b].item())
        seq_len = int(seq_lens[b].item())
        for kvh in range(kv_head_num):
            tokens = top_k_tokens[b, kvh]
            valid = (tokens >= 0) & (tokens < seq_len)
            if not bool(valid.any().item()):
                continue
            valid_tokens = tokens[valid].to(torch.long)
            host_locs = host_cache_locs[req_idx, valid_tokens].to(torch.long)
            device_locs = fixed_device_locs[b, kvh, valid].to(torch.long)
            host_valid = host_locs >= 0
            if not bool(host_valid.any().item()):
                continue
            device_k[:, kvh].index_copy_(
                0, device_locs[host_valid], host_k[host_locs[host_valid], kvh]
            )
            device_v[:, kvh].index_copy_(
                0, device_locs[host_valid], host_v[host_locs[host_valid], kvh]
            )


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="head-wise hisparse swap test requires CUDA"
)
def test_load_headwise_cache_to_device_buffer_matches_python_copy():
    inputs = _make_inputs(batch_size=2, kv_head_num=4, top_k=32, head_dim=64)
    (
        top_k_tokens,
        host_cache_locs,
        fixed_device_locs,
        host_k,
        host_v,
        device_k,
        device_v,
        req_pool_indices,
        seq_lens,
    ) = inputs
    ref_k = device_k.clone()
    ref_v = device_v.clone()

    _python_copy(
        top_k_tokens,
        host_cache_locs,
        fixed_device_locs,
        host_k,
        host_v,
        ref_k,
        ref_v,
        req_pool_indices,
        seq_lens,
    )
    load_headwise_cache_to_device_buffer_mha(
        top_k_tokens=top_k_tokens,
        host_cache_locs=host_cache_locs,
        fixed_device_locs=fixed_device_locs,
        host_cache_k=host_k,
        host_cache_v=host_v,
        device_buffer_k=device_k,
        device_buffer_v=device_v,
        req_pool_indices=req_pool_indices,
        seq_lens=seq_lens,
        item_size_bytes=host_k.shape[-1] * host_k.element_size(),
        num_top_k=top_k_tokens.shape[-1],
        block_size=128,
    )
    torch.cuda.synchronize()

    torch.testing.assert_close(device_k, ref_k)
    torch.testing.assert_close(device_v, ref_v)


def _cuda_benchmark(fn, iters: int = 50, warmup: int = 5) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="head-wise hisparse swap benchmark requires CUDA"
)
def test_load_headwise_cache_to_device_buffer_benchmark():
    inputs = _make_inputs(batch_size=1, kv_head_num=8, top_k=256, head_dim=128)
    (
        top_k_tokens,
        host_cache_locs,
        fixed_device_locs,
        host_k,
        host_v,
        device_k,
        device_v,
        req_pool_indices,
        seq_lens,
    ) = inputs

    def run_cuda():
        device_k.zero_()
        device_v.zero_()
        load_headwise_cache_to_device_buffer_mha(
            top_k_tokens=top_k_tokens,
            host_cache_locs=host_cache_locs,
            fixed_device_locs=fixed_device_locs,
            host_cache_k=host_k,
            host_cache_v=host_v,
            device_buffer_k=device_k,
            device_buffer_v=device_v,
            req_pool_indices=req_pool_indices,
            seq_lens=seq_lens,
            item_size_bytes=host_k.shape[-1] * host_k.element_size(),
            num_top_k=top_k_tokens.shape[-1],
            block_size=128,
        )

    def run_python():
        device_k.zero_()
        device_v.zero_()
        _python_copy(
            top_k_tokens,
            host_cache_locs,
            fixed_device_locs,
            host_k,
            host_v,
            device_k,
            device_v,
            req_pool_indices,
            seq_lens,
        )

    cuda_ms = _cuda_benchmark(run_cuda)
    python_ms = _cuda_benchmark(run_python, iters=5, warmup=1)

    print("headwise hisparse swap benchmark:")
    print("  top_k_tokens:", tuple(top_k_tokens.shape))
    print("  host_k:", tuple(host_k.shape))
    print(f"  cuda_ms:  {cuda_ms:.6f}")
    print(f"  python_ms:{python_ms:.6f}")
    print(f"  speedup:  {python_ms / cuda_ms:.3f}x")


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
