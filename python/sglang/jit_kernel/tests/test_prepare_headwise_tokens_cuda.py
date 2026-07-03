import sys

import pytest
import torch

from sglang.jit_kernel.hisparse import prepare_headwise_tokens_cuda

DEVICE = "cuda"


def _make_inputs(
    batch_size: int = 2,
    q_head_num: int = 8,
    kv_head_num: int = 2,
    top_k: int = 64,
    max_req: int = 8,
    max_context_len: int = 4096,
):
    torch.manual_seed(0)
    top_k_result = torch.randint(
        0,
        max_context_len // 2,
        (batch_size, q_head_num, top_k),
        dtype=torch.int32,
        device=DEVICE,
    )

    # Force each KV-head group to have <= top_k unique tokens. This avoids
    # comparing arbitrary truncation order; the CUDA hash union is intentionally
    # not sorted like torch.unique.
    q_per_kv_group = q_head_num // kv_head_num
    for b in range(batch_size):
        for kvh in range(kv_head_num):
            q0 = kvh * q_per_kv_group
            base = 16 + kvh * top_k
            shared_tokens = torch.arange(
                base, base + top_k, dtype=torch.int32, device=DEVICE
            )
            for qh in range(q0, q0 + q_per_kv_group):
                top_k_result[b, qh] = shared_tokens
                top_k_result[b, qh, :8] = shared_tokens[:8]

    req_pool_indices = torch.arange(batch_size, device=DEVICE, dtype=torch.int32) % max_req
    sparse_lens = torch.full((batch_size,), top_k, dtype=torch.int64, device=DEVICE)
    if batch_size > 1:
        sparse_lens[-1] = top_k // 2
    sparse_mask = torch.ones((batch_size,), dtype=torch.bool, device=DEVICE)

    req_to_host_pool = torch.arange(
        max_req * max_context_len,
        dtype=torch.int64,
        device=DEVICE,
    ).view(max_req, max_context_len)
    req_to_host_pool %= max_context_len

    # Mark a small deterministic subset as missing.
    req_to_host_pool[:, 17] = -1
    req_to_host_pool[:, 23] = -1
    return (
        top_k_result,
        req_pool_indices,
        sparse_lens,
        sparse_mask,
        req_to_host_pool,
        kv_head_num,
    )


def _reference_prepare_headwise_tokens(
    top_k_result: torch.Tensor,
    req_pool_indices: torch.Tensor,
    sparse_lens: torch.Tensor,
    sparse_mask: torch.Tensor,
    req_to_host_pool: torch.Tensor,
    kv_head_num: int,
):
    batch_size, q_head_num, top_k = top_k_result.shape
    q_per_kv_group = q_head_num // kv_head_num
    headwise_tokens = torch.full(
        (batch_size, kv_head_num, top_k),
        -1,
        dtype=torch.int32,
        device=top_k_result.device,
    )
    missing_count = torch.zeros(
        (batch_size, kv_head_num),
        dtype=torch.int32,
        device=top_k_result.device,
    )

    for b in range(batch_size):
        if not bool(sparse_mask[b].item()):
            continue
        req_idx = int(req_pool_indices[b].item())
        selected_count = min(int(sparse_lens[b].item()), top_k)
        for kvh in range(kv_head_num):
            q_start = kvh * q_per_kv_group
            q_tokens = top_k_result[
                b, q_start : q_start + q_per_kv_group, :selected_count
            ]
            unique_tokens = torch.unique(q_tokens.reshape(-1))
            unique_tokens = unique_tokens[unique_tokens >= 0]

            write_count = 0
            for token in unique_tokens.tolist():
                if int(req_to_host_pool[req_idx, token].item()) < 0:
                    missing_count[b, kvh] += 1
                    continue
                if write_count < selected_count:
                    headwise_tokens[b, kvh, write_count] = token
                    write_count += 1

    return headwise_tokens, missing_count


def _assert_same_token_sets(
    out_tokens: torch.Tensor,
    ref_tokens: torch.Tensor,
    sparse_lens: torch.Tensor,
):
    batch_size, kv_head_num, _ = out_tokens.shape
    for b in range(batch_size):
        selected_count = int(sparse_lens[b].item())
        for kvh in range(kv_head_num):
            out_valid = out_tokens[b, kvh, :selected_count]
            ref_valid = ref_tokens[b, kvh, :selected_count]
            out_valid = out_valid[out_valid >= 0].sort().values
            ref_valid = ref_valid[ref_valid >= 0].sort().values
            torch.testing.assert_close(out_valid, ref_valid)


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="prepare_headwise_tokens_cuda requires CUDA"
)
def test_prepare_headwise_tokens_cuda_matches_reference():
    inputs = _make_inputs(batch_size=2, q_head_num=8, kv_head_num=2, top_k=32)
    out_tokens, out_missing = prepare_headwise_tokens_cuda(*inputs, block_size=128)
    ref_tokens, ref_missing = _reference_prepare_headwise_tokens(*inputs)
    torch.cuda.synchronize()

    _assert_same_token_sets(out_tokens, ref_tokens, inputs[2])
    torch.testing.assert_close(out_missing, ref_missing)


def _cuda_benchmark(fn, iters: int = 100, warmup: int = 10) -> float:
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
    not torch.cuda.is_available(), reason="prepare_headwise_tokens_cuda benchmark requires CUDA"
)
def test_prepare_headwise_tokens_cuda_benchmark():
    inputs = _make_inputs(batch_size=1, q_head_num=32, kv_head_num=8, top_k=256)

    cuda_ms = _cuda_benchmark(
        lambda: prepare_headwise_tokens_cuda(*inputs, block_size=256),
        iters=100,
        warmup=10,
    )
    torch_ms = _cuda_benchmark(
        lambda: _reference_prepare_headwise_tokens(*inputs),
        iters=5,
        warmup=1,
    )

    top_k_result = inputs[0]
    print("prepare_headwise_tokens benchmark:")
    print("  top_k_result:", tuple(top_k_result.shape))
    print(f"  cuda_ms:  {cuda_ms:.6f}")
    print(f"  torch_ms: {torch_ms:.6f}")
    print(f"  speedup:  {torch_ms / cuda_ms:.3f}x")


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
