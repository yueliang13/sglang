import os
import sys

import pytest
import torch

from sglang.jit_kernel.headwise_pages_to_tokens import (
    headwise_pages_to_tokens,
    is_headwise_pages_to_tokens_available,
)

DEVICE = "cuda"


def _reference_headwise_pages_to_tokens(
    selected_pages: torch.Tensor,
    valid_page_lens: torch.Tensor,
    seq_lens: torch.Tensor,
    target_lens: torch.Tensor,
    sparse_mask: torch.Tensor,
    start_lens: torch.Tensor,
    page_size: int,
) -> torch.Tensor:
    batch_size, q_head_num, _ = selected_pages.shape
    max_tokens = int(target_lens.max().item())
    output = torch.full(
        (batch_size, q_head_num, max_tokens),
        -1,
        dtype=torch.int32,
        device=selected_pages.device,
    )

    for b in range(batch_size):
        target_len = int(target_lens[b].item())
        for h in range(q_head_num):
            if target_len == 0:
                continue
            if not bool(sparse_mask[b].item()):
                output[b, h, :target_len] = torch.arange(
                    int(start_lens[b].item()),
                    int(start_lens[b].item()) + target_len,
                    dtype=torch.int32,
                    device=selected_pages.device,
                )
                continue

            for t in range(target_len):
                page_offset = t // page_size
                token_offset = t % page_size
                if page_offset >= int(valid_page_lens[b, h].item()):
                    continue
                token = int(selected_pages[b, h, page_offset].item()) * page_size
                token += token_offset
                if token < int(seq_lens[b].item()):
                    output[b, h, t] = token

    return output


def _make_inputs(
    batch_size: int = 3,
    q_head_num: int = 8,
    selected_page_num: int = 16,
    page_size: int = 16,
):
    torch.manual_seed(0)
    selected_pages = torch.randint(
        0,
        256,
        (batch_size, q_head_num, selected_page_num),
        dtype=torch.int32,
        device=DEVICE,
    )
    valid_page_lens = torch.randint(
        1,
        selected_page_num + 1,
        (batch_size, q_head_num),
        dtype=torch.int32,
        device=DEVICE,
    )
    target_lens = torch.full(
        (batch_size,), selected_page_num * page_size, dtype=torch.int32, device=DEVICE
    )
    if batch_size > 0:
        target_lens[-1] = 0
    seq_lens = torch.full((batch_size,), 4096, dtype=torch.int32, device=DEVICE)
    sparse_mask = torch.arange(batch_size, device=DEVICE) % 2 == 0
    start_lens = (
        torch.arange(batch_size, dtype=torch.int32, device=DEVICE) + 1
    ) * page_size
    return (
        selected_pages,
        valid_page_lens,
        seq_lens,
        target_lens,
        sparse_mask,
        start_lens,
        page_size,
    )


def test_headwise_pages_to_tokens_disabled_returns_none():
    old_flag = os.environ.pop("SGLANG_ENABLE_TILELANG_HEADWISE_PAGES_TO_TOKENS", None)
    try:
        out = headwise_pages_to_tokens(*_make_inputs())
        assert out is None
    finally:
        if old_flag is not None:
            os.environ["SGLANG_ENABLE_TILELANG_HEADWISE_PAGES_TO_TOKENS"] = old_flag


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="headwise pages-to-tokens test requires CUDA"
)
def test_headwise_pages_to_tokens_matches_reference_when_enabled():
    os.environ["SGLANG_ENABLE_TILELANG_HEADWISE_PAGES_TO_TOKENS"] = "1"
    if not is_headwise_pages_to_tokens_available():
        pytest.skip("TileLang headwise pages-to-tokens kernel is not available")

    inputs = _make_inputs()
    out = headwise_pages_to_tokens(*inputs)
    ref = _reference_headwise_pages_to_tokens(*inputs)

    assert out is not None
    torch.testing.assert_close(out, ref)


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
    not torch.cuda.is_available(), reason="headwise pages-to-tokens benchmark requires CUDA"
)
def test_headwise_pages_to_tokens_benchmark_when_enabled():
    os.environ["SGLANG_ENABLE_TILELANG_HEADWISE_PAGES_TO_TOKENS"] = "1"
    if not is_headwise_pages_to_tokens_available():
        pytest.skip("TileLang headwise pages-to-tokens kernel is not available")

    inputs = _make_inputs(batch_size=4, q_head_num=8, selected_page_num=16)
    tilelang_ms = _cuda_benchmark(lambda: headwise_pages_to_tokens(*inputs))
    torch_ms = _cuda_benchmark(
        lambda: _reference_headwise_pages_to_tokens(*inputs),
        iters=3,
        warmup=1,
    )

    selected_pages = inputs[0]
    print("headwise_pages_to_tokens benchmark shape:")
    print("  selected_pages:", tuple(selected_pages.shape))
    print(f"  tilelang_ms: {tilelang_ms:.6f}")
    print(f"  torch_ms:    {torch_ms:.6f}")
    print(f"  speedup:     {torch_ms / tilelang_ms:.3f}x")


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
