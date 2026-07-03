import os
import sys

import pytest
import torch

from sglang.srt.mem_cache.sparsity.algorithms.quest_headwise_tilelang_kernel import (
    build_candidate_pages,
    is_quest_headwise_score_available,
    quest_headwise_score,
)

DEVICE = "cuda"


def _reference_score(
    q: torch.Tensor,
    page_k_min: torch.Tensor,
    page_k_max: torch.Tensor,
    page_valid: torch.Tensor,
    candidate_pages: torch.Tensor,
    q_per_kv_group: int,
    candidate_page_lens: torch.Tensor | None = None,
) -> torch.Tensor:
    pages = candidate_pages.long()
    k_min = page_k_min[pages]
    k_max = page_k_max[pages]
    valid_mask = page_valid[pages]
    if candidate_page_lens is not None:
        page_offsets = torch.arange(
            candidate_pages.shape[1], device=candidate_pages.device
        )
        valid_mask = valid_mask & (page_offsets.unsqueeze(0) < candidate_page_lens[:, None])

    if q_per_kv_group > 1:
        k_min = k_min.repeat_interleave(q_per_kv_group, dim=2)
        k_max = k_max.repeat_interleave(q_per_kv_group, dim=2)

    products = torch.where(
        q.unsqueeze(1) >= 0,
        q.unsqueeze(1) * k_max,
        q.unsqueeze(1) * k_min,
    )
    scores = products.float().sum(dim=-1)
    scores = scores.permute(0, 2, 1)
    return torch.where(
        valid_mask[:, None, :],
        scores,
        torch.full_like(scores, float("-inf")),
    )


def _make_inputs(
    batch_size: int = 2,
    q_head_num: int = 32,
    kv_head_num: int = 8,
    head_dim: int = 128,
    candidate_page_num: int = 256,
    total_page_num: int = 1024,
    dtype: torch.dtype = torch.bfloat16,
):
    torch.manual_seed(0)
    q = torch.randn(
        batch_size, q_head_num, head_dim, device=DEVICE, dtype=dtype
    )
    page_k_min = torch.randn(
        total_page_num, kv_head_num, head_dim, device=DEVICE, dtype=dtype
    )
    page_k_max = torch.randn_like(page_k_min)
    page_valid = torch.ones(total_page_num, device=DEVICE, dtype=torch.bool)
    candidate_pages = torch.randint(
        0,
        total_page_num,
        (batch_size, candidate_page_num),
        device=DEVICE,
        dtype=torch.int64,
    )
    return q, page_k_min, page_k_max, page_valid, candidate_pages


def _reference_build_candidate_pages(
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    sparse_start_lens: torch.Tensor,
    req_to_token: torch.Tensor,
    page_size: int,
    max_candidate_pages: int,
):
    batch = req_pool_indices.shape[0]
    candidate_pages = torch.zeros(
        (batch, max_candidate_pages), dtype=req_to_token.dtype, device=req_to_token.device
    )
    candidate_page_lens = torch.empty(
        (batch,), dtype=torch.int32, device=req_to_token.device
    )
    candidate_start_pages = torch.empty_like(candidate_page_lens)

    for b in range(batch):
        start_len = int(sparse_start_lens[b].item())
        seq_len = int(seq_lens[b].item())
        candidate_len = seq_len - start_len
        num_pages = (candidate_len + page_size - 1) // page_size
        num_pages = min(max(num_pages, 0), max_candidate_pages)

        start_page = start_len // page_size
        candidate_start_pages[b] = start_page
        candidate_page_lens[b] = num_pages
        if num_pages <= 0:
            continue

        page_idx = start_page + torch.arange(num_pages, device=req_to_token.device)
        page_start_token = req_to_token[
            req_pool_indices[b],
            (page_idx * page_size).clamp(0, req_to_token.shape[1] - 1),
        ]
        candidate_pages[b, :num_pages] = page_start_token // page_size

    return candidate_pages, candidate_page_lens, candidate_start_pages


def _cuda_benchmark(fn, iters: int = 100) -> float:
    for _ in range(10):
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


def test_quest_headwise_score_disabled_returns_none():
    old_flag = os.environ.pop("SGLANG_ENABLE_TILELANG_QUEST_HEADWISE_SCORE", None)
    try:
        q, page_k_min, page_k_max, page_valid, candidate_pages = _make_inputs()
        out = quest_headwise_score(
            q,
            page_k_min,
            page_k_max,
            page_valid,
            candidate_pages,
            q_per_kv_group=4,
        )
        assert out is None

        build_out = build_candidate_pages(
            torch.zeros((1,), dtype=torch.int32, device=DEVICE),
            torch.ones((1,), dtype=torch.int32, device=DEVICE),
            torch.zeros((1,), dtype=torch.int32, device=DEVICE),
            torch.zeros((1, 1), dtype=torch.int64, device=DEVICE),
            page_size=1,
            max_candidate_pages=1,
        )
        assert build_out is None
    finally:
        if old_flag is not None:
            os.environ["SGLANG_ENABLE_TILELANG_QUEST_HEADWISE_SCORE"] = old_flag


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Quest head-wise TileLang test requires CUDA"
)
def test_quest_headwise_score_matches_reference_when_enabled():
    os.environ["SGLANG_ENABLE_TILELANG_QUEST_HEADWISE_SCORE"] = "1"
    if not is_quest_headwise_score_available():
        pytest.skip("TileLang Quest head-wise score kernel is not available")

    q, page_k_min, page_k_max, page_valid, candidate_pages = _make_inputs()
    q_per_kv_group = q.shape[1] // page_k_min.shape[1]
    candidate_page_lens = torch.tensor(
        [candidate_pages.shape[1], candidate_pages.shape[1] - 13],
        dtype=torch.int32,
        device=DEVICE,
    )

    out = quest_headwise_score(
        q,
        page_k_min,
        page_k_max,
        page_valid,
        candidate_pages,
        q_per_kv_group,
        candidate_page_lens,
    )
    ref = _reference_score(
        q,
        page_k_min,
        page_k_max,
        page_valid,
        candidate_pages,
        q_per_kv_group,
        candidate_page_lens,
    )

    torch.testing.assert_close(out, ref.float(), rtol=1e-4, atol=1e-4)

    ref = ref.float()
    finite_mask = torch.isfinite(out) & torch.isfinite(ref)
    diff = (out[finite_mask] - ref[finite_mask]).abs().flatten()
    top_vals, top_ids = torch.topk(diff, k=min(100, diff.numel()))
    print("out shape:", tuple(out.shape))
    print("ref shape:", tuple(ref.shape))
    print("max diff:", diff.max().item())
    print("mean diff:", diff.mean().item())
    print("top100 diff:", top_vals.detach().cpu().tolist())
    print("top100 idx:", top_ids.detach().cpu().tolist())


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Quest head-wise TileLang test requires CUDA"
)
def test_build_candidate_pages_matches_reference_when_enabled():
    os.environ["SGLANG_ENABLE_TILELANG_QUEST_HEADWISE_SCORE"] = "1"
    if not is_quest_headwise_score_available():
        pytest.skip("TileLang Quest head-wise candidate kernel is not available")

    page_size = 16
    max_candidate_pages = 8
    max_req = 5
    max_ctx = 256
    req_pool_indices = torch.tensor([1, 3, 4], dtype=torch.int32, device=DEVICE)
    seq_lens = torch.tensor([80, 160, 48], dtype=torch.int32, device=DEVICE)
    sparse_start_lens = torch.tensor([16, 64, 64], dtype=torch.int32, device=DEVICE)
    req_to_token = torch.empty((max_req, max_ctx), dtype=torch.int64, device=DEVICE)
    base = torch.arange(max_ctx, dtype=torch.int64, device=DEVICE)
    for req_idx in range(max_req):
        req_to_token[req_idx] = base + req_idx * 4096

    out = build_candidate_pages(
        req_pool_indices,
        seq_lens,
        sparse_start_lens,
        req_to_token,
        page_size,
        max_candidate_pages,
    )
    ref = _reference_build_candidate_pages(
        req_pool_indices,
        seq_lens,
        sparse_start_lens,
        req_to_token,
        page_size,
        max_candidate_pages,
    )

    assert out is not None
    for actual, expected in zip(out, ref):
        torch.testing.assert_close(actual, expected)


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Quest head-wise TileLang benchmark requires CUDA"
)
def test_quest_headwise_score_benchmark_when_enabled():
    os.environ["SGLANG_ENABLE_TILELANG_QUEST_HEADWISE_SCORE"] = "1"
    if not is_quest_headwise_score_available():
        pytest.skip("TileLang Quest head-wise score kernel is not available")

    q, page_k_min, page_k_max, page_valid, candidate_pages = _make_inputs(
        batch_size=4,
        q_head_num=32,
        kv_head_num=8,
        head_dim=128,
        candidate_page_num=256,
        total_page_num=4096,
    )
    q_per_kv_group = q.shape[1] // page_k_min.shape[1]
    candidate_page_lens = torch.full(
        (q.shape[0],),
        candidate_pages.shape[1],
        dtype=torch.int32,
        device=DEVICE,
    )

    tilelang_ms = _cuda_benchmark(
        lambda: quest_headwise_score(
            q,
            page_k_min,
            page_k_max,
            page_valid,
            candidate_pages,
            q_per_kv_group,
            candidate_page_lens,
        )
    )
    torch_ms = _cuda_benchmark(
        lambda: _reference_score(
            q,
            page_k_min,
            page_k_max,
            page_valid,
            candidate_pages,
            q_per_kv_group,
            candidate_page_lens,
        )
    )

    print("score benchmark shape:")
    print("  q:", tuple(q.shape))
    print("  candidate_pages:", tuple(candidate_pages.shape))
    print(f"  tilelang_ms: {tilelang_ms:.6f}")
    print(f"  torch_ms:    {torch_ms:.6f}")
    print(f"  speedup:     {torch_ms / tilelang_ms:.3f}x")


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Quest head-wise TileLang benchmark requires CUDA"
)
def test_build_candidate_pages_benchmark_when_enabled():
    os.environ["SGLANG_ENABLE_TILELANG_QUEST_HEADWISE_SCORE"] = "1"
    if not is_quest_headwise_score_available():
        pytest.skip("TileLang Quest head-wise candidate kernel is not available")

    page_size = 16
    max_candidate_pages = 256
    batch = 64
    max_req = 128
    max_ctx = 8192
    req_pool_indices = torch.arange(batch, dtype=torch.int32, device=DEVICE) % max_req
    seq_lens = torch.full((batch,), 4096, dtype=torch.int32, device=DEVICE)
    sparse_start_lens = torch.arange(
        0, batch * page_size, page_size, dtype=torch.int32, device=DEVICE
    ) % 1024
    req_to_token = torch.empty((max_req, max_ctx), dtype=torch.int64, device=DEVICE)
    base = torch.arange(max_ctx, dtype=torch.int64, device=DEVICE)
    for req_idx in range(max_req):
        req_to_token[req_idx] = base + req_idx * max_ctx

    tilelang_ms = _cuda_benchmark(
        lambda: build_candidate_pages(
            req_pool_indices,
            seq_lens,
            sparse_start_lens,
            req_to_token,
            page_size,
            max_candidate_pages,
        )
    )
    torch_ms = _cuda_benchmark(
        lambda: _reference_build_candidate_pages(
            req_pool_indices,
            seq_lens,
            sparse_start_lens,
            req_to_token,
            page_size,
            max_candidate_pages,
        )
    )

    print("build_candidate_pages benchmark shape:")
    print("  batch:", batch)
    print("  max_candidate_pages:", max_candidate_pages)
    print("  req_to_token:", tuple(req_to_token.shape))
    print(f"  tilelang_ms: {tilelang_ms:.6f}")
    print(f"  torch_ms:    {torch_ms:.6f}")
    print(f"  speedup:     {torch_ms / tilelang_ms:.3f}x")


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
