"""TileLang scaffold for head-wise Quest page scoring."""

import functools
import os
from typing import Any

import torch

try:
    import tilelang
    import tilelang.language as T
except Exception:
    tilelang = None
    T = None

FP32 = "float32"
INT32 = "int32"
INT64 = "int64"


def _torch_dtype_to_tilelang_dtype(dtype: torch.dtype, name: str) -> str:
    if dtype == torch.bfloat16:
        return "bfloat16"
    if dtype == torch.float16:
        return "float16"
    if dtype == torch.float32:
        return FP32
    raise ValueError(f"Unsupported Quest head-wise score {name} dtype: {dtype}")


def _torch_int_dtype_to_tilelang_dtype(dtype: torch.dtype, name: str) -> str:
    if dtype == torch.int32:
        return INT32
    if dtype == torch.int64:
        return INT64
    raise ValueError(f"Unsupported Quest head-wise {name} dtype: {dtype}")


def is_quest_headwise_score_available() -> bool:
    return (
        os.getenv("SGLANG_ENABLE_TILELANG_QUEST_HEADWISE_SCORE", "0") == "1"
        and tilelang is not None
    )


@functools.cache
def quest_headwise_score_kernel(
    head_dim: int,
    q_dtype: str,
    page_dtype: str,
) -> Any:
    if tilelang is None:
        raise RuntimeError("TileLang is not available.")

    B = T.symbolic("batch_size")
    QH = T.symbolic("q_head_num")
    P = T.symbolic("candidate_page_num")
    NP = T.symbolic("total_page_num")
    KVH = T.symbolic("kv_head_num")
    D = head_dim
    BLOCK_P = 4

    @tilelang.jit
    def quest_headwise_score_kernel_(
        q: T.Tensor[(B, QH, D), q_dtype],
        page_k_min: T.Tensor[(NP, KVH, D), page_dtype],
        page_k_max: T.Tensor[(NP, KVH, D), page_dtype],
        candidate_pages: T.Tensor[(B, P), INT32],
        candidate_page_lens: T.Tensor[(B,), INT32],
        scores: T.Tensor[(B, QH, P), FP32],
    ) -> None:
        with T.Kernel(B, QH, T.ceildiv(P, BLOCK_P), threads=128) as (bx, by, bp):
            acc = T.alloc_fragment((BLOCK_P, D), "float32")
            score = T.alloc_fragment(BLOCK_P, "float32")
            T.clear(acc)
            q_per_kv_group = QH // KVH
            kvh = by // q_per_kv_group

            for p, d in T.Parallel(BLOCK_P, D):
                bz = bp * BLOCK_P + p
                if bz < candidate_page_lens[bx]:
                    page = candidate_pages[bx, bz]
                    qv = q[bx, by, d]
                    kv = T.if_then_else(
                        qv >= 0,
                        page_k_max[page, kvh, d],
                        page_k_min[page, kvh, d],
                    )
                    acc[p, d] = qv * kv

            T.reduce_sum(acc, score, dim=1)

            for p in T.Parallel(BLOCK_P):
                bz = bp * BLOCK_P + p
                if bz < candidate_page_lens[bx]:
                    scores[bx, by, bz] = score[p]
                elif bz < P:
                    scores[bx, by, bz] = -float("inf")

    return quest_headwise_score_kernel_


def quest_headwise_score(
    q: torch.Tensor,
    page_k_min: torch.Tensor,
    page_k_max: torch.Tensor,
    *args,
    q_per_kv_group: int | None = None,
    candidate_page_lens: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Return [batch, q_head, page] scores, or None to use the PyTorch fallback."""
    if not is_quest_headwise_score_available():
        return None

    if len(args) == 1:
        candidate_pages = args[0]
    elif len(args) == 2:
        candidate_pages, candidate_page_lens = args
    elif len(args) == 3:
        _, candidate_pages, _ = args
    elif len(args) == 4:
        _, candidate_pages, _, candidate_page_lens = args
    else:
        raise TypeError(
            "quest_headwise_score expects either "
            "(q, min, max, candidate_pages[, candidate_page_lens]) or legacy "
            "(q, min, max, page_valid, candidate_pages, q_per_kv_group[, candidate_page_lens])."
        )

    # if q.dim() != 3:
    #     raise ValueError(f"q must be [batch, q_head, head_dim], got {q.shape}")
    # if candidate_pages.dim() != 2:
    #     raise ValueError(
    #         f"candidate_pages must be [batch, page], got {candidate_pages.shape}"
    #     )
    # if page_k_min.dtype != page_k_max.dtype:
    #     raise ValueError(
    #         "page_k_min and page_k_max must have the same dtype, got "
    #         f"{page_k_min.dtype} and {page_k_max.dtype}"
    #     )

    batch, q_head, head_dim = q.shape
    if candidate_pages.dtype != torch.int32:
        candidate_pages = candidate_pages.to(torch.int32)
    page_num = candidate_pages.shape[1]
    if candidate_page_lens is None:
        candidate_page_lens = torch.full(
            (batch,), page_num, dtype=torch.int32, device=candidate_pages.device
        )
    # elif candidate_page_lens.shape != (batch,):
    #     raise ValueError(
    #         f"candidate_page_lens must be [batch], got {candidate_page_lens.shape}"
    #     )
    scores = torch.empty(
        (batch, q_head, page_num), dtype=torch.float32, device=q.device
    )

    kernel = quest_headwise_score_kernel(
        head_dim=head_dim,
        q_dtype=_torch_dtype_to_tilelang_dtype(q.dtype, "q"),
        page_dtype=_torch_dtype_to_tilelang_dtype(page_k_min.dtype, "page_k_min"),
    )
    kernel(
        q,
        page_k_min,
        page_k_max,
        candidate_pages,
        candidate_page_lens,
        scores,
    )
    return scores


@functools.cache
def build_candidate_pages_kernel(
    page_size: int,
    max_candidate_pages: int,
    req_to_token_dtype: str,
) -> Any:
    if tilelang is None:
        raise RuntimeError("TileLang is not available.")

    B = T.symbolic("batch_size")
    MAX_REQ = T.symbolic("max_req_num")
    MAX_CTX = T.symbolic("max_context_len")
    P = max_candidate_pages

    # TODO: Replace this scaffold with the real TileLang kernel body.
    #
    # Expected computation per request b:
    #   req_idx = req_pool_indices[b]
    #   start_len = sparse_start_lens[b]
    #   seq_len = seq_lens[b]
    #   start_page = start_len // page_size
    #   num_pages = ceil((seq_len - start_len) / page_size)
    #
    #   candidate_start_pages[b] = start_page
    #   candidate_page_lens[b] = num_pages
    #
    #   for p in [0, max_candidate_pages):
    #     if p < num_pages:
    #       token_pos = (start_page + p) * page_size
    #       page_start_token = req_to_token[req_idx, token_pos]
    #       candidate_pages[b, p] = page_start_token // page_size
    #     else:
    #       candidate_pages[b, p] = 0
    @tilelang.jit
    def build_candidate_pages_kernel_(
        req_pool_indices: T.Tensor[(B,), INT32],
        seq_lens: T.Tensor[(B,), INT32],
        sparse_start_lens: T.Tensor[(B,), INT32],
        req_to_token: T.Tensor[(MAX_REQ, MAX_CTX), req_to_token_dtype],
        candidate_pages: T.Tensor[(B, P), req_to_token_dtype],
        candidate_page_lens: T.Tensor[(B,), INT32],
        candidate_start_pages: T.Tensor[(B,), INT32],
    ) -> None:
        
        with T.Kernel(B, threads=256) as bx:
            req_idx = req_pool_indices[bx]
            start_len = sparse_start_lens[bx]
            seq_len = seq_lens[bx]
            start_page = start_len // page_size
            raw_num_pages = T.ceildiv(T.max(seq_len - start_len, 0), page_size)
            num_pages = T.min(raw_num_pages, P)
        
            candidate_start_pages[bx] = start_page
            candidate_page_lens[bx] = num_pages

            for p in T.Parallel(P):
                if p < num_pages:
                    token_pos = (start_page + p) * page_size
                    page_start_token = req_to_token[req_idx, token_pos]
                    candidate_pages[bx, p] = page_start_token // page_size
                else:
                    candidate_pages[bx, p] = 0
    return build_candidate_pages_kernel_


def build_candidate_pages(
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    sparse_start_lens: torch.Tensor,
    req_to_token: torch.Tensor,
    page_size: int,
    max_candidate_pages: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Return dense candidate pages, page counts, and request-local start pages."""
    if not is_quest_headwise_score_available():
        return None

    if req_pool_indices.dim() != 1:
        raise ValueError(f"req_pool_indices must be [batch], got {req_pool_indices.shape}")
    if seq_lens.shape != req_pool_indices.shape:
        raise ValueError(f"seq_lens must match req_pool_indices, got {seq_lens.shape}")
    if sparse_start_lens.shape != req_pool_indices.shape:
        raise ValueError(
            "sparse_start_lens must match req_pool_indices, got "
            f"{sparse_start_lens.shape}"
        )
    if req_to_token.dim() != 2:
        raise ValueError(f"req_to_token must be [max_req, max_ctx], got {req_to_token.shape}")

    batch = req_pool_indices.shape[0]
    candidate_pages = torch.empty(
        (batch, max_candidate_pages),
        dtype=req_to_token.dtype,
        device=req_to_token.device,
    )
    candidate_page_lens = torch.empty(
        (batch,), dtype=torch.int32, device=req_to_token.device
    )
    candidate_start_pages = torch.empty_like(candidate_page_lens)

    kernel = build_candidate_pages_kernel(
        page_size=page_size,
        max_candidate_pages=max_candidate_pages,
        req_to_token_dtype=_torch_int_dtype_to_tilelang_dtype(
            req_to_token.dtype, "req_to_token"
        ),
    )
    kernel(
        req_pool_indices.to(torch.int32),
        seq_lens.to(torch.int32),
        sparse_start_lens.to(torch.int32),
        req_to_token,
        candidate_pages,
        candidate_page_lens,
        candidate_start_pages,
    )
    return candidate_pages, candidate_page_lens, candidate_start_pages
