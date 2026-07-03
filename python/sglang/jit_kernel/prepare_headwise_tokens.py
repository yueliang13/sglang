"""TileLang scaffold for MHA HiSparse head-wise Top-K preparation."""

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

INT32 = "int32"
INT64 = "int64"


def is_prepare_headwise_tokens_available() -> bool:
    return (
        os.getenv("SGLANG_ENABLE_TILELANG_PREPARE_HEADWISE_TOKENS", "0") == "1"
        and tilelang is not None
    )


@functools.cache
def prepare_headwise_tokens_kernel(
    batch_size: int,
    q_head_num: int,
    kv_head_num: int,
    top_k: int,
    q_per_kv_group: int,
) -> Any:
    """Compile the TileLang scaffold.

    Target semantics:
      top_k_result [B, QH, K] -> headwise_tokens [B, KVH, K]

    For each (batch, kv_head), collect the union of all selected tokens from the
    Q-head group belonging to that KV head, truncate to sparse_lens[batch], and
    write -1 for unused entries.
    """
    if tilelang is None:
        raise RuntimeError("TileLang is not available.")

    B = batch_size
    QH = q_head_num
    KVH = kv_head_num
    K = top_k
    GROUP = q_per_kv_group

    @tilelang.jit
    def prepare_headwise_tokens_kernel_(
        top_k_result: T.Tensor[(B, QH, K), INT32],
        req_pool_indices: T.Tensor[(B,), INT64],
        sparse_lens: T.Tensor[(B,), INT64],
        sparse_mask: T.Tensor[(B,), "bool"],
        req_to_host_pool: T.Tensor[(T.symbolic("max_req"), T.symbolic("max_ctx")), INT64],
        headwise_tokens: T.Tensor[(B, KVH, K), INT32],
    ) -> None:
        # TODO: Implement real union/truncate logic.
        #
        # Expected algorithm per (b, kvh):
        #   write_count = 0
        #   for qh in kvh's Q-head group:
        #     for i in range(sparse_lens[b]):
        #       token = top_k_result[b, qh, i]
        #       skip token < 0
        #       skip if already written to headwise_tokens[b, kvh, :]
        #       if req_to_host_pool[req_pool_indices[b], token] < 0:
        #           missing_count[b, kvh] += 1
        #       else if write_count < sparse_lens[b]:
        #           headwise_tokens[b, kvh, write_count] = token
        #           write_count += 1
        #
        # Current scaffold only initializes outputs to a safe empty state.
        with T.Kernel(B, KVH, K, threads=128) as (bx, by, bz):
            tx = T.get_thread_binding()

            l_union = T.alloc_local(GROUP, "int32")
            T.fill(l_union, -1)
            

            # for ki in T.Serial(GROUP):
            #     for gidx in T.Serial(GROUP):
            #         if 

            _ = top_k_result
            _ = req_pool_indices
            _ = req_to_host_pool
            _ = GROUP
            if not sparse_mask[bx] or bz >= sparse_lens[bx]:
                headwise_tokens[bx, by, bz] = -1
            else:
                headwise_tokens[bx, by, bz] = -1

    return prepare_headwise_tokens_kernel_


def prepare_headwise_tokens(
    top_k_result: torch.Tensor,
    req_pool_indices: torch.Tensor,
    sparse_lens: torch.Tensor,
    sparse_mask: torch.Tensor,
    req_to_host_pool: torch.Tensor,
    kv_head_num: int,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Return (headwise_tokens), or None when disabled.

    Inputs:
      top_k_result:     [B, QH, K] int32 token positions
      req_pool_indices: [B] int64/int32 request pool indices
      sparse_lens:      [B] int64/int32 selected token count per request
      sparse_mask:      [B] bool
      req_to_host_pool: [max_req, max_ctx] int64 host slot table

    Outputs:
      headwise_tokens:  [B, KVH, K] int32
    """
    if not is_prepare_headwise_tokens_available():
        return None

    if top_k_result.dim() != 3:
        raise ValueError(f"top_k_result must be [B, QH, K], got {top_k_result.shape}")
    if req_to_host_pool.dtype != torch.int64:
        raise ValueError(
            "req_to_host_pool must be int64 because it stores host slot indices, "
            f"got {req_to_host_pool.dtype}"
        )

    batch_size, q_head_num, top_k = top_k_result.shape
    if q_head_num % kv_head_num != 0:
        raise ValueError(f"Q heads {q_head_num} not divisible by KV heads {kv_head_num}")
    if req_pool_indices.shape != sparse_lens.shape or sparse_lens.shape != sparse_mask.shape:
        raise ValueError("req_pool_indices, sparse_lens, and sparse_mask must all be [B]")

    q_per_kv_group = q_head_num // kv_head_num
    headwise_tokens = torch.empty(
        (batch_size, kv_head_num, top_k),
        dtype=torch.int32,
        device=top_k_result.device,
    )

    kernel = prepare_headwise_tokens_kernel(
        batch_size=batch_size,
        q_head_num=q_head_num,
        kv_head_num=kv_head_num,
        top_k=top_k,
        q_per_kv_group=q_per_kv_group,
    )
    kernel(
        top_k_result.to(torch.int32).contiguous(),
        req_pool_indices.to(torch.int64).contiguous(),
        sparse_lens.to(torch.int64).contiguous(),
        sparse_mask.to(torch.bool).contiguous(),
        req_to_host_pool,
        headwise_tokens,
    )
    return headwise_tokens
