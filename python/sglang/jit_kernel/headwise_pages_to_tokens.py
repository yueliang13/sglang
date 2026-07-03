"""TileLang scaffold for head-wise page-to-token expansion."""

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


def is_headwise_pages_to_tokens_available() -> bool:
    return (
        os.getenv("SGLANG_ENABLE_TILELANG_HEADWISE_PAGES_TO_TOKENS", "0") == "1"
        and tilelang is not None
    )


@functools.cache
def headwise_pages_to_tokens_kernel(
    page_size: int,
    max_tokens: int,
    batch_size: int,
    q_head_num: int,
    selected_page_num: int,
) -> Any:
    if tilelang is None:
        raise RuntimeError("TileLang is not available.")

    B = batch_size
    QH = q_head_num
    PAGE_K = selected_page_num
    TMAX = max_tokens

    # TODO: Optimize layout/parallelism after correctness is verified.
    #
    # Semantics:
    #   output[b, qh, t] = -1                              if t >= target_lens[b]
    #   output[b, qh, t] = start_lens[b] + t               if sparse_mask[b] is False
    #   output[b, qh, t] = selected_pages[b,qh,t/page]*page_size + t%page_size
    #                                                       otherwise
    # Invalid page/tokens are written as -1.
    @tilelang.jit
    def headwise_pages_to_tokens_kernel_(
        selected_pages: T.Tensor[(B, QH, PAGE_K), INT64],
        valid_page_lens: T.Tensor[(B), INT32],
        seq_lens: T.Tensor[(B,), INT64],
        target_lens: T.Tensor[(B,), INT64],
        start_lens: T.Tensor[(B,), INT64],
        output: T.Tensor[(B, QH, TMAX), INT32],
    ) -> None:
        with T.Kernel(B, QH, TMAX, threads=128) as (bx, by, bz):
            if bz >= target_lens[bx]:
                output[bx, by, bz] = -1
            else:
                page_offset = bz // page_size
                token_offset = bz - page_offset * page_size
                if page_offset >= valid_page_lens[bx]:
                    output[bx, by, bz] = -1
                else:
                    page = selected_pages[bx, by, page_offset]
                    token = page * page_size + token_offset
                    if token < seq_lens[bx]:
                        output[bx, by, bz] = token
                    else:
                        output[bx, by, bz] = -1

    return headwise_pages_to_tokens_kernel_


def headwise_pages_to_tokens(
    selected_pages: torch.Tensor,
    valid_page_lens: torch.Tensor,
    seq_lens: torch.Tensor,
    target_lens: torch.Tensor,
    start_lens: torch.Tensor,
    page_size: int,
) -> torch.Tensor | None:
    """Return [batch, q_head, max_tokens] token positions, or None if disabled."""
    if not is_headwise_pages_to_tokens_available():
        return None

    # if selected_pages.dim() != 3:
    #     raise ValueError(f"selected_pages must be [B, QH, PAGE_K], got {selected_pages.shape}")
    # if valid_page_lens.dim() == 1:
    #   valid_page_lens = valid_page_lens[:, None].expand(
    #       -1, selected_pages.shape[1]
    #   )
    # elif valid_page_lens.shape != selected_pages.shape[:2]:
    #     raise ValueError(
    #         "valid_page_lens must match selected_pages[:2], got "
    #         f"{valid_page_lens.shape}"
    #     )
    # if seq_lens.shape != target_lens.shape or seq_lens.shape != sparse_mask.shape:
    #     raise ValueError("seq_lens, target_lens, and sparse_mask must all be [B]")
    # if start_lens.shape != seq_lens.shape:
    #     raise ValueError("start_lens must be [B]")

    batch_size, q_head_num, selected_page_num = selected_pages.shape
    max_tokens = int(target_lens.max().item())
    output = torch.empty(
        (batch_size, q_head_num, max_tokens),
        dtype=torch.int32,
        device=selected_pages.device,
    )

    kernel = headwise_pages_to_tokens_kernel(
        page_size=page_size,
        max_tokens=max_tokens,
        batch_size=batch_size,
        q_head_num=q_head_num,
        selected_page_num=selected_page_num,
    )
    kernel(
        selected_pages,
        valid_page_lens,
        seq_lens,
        target_lens,
        start_lens,
        output,
    )
    return output
