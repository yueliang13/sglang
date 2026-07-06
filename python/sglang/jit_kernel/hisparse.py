from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Optional

import torch

from sglang.jit_kernel.utils import load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@functools.cache
def _jit_sparse_module(
    item_size_bytes: int,
    block_size: int,
    num_top_k: int,
    hot_buffer_size: int,
    is_mla: bool = False,
    is_dsv4_layout: bool = False,
) -> Module:
    template_args = make_cpp_args(
        block_size, num_top_k, hot_buffer_size, is_mla, is_dsv4_layout
    )
    cache_args = make_cpp_args(
        item_size_bytes, block_size, num_top_k, hot_buffer_size, is_mla, is_dsv4_layout
    )
    return load_jit(
        "sparse_cache",
        *cache_args,
        cuda_files=["hisparse.cuh"],
        cuda_wrappers=[
            (
                "load_cache_to_device_buffer",
                f"load_cache_to_device_buffer<{template_args}>",
            )
        ],
    )


def _load_cache_to_device_buffer_mla(
    *,
    is_dsv4_layout: bool,
    top_k_tokens: torch.Tensor,
    device_buffer_tokens: torch.Tensor,
    host_cache_locs: torch.Tensor,
    device_buffer_locs: torch.Tensor,
    host_cache: torch.Tensor,
    device_buffer: torch.Tensor,
    top_k_device_locs: torch.Tensor,
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    lru_slots: torch.Tensor,
    item_size_bytes: int,
    num_top_k: int,
    hot_buffer_size: int,
    page_size: int,
    block_size: int,
    num_real_reqs: torch.Tensor | None,
) -> None:
    assert (
        hot_buffer_size >= num_top_k
    ), f"hot_buffer_size ({hot_buffer_size}) must be >= num_top_k ({num_top_k})"

    module = _jit_sparse_module(
        item_size_bytes,
        block_size,
        num_top_k,
        hot_buffer_size,
        is_mla=True,
        is_dsv4_layout=is_dsv4_layout,
    )

    empty = torch.empty(0)

    if num_real_reqs is None:
        num_real_reqs = torch.tensor(
            [top_k_tokens.size(0)], dtype=torch.int32, device=top_k_tokens.device
        )

    module.load_cache_to_device_buffer(
        top_k_tokens,
        device_buffer_tokens,
        host_cache_locs,
        device_buffer_locs,
        host_cache,
        empty,
        device_buffer,
        empty,
        top_k_device_locs,
        req_pool_indices,
        seq_lens,
        lru_slots,
        num_real_reqs,
        page_size,
        item_size_bytes,
    )


def load_cache_to_device_buffer_mla(
    top_k_tokens: torch.Tensor,
    device_buffer_tokens: torch.Tensor,
    host_cache_locs: torch.Tensor,
    device_buffer_locs: torch.Tensor,
    host_cache: torch.Tensor,
    device_buffer: torch.Tensor,
    top_k_device_locs: torch.Tensor,
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    lru_slots: torch.Tensor,
    item_size_bytes: int,
    num_top_k: int,
    hot_buffer_size: int,
    page_size: int = 1,
    block_size: int = 256,
    num_real_reqs: torch.Tensor | None = None,
) -> None:
    """Generic MLA hisparse swap-in: device + host both linear (stride=item_size_bytes)."""
    _load_cache_to_device_buffer_mla(
        is_dsv4_layout=False,
        top_k_tokens=top_k_tokens,
        device_buffer_tokens=device_buffer_tokens,
        host_cache_locs=host_cache_locs,
        device_buffer_locs=device_buffer_locs,
        host_cache=host_cache,
        device_buffer=device_buffer,
        top_k_device_locs=top_k_device_locs,
        req_pool_indices=req_pool_indices,
        seq_lens=seq_lens,
        lru_slots=lru_slots,
        item_size_bytes=item_size_bytes,
        num_top_k=num_top_k,
        hot_buffer_size=hot_buffer_size,
        page_size=page_size,
        block_size=block_size,
        num_real_reqs=num_real_reqs,
    )


def load_cache_to_device_buffer_dsv4_mla(
    top_k_tokens: torch.Tensor,
    device_buffer_tokens: torch.Tensor,
    host_cache_locs: torch.Tensor,
    device_buffer_locs: torch.Tensor,
    host_cache: torch.Tensor,
    device_buffer: torch.Tensor,
    top_k_device_locs: torch.Tensor,
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    lru_slots: torch.Tensor,
    item_size_bytes: int,
    num_top_k: int,
    hot_buffer_size: int,
    page_size: int = 1,
    block_size: int = 256,
    num_real_reqs: torch.Tensor | None = None,
) -> None:
    """DSv4 hisparse swap-in: page-padded device + linear host (kvcacheio.cuh layout)."""
    _load_cache_to_device_buffer_mla(
        is_dsv4_layout=True,
        top_k_tokens=top_k_tokens,
        device_buffer_tokens=device_buffer_tokens,
        host_cache_locs=host_cache_locs,
        device_buffer_locs=device_buffer_locs,
        host_cache=host_cache,
        device_buffer=device_buffer,
        top_k_device_locs=top_k_device_locs,
        req_pool_indices=req_pool_indices,
        seq_lens=seq_lens,
        lru_slots=lru_slots,
        item_size_bytes=item_size_bytes,
        num_top_k=num_top_k,
        hot_buffer_size=hot_buffer_size,
        page_size=page_size,
        block_size=block_size,
        num_real_reqs=num_real_reqs,
    )


@functools.cache
def _jit_headwise_sparse_module(
    item_size_bytes: int,
    block_size: int,
    num_top_k: int,
) -> Module:
    template_args = make_cpp_args(block_size, num_top_k)
    cache_args = make_cpp_args(item_size_bytes, block_size, num_top_k)
    return load_jit(
        "headwise_sparse_cache",
        *cache_args,
        cuda_files=["hisparse.cuh"],
        cuda_wrappers=[
            (
                "load_headwise_cache_to_device_buffer",
                f"load_headwise_cache_to_device_buffer<{template_args}>",
            )
        ],
    )


def load_headwise_cache_to_device_buffer_mha(
    top_k_tokens: torch.Tensor,
    host_cache_locs: torch.Tensor,
    fixed_device_locs: torch.Tensor,
    host_cache_k: torch.Tensor,
    host_cache_v: torch.Tensor,
    device_buffer_k: torch.Tensor,
    device_buffer_v: torch.Tensor,
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    item_size_bytes: int,
    num_top_k: int,
    block_size: int = 128,
    num_real_reqs: torch.Tensor | None = None,
) -> None:
    """Head-wise MHA hisparse H2D copy scaffold.

    Copies K/V head vectors selected by top_k_tokens into plan-stable fixed
    device slots. This wrapper does not update LRU state and does not handle
    device-to-device newest-token copies.
    """
    if fixed_device_locs.dtype != torch.int64:
        raise ValueError(
            "fixed_device_locs must be torch.int64 because the CUDA kernel "
            f"reads it as int64_t*, got {fixed_device_locs.dtype}"
        )

    module = _jit_headwise_sparse_module(
        item_size_bytes,
        block_size,
        num_top_k,
    )

    if num_real_reqs is None:
        num_real_reqs = torch.tensor(
            [top_k_tokens.size(0)], dtype=torch.int32, device=top_k_tokens.device
        )

    module.load_headwise_cache_to_device_buffer(
        top_k_tokens,
        host_cache_locs,
        fixed_device_locs,
        host_cache_k,
        host_cache_v,
        device_buffer_k,
        device_buffer_v,
        req_pool_indices,
        seq_lens,
        num_real_reqs,
        item_size_bytes,
    )


@functools.cache
def _jit_residency_swap_in_module(
    item_size_bytes: int,
    block_size: int,
    num_top_k: int,
    hash_size: int,
    enable_stats: bool,
) -> Module:
    template_args = make_cpp_args(block_size, num_top_k, hash_size, enable_stats)
    cache_args = make_cpp_args(
        item_size_bytes, block_size, num_top_k, hash_size, enable_stats
    )
    return load_jit(
        "residency_swap_in",
        *cache_args,
        cuda_files=["hisparse.cuh"],
        cuda_wrappers=[
            ("residency_swap_in", f"residency_swap_in<{template_args}>"),
        ],
    )


def residency_swap_in_mha(
    new_tokens: torch.Tensor,
    resident_tokens: torch.Tensor,
    host_cache_locs: torch.Tensor,
    fixed_device_locs: torch.Tensor,
    host_cache_k: torch.Tensor,
    host_cache_v: torch.Tensor,
    device_buffer_k: torch.Tensor,
    device_buffer_v: torch.Tensor,
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    sparse_lens: torch.Tensor,
    item_size_bytes: int,
    num_top_k: int,
    counters: Optional[torch.Tensor] = None,
    block_size: int = 256,
    num_real_reqs: Optional[torch.Tensor] = None,
) -> None:
    """Residency-aware head-wise MHA swap-in.

    For each ``(batch, kv_head)`` this computes a set diff of the new selected
    tokens ``new_tokens[b, kv_head, :active_len]`` (``active_len = sparse_lens[b]``)
    against the currently resident tokens ``resident_tokens[req_idx, kv_head, :]``
    (``req_idx = req_pool_indices[b]``), skips the H2D copy for tokens already
    resident, loads missing tokens into evicted/empty slots, and updates
    ``resident_tokens`` in place after the K/V bytes are written.

    ``resident_tokens`` must be the per-layer slice ``[max_req, kv_head, slot]`` of
    the coordinator tracking tensor. When ``counters`` is ``None`` the no-stats
    kernel variant runs (no counter writes/atomics); otherwise ``counters`` is an
    ``int64[4]`` tensor accumulating ``[hit, miss, skipped_copy, loaded_copy]``.
    """
    if fixed_device_locs.dtype != torch.int64:
        raise ValueError(
            "fixed_device_locs must be torch.int64 because the CUDA kernel "
            f"reads it as int64_t*, got {fixed_device_locs.dtype}"
        )
    if resident_tokens.dtype != torch.int32:
        raise ValueError(
            f"resident_tokens must be torch.int32, got {resident_tokens.dtype}"
        )
    if new_tokens.dtype != torch.int32:
        raise ValueError(f"new_tokens must be torch.int32, got {new_tokens.dtype}")

    hash_size = 1
    while hash_size < num_top_k * 2:
        hash_size *= 2

    enable_stats = counters is not None
    if enable_stats and counters.numel() < 4:
        raise ValueError("counters must have at least 4 elements [hit,miss,skip,load]")

    module = _jit_residency_swap_in_module(
        item_size_bytes,
        block_size,
        num_top_k,
        hash_size,
        enable_stats,
    )

    if num_real_reqs is None:
        num_real_reqs = torch.tensor(
            [new_tokens.size(0)], dtype=torch.int32, device=new_tokens.device
        )

    # 0-dim placeholder makes ndim()==0 -> nullptr on the C++ side for the
    # no-stats variant, so the production path performs no counter writes.
    counters_arg = (
        counters
        if enable_stats
        else torch.empty((), dtype=torch.int64, device=new_tokens.device)
    )

    module.residency_swap_in(
        new_tokens,
        resident_tokens,
        host_cache_locs,
        fixed_device_locs,
        host_cache_k,
        host_cache_v,
        device_buffer_k,
        device_buffer_v,
        req_pool_indices,
        seq_lens,
        sparse_lens,
        num_real_reqs,
        counters_arg,
        item_size_bytes,
    )


@functools.cache
def _jit_residency_swap_in_pages_module(
    item_size_bytes: int,
    block_size: int,
    page_k: int,
    hash_size: int,
    enable_stats: bool,
) -> Module:
    template_args = make_cpp_args(block_size, page_k, hash_size, enable_stats)
    cache_args = make_cpp_args(
        item_size_bytes, block_size, page_k, hash_size, enable_stats
    )
    return load_jit(
        "residency_swap_in_pages",
        *cache_args,
        cuda_files=["hisparse.cuh"],
        cuda_wrappers=[
            ("residency_swap_in_pages", f"residency_swap_in_pages<{template_args}>"),
        ],
    )


def residency_swap_in_pages_mha(
    new_pages: torch.Tensor,
    resident_pages: torch.Tensor,
    host_cache_locs: torch.Tensor,
    fixed_device_locs: torch.Tensor,
    host_cache_k: torch.Tensor,
    host_cache_v: torch.Tensor,
    device_buffer_k: torch.Tensor,
    device_buffer_v: torch.Tensor,
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    active_page_lens: torch.Tensor,
    item_size_bytes: int,
    page_k: int,
    page_size: int,
    counters: Optional[torch.Tensor] = None,
    block_size: int = 256,
    num_real_reqs: Optional[torch.Tensor] = None,
) -> None:
    """Page-level (page_size > 1) residency-aware head-wise MHA swap-in.

    For each ``(batch, kv_head)`` this computes a page set diff of the deduped
    selected pages ``new_pages[b, kv_head, :active_page_len]`` against the
    resident page IDs ``resident_pages[req_idx, kv_head, :]`` (``req_idx =
    req_pool_indices[b]``), skips the H2D copy for pages already resident, and
    loads each missing page by copying all ``page_size`` token slots via per-token
    ``host_cache_locs[req, page_id*page_size + offset]`` lookups into the fixed
    destination token slots ``fixed_device_locs[b, kv_head, fixed_page_slot*
    page_size + offset]``. ``resident_pages`` (the per-layer slice of the
    coordinator page tracking) is updated in place only after a page's full K/V is
    written. ``counters=None`` selects the zero-overhead no-stats variant; an
    ``int64[4]`` tensor accumulates ``[hit, miss, skipped, loaded]`` PAGE counts.
    """
    if fixed_device_locs.dtype != torch.int64:
        raise ValueError(
            "fixed_device_locs must be torch.int64 because the CUDA kernel "
            f"reads it as int64_t*, got {fixed_device_locs.dtype}"
        )
    if resident_pages.dtype != torch.int32:
        raise ValueError(f"resident_pages must be torch.int32, got {resident_pages.dtype}")
    if new_pages.dtype != torch.int32:
        raise ValueError(f"new_pages must be torch.int32, got {new_pages.dtype}")

    hash_size = 1
    while hash_size < page_k * 2:
        hash_size *= 2

    enable_stats = counters is not None
    if enable_stats and counters.numel() < 4:
        raise ValueError("counters must have at least 4 elements [hit,miss,skip,load]")

    module = _jit_residency_swap_in_pages_module(
        item_size_bytes,
        block_size,
        page_k,
        hash_size,
        enable_stats,
    )

    if num_real_reqs is None:
        num_real_reqs = torch.tensor(
            [new_pages.size(0)], dtype=torch.int32, device=new_pages.device
        )

    counters_arg = (
        counters
        if enable_stats
        else torch.empty((), dtype=torch.int64, device=new_pages.device)
    )

    module.residency_swap_in_pages(
        new_pages,
        resident_pages,
        host_cache_locs,
        fixed_device_locs,
        host_cache_k,
        host_cache_v,
        device_buffer_k,
        device_buffer_v,
        req_pool_indices,
        seq_lens,
        active_page_lens,
        num_real_reqs,
        counters_arg,
        page_size,
        item_size_bytes,
    )


# page_size values the fused page-residency kernel is compiled for. An
# unsupported page_size fails fast (the backend may fall back to the two-stage
# oracle) so the JIT variant set stays bounded.
FUSED_PAGE_SUPPORTED_PAGE_SIZES = (16, 32)

# Per-device cached helper tensors so the fused wrapper allocates nothing on the
# hot path (CUDA-graph capture safe): a scalar num_real_reqs default and a 0-dim
# no-stats counters placeholder (ndim()==0 -> nullptr in C++).
_FUSED_NO_STATS_PLACEHOLDER: dict = {}


def _fused_no_stats_placeholder(device) -> torch.Tensor:
    key = str(device)
    t = _FUSED_NO_STATS_PLACEHOLDER.get(key)
    if t is None:
        t = torch.empty((), dtype=torch.int64, device=device)
        _FUSED_NO_STATS_PLACEHOLDER[key] = t
    return t


@functools.cache
def _jit_fused_page_residency_module(
    item_size_bytes: int,
    block_size: int,
    page_k: int,
    page_size: int,
    q_per_kv: int,
    enable_stats: bool,
) -> Module:
    template_args = make_cpp_args(
        block_size, page_k, page_size, q_per_kv, enable_stats
    )
    cache_args = make_cpp_args(
        item_size_bytes, block_size, page_k, page_size, q_per_kv, enable_stats
    )
    return load_jit(
        "fused_page_residency_swap_in",
        *cache_args,
        cuda_files=["hisparse.cuh"],
        cuda_wrappers=[
            (
                "fused_page_residency_swap_in",
                f"fused_page_residency_swap_in<{template_args}>",
            )
        ],
    )


def fused_page_residency_swap_in_mha(
    top_k_pages: torch.Tensor,
    resident_pages: torch.Tensor,
    host_cache_locs: torch.Tensor,
    fixed_device_locs: torch.Tensor,
    host_cache_k: torch.Tensor,
    host_cache_v: torch.Tensor,
    device_buffer_k: torch.Tensor,
    device_buffer_v: torch.Tensor,
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    active_page_lens: torch.Tensor,
    item_size_bytes: int,
    page_k: int,
    page_size: int,
    q_per_kv: int,
    counters: Optional[torch.Tensor] = None,
    block_size: int = 256,
    num_real_reqs: Optional[torch.Tensor] = None,
) -> None:
    """Fused page-level (page_size > 1) residency-aware head-wise MHA swap-in.

    Consumes selected page IDs ``top_k_pages [B, QH, page_k]`` directly and, in a
    single kernel per ``(batch, kv_head)``, does the q-head->kv-head page
    union/dedup + page set-diff + full-page copy + ``resident_pages`` update —
    replacing the two-stage ``prepare_headwise_pages_cuda`` +
    ``residency_swap_in_pages_mha`` path. ``page_size`` is a compile-time template
    param dispatched from an enumerated supported set; an unsupported ``page_size``
    raises (the caller may fall back to the two-stage oracle). ``counters=None``
    selects the zero-overhead no-stats variant.

    Capture-safety: pass a preallocated ``num_real_reqs``; with ``counters=None``
    the wrapper uses a per-device cached placeholder, so no tensor is allocated on
    the hot path.
    """
    if page_size not in FUSED_PAGE_SUPPORTED_PAGE_SIZES:
        raise RuntimeError(
            f"fused_page_residency_swap_in_mha: unsupported page_size={page_size}; "
            f"supported: {FUSED_PAGE_SUPPORTED_PAGE_SIZES}. Fall back to the "
            "two-stage prepare_headwise_pages_cuda + residency_swap_in_pages_mha."
        )
    if fixed_device_locs.dtype != torch.int64:
        raise ValueError(
            f"fixed_device_locs must be torch.int64, got {fixed_device_locs.dtype}"
        )
    if resident_pages.dtype != torch.int32:
        raise ValueError(f"resident_pages must be torch.int32, got {resident_pages.dtype}")
    if top_k_pages.dtype != torch.int32:
        raise ValueError(f"top_k_pages must be torch.int32, got {top_k_pages.dtype}")

    enable_stats = counters is not None
    if enable_stats and counters.numel() < 4:
        raise ValueError("counters must have at least 4 elements [hit,miss,skip,load]")

    module = _jit_fused_page_residency_module(
        item_size_bytes,
        block_size,
        page_k,
        page_size,
        q_per_kv,
        enable_stats,
    )

    if num_real_reqs is None:
        num_real_reqs = torch.tensor(
            [top_k_pages.size(0)], dtype=torch.int32, device=top_k_pages.device
        )

    counters_arg = counters if enable_stats else _fused_no_stats_placeholder(
        top_k_pages.device
    )

    module.fused_page_residency_swap_in(
        top_k_pages,
        resident_pages,
        host_cache_locs,
        fixed_device_locs,
        host_cache_k,
        host_cache_v,
        device_buffer_k,
        device_buffer_v,
        req_pool_indices,
        seq_lens,
        active_page_lens,
        num_real_reqs,
        counters_arg,
        item_size_bytes,
    )


@functools.cache
def _jit_prepare_headwise_pages_module(
    block_size: int,
    page_k: int,
    q_per_kv_group: int,
    hash_size: int,
) -> Module:
    template_args = make_cpp_args(block_size, page_k, q_per_kv_group, hash_size)
    cache_args = make_cpp_args(block_size, page_k, q_per_kv_group, hash_size)
    return load_jit(
        "prepare_headwise_pages",
        *cache_args,
        cuda_files=["hisparse.cuh"],
        cuda_wrappers=[
            (
                "prepare_headwise_pages_cuda",
                f"prepare_headwise_pages_cuda<{template_args}>",
            )
        ],
    )


def prepare_headwise_pages_cuda(
    top_k_pages: torch.Tensor,
    page_lens: torch.Tensor,
    kv_head_num: int,
    block_size: int = 256,
    hash_size: Optional[int] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-(request, kv_head) page-ID union/dedup for page_size > 1 residency.

    Consumes selected page IDs ``top_k_pages [B, QH, page_k]`` and the per-batch
    active page count ``page_lens [B]`` (``active_page_len = active_len /
    page_size``) and produces deduplicated ``headwise_pages [B, KVH, page_k]``
    (``-1`` padded) plus ``headwise_page_lens [B, KVH]`` (unique page count). The
    union key is the request-local logical page ID; duplicate pages across the
    q-heads of a kv group collapse to one entry, and ``-1`` padding is ignored.
    """
    if top_k_pages.dim() != 3:
        raise ValueError(f"top_k_pages must be [B, QH, page_k], got {top_k_pages.shape}")
    if top_k_pages.dtype != torch.int32:
        raise ValueError(f"top_k_pages must be torch.int32, got {top_k_pages.dtype}")

    batch_size, q_head_num, page_k = top_k_pages.shape
    if q_head_num % kv_head_num != 0:
        raise ValueError(f"Q heads {q_head_num} not divisible by KV heads {kv_head_num}")
    if page_lens.shape[0] != batch_size:
        raise ValueError("page_lens must be [B]")

    q_per_kv_group = q_head_num // kv_head_num
    if hash_size is None:
        hash_size = 1
        while hash_size < page_k * 2:
            hash_size *= 2

    headwise_pages = torch.empty(
        (batch_size, kv_head_num, page_k),
        dtype=torch.int32,
        device=top_k_pages.device,
    )
    headwise_page_lens = torch.empty(
        (batch_size, kv_head_num),
        dtype=torch.int32,
        device=top_k_pages.device,
    )

    module = _jit_prepare_headwise_pages_module(
        block_size=block_size,
        page_k=page_k,
        q_per_kv_group=q_per_kv_group,
        hash_size=hash_size,
    )
    module.prepare_headwise_pages_cuda(
        top_k_pages.contiguous(),
        page_lens.contiguous(),
        headwise_pages,
        headwise_page_lens,
    )
    return headwise_pages, headwise_page_lens


@functools.cache
def _jit_prepare_headwise_tokens_module(
    block_size: int,
    num_top_k: int,
    q_per_kv_group: int,
    hash_size: int,
) -> Module:
    template_args = make_cpp_args(block_size, num_top_k, q_per_kv_group, hash_size)
    cache_args = make_cpp_args(block_size, num_top_k, q_per_kv_group, hash_size)
    return load_jit(
        "prepare_headwise_tokens",
        *cache_args,
        cuda_files=["hisparse.cuh"],
        cuda_wrappers=[
            (
                "prepare_headwise_tokens_cuda",
                f"prepare_headwise_tokens_cuda<{template_args}>",
            )
        ],
    )


def prepare_headwise_tokens_cuda(
    top_k_result: torch.Tensor,
    req_pool_indices: torch.Tensor,
    sparse_lens: torch.Tensor,
    req_to_host_pool: torch.Tensor,
    kv_head_num: int,
    block_size: int = 256,
    hash_size: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Prepare [B, KVH, K] deduplicated tokens with a hash-based CUDA union.

    This is the CUDA counterpart of the Python/Torch prepare step before
    head-wise MHA HiSparse swap-in.
    """
    if top_k_result.dim() != 3:
        raise ValueError(f"top_k_result must be [B, QH, K], got {top_k_result.shape}")
    if top_k_result.dtype != torch.int32:
        raise ValueError(f"top_k_result must be torch.int32, got {top_k_result.dtype}")
    if req_to_host_pool.dtype != torch.int64:
        raise ValueError(f"req_to_host_pool must be torch.int64, got {req_to_host_pool.dtype}")

    batch_size, q_head_num, num_top_k = top_k_result.shape
    if q_head_num % kv_head_num != 0:
        raise ValueError(f"Q heads {q_head_num} not divisible by KV heads {kv_head_num}")
    if req_pool_indices.shape != sparse_lens.shape:
        raise ValueError("req_pool_indices, sparse_lens must all be [B]")

    q_per_kv_group = q_head_num // kv_head_num
    if hash_size is None:
        hash_size = 1
        while hash_size < q_per_kv_group * num_top_k * 2:
            hash_size *= 2

    headwise_tokens = torch.empty(
        (batch_size, kv_head_num, num_top_k),
        dtype=torch.int32,
        device=top_k_result.device,
    )
    missing_count = torch.empty(
        (batch_size, kv_head_num),
        dtype=torch.int32,
        device=top_k_result.device,
    )

    module = _jit_prepare_headwise_tokens_module(
        block_size=block_size,
        num_top_k=num_top_k,
        q_per_kv_group=q_per_kv_group,
        hash_size=hash_size,
    )
    module.prepare_headwise_tokens_cuda(
        top_k_result.contiguous(),
        req_pool_indices.contiguous(),
        sparse_lens.contiguous(),
        req_to_host_pool,
        headwise_tokens,
        missing_count,
    )
    return headwise_tokens, missing_count
