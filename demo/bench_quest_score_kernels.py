import argparse
import os
import sys

import torch


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
QUEST_ROOT = os.path.join(REPO_ROOT, "Quest")
if QUEST_ROOT not in sys.path:
    sys.path.insert(0, QUEST_ROOT)

from sglang.srt.mem_cache.sparsity.algorithms.quest_headwise_tilelang_kernel import (
    is_quest_headwise_score_available,
    quest_headwise_score,
)


def benchmark_cuda(fn, warmup: int, iters: int) -> float:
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


def import_quest_kernels():
    try:
        import quest._kernels as quest_kernels
    except Exception as exc:
        raise RuntimeError(
            "Quest extension is not importable. Build/install Quest ops first, "
            "for example from Quest/quest/ops according to its setup.sh/CMake flow."
        ) from exc
    return quest_kernels


def make_inputs(args):
    dtype = torch.float16 if args.dtype == "float16" else torch.bfloat16
    device = "cuda"
    torch.manual_seed(args.seed)

    if args.q_heads != args.kv_heads:
        raise ValueError(
            "This benchmark uses Quest MaxPossibleSampleWithPagedKVCache in its "
            "num_heads path, so set --q-heads equal to --kv-heads."
        )

    q = torch.randn(
        args.batch_size,
        args.q_heads,
        args.head_dim,
        device=device,
        dtype=dtype,
    )
    page_k_min = torch.randn(
        args.total_pages,
        args.kv_heads,
        args.head_dim,
        device=device,
        dtype=dtype,
    )
    page_k_max = torch.randn_like(page_k_min)
    page_k_min, page_k_max = torch.minimum(page_k_min, page_k_max), torch.maximum(
        page_k_min, page_k_max
    )

    candidate_pages = torch.stack(
        [
            torch.randperm(args.total_pages, device=device, dtype=torch.int32)[
                : args.candidate_pages
            ]
            for _ in range(args.batch_size)
        ]
    ).contiguous()
    candidate_page_lens = torch.full(
        (args.batch_size,),
        args.candidate_pages,
        dtype=torch.int32,
        device=device,
    )
    return q, page_k_min, page_k_max, candidate_pages, candidate_page_lens


def make_quest_metadata(page_k_min, page_k_max, candidate_pages):
    # MaxPossibleSampleWithPagedKVCache scores every paged-KV entry. Use
    # page_size=1, so each entry corresponds to one Quest page representation.
    batch_size, candidate_pages_num = candidate_pages.shape
    total_pages, num_heads, head_dim = page_k_min.shape
    dummy_page = total_pages

    metadata_data = torch.empty(
        total_pages + 1,
        2,
        1,
        num_heads,
        head_dim,
        dtype=page_k_min.dtype,
        device=page_k_min.device,
    )
    metadata_data[:total_pages, 0, 0] = page_k_max
    metadata_data[:total_pages, 1, 0] = page_k_min
    metadata_data[dummy_page].zero_()

    dummy = torch.full(
        (batch_size, 1), dummy_page, dtype=torch.int32, device=candidate_pages.device
    )
    metadata_indices = torch.cat([candidate_pages.to(torch.int32), dummy], dim=1)
    metadata_indices = metadata_indices.reshape(-1).contiguous()
    metadata_indptr = (
        torch.arange(
            batch_size + 1,
            dtype=torch.int32,
            device=candidate_pages.device,
        )
        * (candidate_pages_num + 1)
    )
    metadata_last_page_len = 1
    metadata_last_page_idx = dummy_page
    layout_nhd = 0
    return (
        metadata_data,
        metadata_indices,
        metadata_indptr,
        metadata_last_page_len,
        metadata_last_page_idx,
        layout_nhd,
    )


def run_tilelang(q, page_k_min, page_k_max, candidate_pages, candidate_page_lens):
    return quest_headwise_score(
        q,
        page_k_min,
        page_k_max,
        candidate_pages,
        candidate_page_lens,
    )


def run_quest_max_possible(quest_kernels, q, metadata):
    (
        metadata_data,
        metadata_indices,
        metadata_indptr,
        metadata_last_page_len,
        metadata_last_page_idx,
        layout_nhd,
    ) = metadata
    batch_size, q_heads, _ = q.shape
    pages_per_batch = metadata_indptr[1].item() - metadata_indptr[0].item() - 1
    out = torch.empty(
        (batch_size, q_heads, pages_per_batch),
        dtype=q.dtype,
        device=q.device,
    )
    for b in range(batch_size):
        quest_kernels.estimate_attn_score(
            q[b : b + 1],
            out[b],
            metadata_data,
            metadata_indices[
                metadata_indptr[b].item() : metadata_indptr[b + 1].item()
            ],
            torch.tensor(
                [0, pages_per_batch + 1], dtype=torch.int32, device=q.device
            ),
            metadata_last_page_len,
            metadata_last_page_idx,
            layout_nhd,
        )
    return out


class QuestMaxPossibleRunner:
    def __init__(self, quest_kernels, q, metadata):
        (
            self.metadata_data,
            self.metadata_indices,
            self.metadata_indptr,
            self.metadata_last_page_len,
            self.metadata_last_page_idx,
            self.layout_nhd,
        ) = metadata
        self.quest_kernels = quest_kernels
        self.q = q
        batch_size, q_heads, _ = q.shape
        self.pages_per_batch = (
            int(self.metadata_indptr[1].item()) - int(self.metadata_indptr[0].item()) - 1
        )
        self.out = torch.empty(
            (batch_size, q_heads, self.pages_per_batch),
            dtype=q.dtype,
            device=q.device,
        )
        self.metadata_indptr_slices = []
        self.metadata_indices_slices = []
        for b in range(batch_size):
            start = int(self.metadata_indptr[b].item())
            end = int(self.metadata_indptr[b + 1].item())
            self.metadata_indices_slices.append(self.metadata_indices[start:end])
            self.metadata_indptr_slices.append(
                torch.tensor(
                    [0, self.pages_per_batch + 1],
                    dtype=torch.int32,
                    device=q.device,
                )
            )

    def __call__(self):
        for b in range(self.q.shape[0]):
            self.quest_kernels.estimate_attn_score(
                self.q[b : b + 1],
                self.out[b],
                self.metadata_data,
                self.metadata_indices_slices[b],
                self.metadata_indptr_slices[b],
                self.metadata_last_page_len,
                self.metadata_last_page_idx,
                self.layout_nhd,
            )
        return self.out


def make_fused_metadata(page_k_min, page_k_max, candidate_pages):
    # The fused op consumes per-request metadata [B, P, 2, 1, KVH, D] with
    # idx 0 = k_max, idx 1 = k_min (same packing as estimate_attn_score_fixed).
    idx = candidate_pages.long()  # [B, P]
    gathered_max = page_k_max[idx]  # [B, P, KVH, D]
    gathered_min = page_k_min[idx]
    batch_size, candidate_pages_num = candidate_pages.shape
    _, kv_heads, head_dim = page_k_min.shape
    metadata_data = torch.empty(
        batch_size,
        candidate_pages_num,
        2,
        1,
        kv_heads,
        head_dim,
        dtype=page_k_min.dtype,
        device=page_k_min.device,
    )
    metadata_data[:, :, 0, 0] = gathered_max
    metadata_data[:, :, 1, 0] = gathered_min
    return metadata_data.contiguous()


class FusedSelectRunner:
    """Times the fused score + top-k + page->token op end to end."""

    def __init__(
        self,
        quest_kernels,
        q,
        metadata_data,
        candidate_page_lens,
        page_size,
        topk_pages,
    ):
        self.quest_kernels = quest_kernels
        self.q = q
        self.metadata_data = metadata_data
        self.page_size = int(page_size)
        self.topk_pages = int(topk_pages)

        batch_size, q_heads, _ = q.shape
        candidate_pages_num = metadata_data.shape[1]
        device = q.device
        self.candidate_page_lens = candidate_page_lens.to(torch.int32).contiguous()
        # No sink offset in this microbenchmark.
        self.candidate_start_pages = torch.zeros(
            batch_size, dtype=torch.int32, device=device
        )
        # Keep every selected token in range so nothing is masked by seq_lens.
        self.seq_lens = torch.full(
            (batch_size,),
            candidate_pages_num * self.page_size,
            dtype=torch.int32,
            device=device,
        )
        # Full top-k token budget.
        self.sparse_lens = torch.full(
            (batch_size,),
            self.topk_pages * self.page_size,
            dtype=torch.int32,
            device=device,
        )
        self.out = torch.empty(
            (batch_size, q_heads, self.topk_pages * self.page_size),
            dtype=torch.int32,
            device=device,
        )

    def __call__(self):
        self.quest_kernels.quest_headwise_select_tokens(
            self.q,
            self.metadata_data,
            self.candidate_page_lens,
            self.candidate_start_pages,
            self.seq_lens,
            self.sparse_lens,
            self.out,
            self.page_size,
            self.topk_pages,
        )
        return self.out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--q-heads", type=int, default=8)
    parser.add_argument("--kv-heads", type=int, default=8)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--total-pages", type=int, default=4096)
    parser.add_argument("--candidate-pages", type=int, default=120)
    parser.add_argument("--page-size", type=int, default=16)
    parser.add_argument("--topk-pages", type=int, default=64)
    parser.add_argument("--dtype", choices=["float16", "bfloat16"], default="bfloat16")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    os.environ.setdefault("SGLANG_ENABLE_TILELANG_QUEST_HEADWISE_SCORE", "1")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required.")
    if not is_quest_headwise_score_available():
        raise RuntimeError(
            "TileLang quest_headwise_score is not available. Set "
            "SGLANG_ENABLE_TILELANG_QUEST_HEADWISE_SCORE=1 and ensure TileLang works."
        )

    quest_kernels = import_quest_kernels()
    q, page_k_min, page_k_max, candidate_pages, candidate_page_lens = make_inputs(args)
    metadata = make_quest_metadata(page_k_min, page_k_max, candidate_pages)
    quest_runner = QuestMaxPossibleRunner(quest_kernels, q, metadata)

    tilelang_out = run_tilelang(
        q, page_k_min, page_k_max, candidate_pages, candidate_page_lens
    )
    quest_out = quest_runner()
    max_diff = (tilelang_out.to(torch.float32) - quest_out.to(torch.float32)).abs().max()

    quest_ms = benchmark_cuda(
        quest_runner,
        args.warmup,
        args.iters,
    )

    tilelang_ms = benchmark_cuda(
        lambda: run_tilelang(
            q, page_k_min, page_k_max, candidate_pages, candidate_page_lens
        ),
        args.warmup,
        args.iters,
    )

    # Fused score + top-k + page->token op (does strictly more work than the
    # score-only kernels above: it also selects top-k pages and expands them into
    # request-local token positions in a single launch).
    fused_ms = None
    fused_err = None
    try:
        fused_metadata = make_fused_metadata(page_k_min, page_k_max, candidate_pages)
        fused_runner = FusedSelectRunner(
            quest_kernels,
            q,
            fused_metadata,
            candidate_page_lens,
            args.page_size,
            args.topk_pages,
        )
        fused_runner()  # warmup / build sanity
        fused_ms = benchmark_cuda(fused_runner, args.warmup, args.iters)
    except Exception as exc:  # e.g. op not built, or out-of-target config
        fused_err = exc

    print(
        "Quest score kernel benchmark "
        f"B={args.batch_size} H={args.q_heads} D={args.head_dim} "
        f"total_pages={args.total_pages} candidate_pages={args.candidate_pages} "
        f"page_size={args.page_size} topk_pages={args.topk_pages} "
        f"dtype={q.dtype} warmup={args.warmup} iters={args.iters}"
    )
    print(f"max_abs_diff={float(max_diff.item()):.6f}")
    print(f"tilelang_quest_headwise_score_ms={tilelang_ms:.6f}")
    print(f"quest_max_possible_ms={quest_ms:.6f}")
    print(f"speedup_tilelang_over_quest={quest_ms / tilelang_ms:.6f}x")
    if fused_ms is not None:
        print(f"fused_select_tokens_ms={fused_ms:.6f}")
        print(f"speedup_fused_over_tilelang_score={tilelang_ms / fused_ms:.6f}x")
    else:
        print(f"fused_select_tokens_ms=unavailable ({fused_err})")


if __name__ == "__main__":
    main()
