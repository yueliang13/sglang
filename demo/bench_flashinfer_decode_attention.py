import argparse

import torch
from flashinfer import BatchDecodeWithPagedKVCacheWrapper


class FakeTokenToKVPool:
    def __init__(self, k: torch.Tensor, v: torch.Tensor):
        self.k = k
        self.v = v

    def get_kv_buffer(self, layer_id: int):
        return self.k, self.v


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


def make_wrapper(
    kv_indices: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    dtype: torch.dtype,
    device: str,
):
    workspace = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device=device)
    wrapper = BatchDecodeWithPagedKVCacheWrapper(workspace, kv_layout="NHD")

    seq_len = kv_indices.numel()
    kv_indptr = torch.tensor([0, seq_len], dtype=torch.int32, device=device)
    kv_last_page_len = torch.ones(1, dtype=torch.int32, device=device)

    wrapper.begin_forward(
        kv_indptr,
        kv_indices,
        kv_last_page_len,
        num_q_heads,
        num_kv_heads,
        head_dim,
        1,
        data_type=dtype,
        q_data_type=dtype,
        non_blocking=True,
    )
    return wrapper


def make_sparse_three_segment_indices(args, device: str) -> torch.Tensor:
    sink = torch.arange(
        args.sink_start,
        args.sink_start + args.sink_len,
        dtype=torch.int32,
        device=device,
    )
    recent = torch.arange(
        args.recent_start,
        args.recent_start + args.recent_len,
        dtype=torch.int32,
        device=device,
    )

    if args.topk_pattern == "contiguous":
        topk = torch.arange(
            args.topk_start,
            args.topk_start + args.topk_len,
            dtype=torch.int32,
            device=device,
        )
    elif args.topk_pattern == "strided":
        topk = args.topk_start + torch.arange(
            args.topk_len, dtype=torch.int32, device=device
        ) * args.topk_stride
    else:
        gen = torch.Generator(device=device)
        gen.manual_seed(args.seed)
        candidates = torch.randperm(args.full_len, generator=gen, device=device).to(
            torch.int32
        )
        mask = (
            (candidates < args.sink_start)
            | (candidates >= args.sink_start + args.sink_len)
        ) & (
            (candidates < args.recent_start)
            | (candidates >= args.recent_start + args.recent_len)
        )
        topk = candidates[mask][: args.topk_len]

    sparse_indices = torch.cat([sink, topk, recent])
    if sparse_indices.numel() != args.sink_len + args.topk_len + args.recent_len:
        raise ValueError("Not enough sparse indices were generated.")
    if int(sparse_indices.max().item()) >= args.full_len:
        raise ValueError("Sparse indices exceed --full-len.")
    return sparse_indices


def run_case(
    name: str,
    kv_indices: torch.Tensor,
    q: torch.Tensor,
    token_to_kv_pool: FakeTokenToKVPool,
    args,
) -> float:
    wrapper = make_wrapper(
        kv_indices=kv_indices,
        num_q_heads=args.num_q_heads,
        num_kv_heads=args.num_kv_heads,
        head_dim=args.head_dim,
        dtype=q.dtype,
        device=q.device,
    )

    def run_forward():
        q_view = q.contiguous().view(-1, args.num_q_heads, args.head_dim)
        kv_buffer = token_to_kv_pool.get_kv_buffer(args.layer_id)
        return wrapper.forward(
            q_view,
            kv_buffer,
            sm_scale=args.sm_scale,
        )

    ms = benchmark_cuda(run_forward, warmup=args.warmup, iters=args.iters)
    print(f"{name}: seq_len={kv_indices.numel()} attention_ms={ms:.6f}")
    return ms


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--full-len", type=int, default=32768)
    parser.add_argument("--sink-len", type=int, default=16)
    parser.add_argument("--topk-len", type=int, default=256)
    parser.add_argument("--recent-len", type=int, default=2)
    parser.add_argument("--sink-start", type=int, default=16)
    parser.add_argument("--topk-start", type=int, default=32)
    parser.add_argument("--topk-stride", type=int, default=4)
    parser.add_argument(
        "--topk-pattern",
        choices=["contiguous", "strided", "random"],
        default="strided",
    )
    parser.add_argument("--recent-start", type=int, default=300)
    parser.add_argument("--num-q-heads", type=int, default=32)
    parser.add_argument("--num-kv-heads", type=int, default=8)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--dtype", choices=["float16", "bfloat16"], default="bfloat16")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--sm-scale", type=float, default=None)
    parser.add_argument("--layer-id", type=int, default=0)
    args = parser.parse_args()

    device = "cuda"
    dtype = torch.float16 if args.dtype == "float16" else torch.bfloat16
    torch.manual_seed(args.seed)

    q = torch.randn(
        1,
        args.num_q_heads,
        args.head_dim,
        device=device,
        dtype=dtype,
    )
    k = torch.randn(
        args.full_len,
        args.num_kv_heads,
        args.head_dim,
        device=device,
        dtype=dtype,
    )
    v = torch.randn_like(k)
    token_to_kv_pool = FakeTokenToKVPool(k, v)

    baseline_indices = torch.arange(args.full_len, dtype=torch.int32, device=device)
    sparse_indices = make_sparse_three_segment_indices(args, device)

    print(
        "FlashInfer decode attention benchmark "
        f"q_heads={args.num_q_heads} kv_heads={args.num_kv_heads} "
        f"head_dim={args.head_dim} dtype={dtype} warmup={args.warmup} iters={args.iters}"
    )
    print(
        "sparse_segments: "
        f"sink={args.sink_len} topk={args.topk_len} recent={args.recent_len} "
        f"total={sparse_indices.numel()} topk_pattern={args.topk_pattern}"
    )
    sparse_diffs = sparse_indices[1:] - sparse_indices[:-1]
    print(
        "sparse_indices: "
        f"values_contiguous={bool(torch.all(sparse_diffs == 1).item())} "
        f"min={int(sparse_indices.min().item())} max={int(sparse_indices.max().item())} "
        f"head={sparse_indices[:16].cpu().tolist()} "
        f"tail={sparse_indices[-16:].cpu().tolist()}"
    )
    full_ms = run_case("baseline_full", baseline_indices, q, token_to_kv_pool, args)
    sparse_ms = run_case("sparse_three_segment", sparse_indices, q, token_to_kv_pool, args)
    print(f"ratio_sparse_over_full={sparse_ms / full_ms:.6f}")
    print(f"speedup_full_over_sparse={full_ms / sparse_ms:.6f}x")


if __name__ == "__main__":
    main()
