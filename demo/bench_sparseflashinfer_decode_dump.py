import argparse
import glob
import os

import torch
from flashinfer import BatchDecodeWithPagedKVCacheWrapper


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


def make_wrapper(payload, kv_indices, kv_indptr, kv_last_page_len, device):
    workspace = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device=device)
    wrapper = BatchDecodeWithPagedKVCacheWrapper(workspace, kv_layout="NHD")
    wrapper.begin_forward(
        kv_indptr,
        kv_indices,
        kv_last_page_len,
        int(payload["num_q_heads"]),
        int(payload["num_kv_heads"]),
        int(payload["head_dim"]),
        1,
        data_type=payload["q"].dtype,
        q_data_type=payload["q"].dtype,
        non_blocking=True,
    )
    return wrapper


def load_case(path: str, mode: str, device: str):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    q = payload["q"].to(device, non_blocking=True)
    selected_k = payload["selected_k"].to(device, non_blocking=True)
    selected_v = payload["selected_v"].to(device, non_blocking=True)

    if mode == "compact":
        kv_indices = torch.arange(
            selected_k.shape[0], dtype=torch.int32, device=device
        )
        kv_buffer = (selected_k.contiguous(), selected_v.contiguous())
    elif mode == "full-shaped":
        original_kv_indices = payload["kv_indices"].to(device, non_blocking=True)
        k_buffer = torch.empty(payload["k_shape"], dtype=selected_k.dtype, device=device)
        v_buffer = torch.empty(payload["v_shape"], dtype=selected_v.dtype, device=device)
        k_buffer.index_copy_(0, original_kv_indices.to(torch.long), selected_k)
        v_buffer.index_copy_(0, original_kv_indices.to(torch.long), selected_v)
        kv_indices = original_kv_indices.to(torch.int32)
        kv_buffer = (k_buffer, v_buffer)
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    kv_indptr = payload["kv_indptr"].to(device, non_blocking=True)
    if mode == "compact":
        kv_indptr = torch.tensor(
            [0, selected_k.shape[0]], dtype=torch.int32, device=device
        )
    kv_last_page_len = payload["kv_last_page_len"].to(device, non_blocking=True)
    wrapper = make_wrapper(payload, kv_indices, kv_indptr, kv_last_page_len, device)
    return payload, q, kv_buffer, wrapper, kv_indices


def run_layer(path: str, args) -> float:
    payload, q, kv_buffer, wrapper, kv_indices = load_case(
        path, args.mode, args.device
    )

    def run_forward():
        return wrapper.forward(
            q,
            kv_buffer,
            sm_scale=payload["sm_scale"],
            logits_soft_cap=payload["logits_soft_cap"],
            k_scale=payload["k_scale"],
            v_scale=payload["v_scale"],
        )

    ms = benchmark_cuda(run_forward, args.warmup, args.iters)
    diffs = kv_indices[1:] - kv_indices[:-1]
    values_contiguous = bool(kv_indices.numel() <= 1 or torch.all(diffs == 1).item())
    print(
        f"layer={payload['layer_id']} mode={args.mode} "
        f"kv_entries={kv_indices.numel()} values_contiguous={values_contiguous} "
        f"min={int(kv_indices.min().item())} max={int(kv_indices.max().item())} "
        f"attention_ms={ms:.6f}"
    )
    return ms


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dump-dir", required=True)
    parser.add_argument("--mode", choices=["compact", "full-shaped"], default="compact")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=100)
    args = parser.parse_args()

    paths = sorted(glob.glob(os.path.join(args.dump_dir, "layer_*.pt")))
    if not paths:
        raise FileNotFoundError(f"No layer_*.pt files found in {args.dump_dir}")

    print(
        "SparseFlashInfer decode dump benchmark "
        f"layers={len(paths)} mode={args.mode} warmup={args.warmup} iters={args.iters}"
    )
    times = [run_layer(path, args) for path in paths]
    print(f"avg_attention_ms={sum(times) / len(times):.6f}")
    print(f"max_attention_ms={max(times):.6f}")
    print(f"min_attention_ms={min(times):.6f}")


if __name__ == "__main__":
    main()
