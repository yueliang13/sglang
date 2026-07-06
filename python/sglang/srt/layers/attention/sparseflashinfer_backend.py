from __future__ import annotations

"""
Support different attention backends.
Now there are two backends: FlashInfer and Triton.
FlashInfer is faster and Triton is easier to customize.
Each backend supports two operators: extend (i.e. prefill with cached prefix) and decode.
"""

import logging
import os
from dataclasses import dataclass
from enum import Enum, auto
from functools import partial
from typing import TYPE_CHECKING, Callable, List, Optional, Union

import torch

try:
    from sglang.jit_kernel.headwise_pages_to_tokens import headwise_pages_to_tokens
except Exception:
    headwise_pages_to_tokens = None

from sglang.jit_kernel.hisparse import (
    FUSED_PAGE_SUPPORTED_PAGE_SIZES,
    fused_page_residency_swap_in_mha,
    load_headwise_cache_to_device_buffer_mha,
    prepare_headwise_pages_cuda,
    prepare_headwise_tokens_cuda,
    residency_swap_in_mha,
    residency_swap_in_pages_mha,
)
from sglang.kernel_api_logging import debug_kernel_api
from sglang.srt.compilation.piecewise_context_manager import is_in_piecewise_cuda_graph
from sglang.srt.dllm.config import DllmConfig
from sglang.srt.environ import envs
from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
from sglang.srt.layers.attention.utils import create_flashinfer_kv_indices_triton
from sglang.srt.layers.dp_attention import get_attention_tp_size
from sglang.srt.layers.radix_attention import AttentionType
from sglang.srt.mem_cache.swa_memory_pool import SWATokenToKVPoolAllocator
from sglang.srt.mem_cache.sparsity.core.algorithm_runtime import (
    SparseAlgorithmRuntime,
)
try:
    from sglang.srt.mem_cache.sparsity.algorithms.quest_headwise_tilelang_kernel import (
        quest_headwise_score,
    )
except Exception:
    quest_headwise_score = None

try:
    import quest._kernels as quest_kernels
except Exception:
    quest_kernels = None

from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode
from sglang.srt.speculative.spec_info import SpecInput
from sglang.srt.utils import (
    get_int_env_var,
    is_flashinfer_available,
    is_sm100_supported,
    next_power_of_2,
)

if TYPE_CHECKING:
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.model_executor.model_runner import ModelRunner

logger = logging.getLogger(__name__)

if envs.SGLANG_ENABLE_TORCH_COMPILE.get():
    torch._logging.set_logs(dynamo=logging.ERROR)
    torch._dynamo.config.suppress_errors = True


if is_flashinfer_available():
    from flashinfer import (
        BatchDecodeWithPagedKVCacheWrapper,
        BatchPrefillWithPagedKVCacheWrapper,
        BatchPrefillWithRaggedKVCacheWrapper,
        fast_decode_plan,
    )
    from flashinfer.cascade import merge_state


class WrapperDispatch(Enum):
    SLIDING_WINDOW = auto()
    CROSS_ATTENTION = auto()


@dataclass
class MultiItemScoringParams:
    """Parameters for multi-item scoring in attention computation.

    Used when processing sequences with multiple items separated by delimiters,
    where each item needs specific attention patterns that respect item boundaries.

    Attributes:
        prefix_len_ptr: A uint32 1D tensor indicating the prefix length of each prompt.
                       The tensor size is equal to the batch size.
        token_pos_in_items_ptr: A uint16 1D tensor indicating the token position of each item
                               starting from 0 (delimiter) for each item. For batch size > 1,
                               sequences are concatenated with zero padding to ensure same length.
        token_pos_in_items_len: Zero padding length for token_pos_in_items_ptr to handle
                               batch_size > 1 case. Defines the padded length for each sequence.
        max_item_len_ptr: A uint16 tensor containing the max token length of all items
                         for each prompt in the batch.

    """

    prefix_len_ptr: Optional[torch.Tensor] = None
    token_pos_in_items_ptr: Optional[torch.Tensor] = None
    token_pos_in_items_len: int = 0
    max_item_len_ptr: Optional[torch.Tensor] = None

    def is_enabled(self) -> bool:
        """Check if multi-item scoring is enabled."""
        return self.prefix_len_ptr is not None


@dataclass
class DecodeMetadata:
    decode_wrappers: List[BatchDecodeWithPagedKVCacheWrapper]


@dataclass
class PrefillMetadata:
    prefill_wrappers: List[BatchPrefillWithPagedKVCacheWrapper]
    use_ragged: bool
    extend_no_prefix: bool
    multi_item_params: Optional[MultiItemScoringParams] = None


# Reuse this workspace buffer across all flashinfer wrappers
global_workspace_buffer = None

# Use as a fast path to override the indptr in flashinfer's plan function
# This is used to remove some host-to-device copy overhead.
global_override_indptr_cpu = None


class SparseFlashInferAttnBackend(AttentionBackend):
    """FlashInfer attention backend with sparse KV selection support."""

    def __init__(
        self,
        model_runner: ModelRunner,
        skip_prefill: bool = False,
        kv_indptr_buf: Optional[torch.Tensor] = None,
        kv_last_page_len_buf: Optional[torch.Tensor] = None,
        init_new_workspace: bool = False,
    ):
        super().__init__()
        self.prefill_backend = "fa2"
        self.decode_backend = "fa2"

        # Store multi-item scoring flag for efficient access
        self.enable_mis = model_runner.server_args.enable_mis

        # FIXME: remove dllm workarounds from flashinfer
        self.dllm_config = DllmConfig.from_server_args(model_runner.server_args)
        self.is_dllm_model = self.dllm_config is not None

        # Parse constants
        self.decode_use_tensor_cores = should_use_tensor_core(
            kv_cache_dtype=model_runner.kv_cache_dtype,
            num_attention_heads=model_runner.model_config.num_attention_heads
            // get_attention_tp_size(),
            num_kv_heads=model_runner.model_config.get_num_kv_heads(
                get_attention_tp_size()
            ),
        )
        self.max_context_len = model_runner.model_config.context_len
        self.skip_prefill = skip_prefill
        self.is_multimodal = model_runner.model_config.is_multimodal
        assert not (
            model_runner.sliding_window_size is not None
            and model_runner.model_config.is_encoder_decoder
        ), "Sliding window and cross attention are not supported together"

        if model_runner.sliding_window_size is not None:
            self.num_wrappers = 2
            self.dispatch_reason = WrapperDispatch.SLIDING_WINDOW
        elif model_runner.model_config.is_encoder_decoder:
            self.num_wrappers = 2
            self.dispatch_reason = WrapperDispatch.CROSS_ATTENTION
        else:
            self.num_wrappers = 1
            self.dispatch_reason = None

        # Qwen2/Qwen3 models require higher flashinfer workspace size
        if (
            "Qwen2ForCausalLM" in model_runner.model_config.hf_config.architectures
            or "Qwen3ForCausalLM" in model_runner.model_config.hf_config.architectures
            or "MiMoForCausalLM" in model_runner.model_config.hf_config.architectures
            or "Qwen3VLForConditionalGeneration"
            in model_runner.model_config.hf_config.architectures
            or "Qwen3VLMoeForConditionalGeneration"
            in model_runner.model_config.hf_config.architectures
        ):
            envs.SGLANG_FLASHINFER_WORKSPACE_SIZE.set(512 * 1024 * 1024)

        # When deterministic inference is enabled, tensor cores should be used for decode
        # Also set split tile sizes for prefill and decode from environment variables, and disable kv split for cuda graph
        # More information can be found here: https://github.com/flashinfer-ai/flashinfer/pull/1675
        self.enable_deterministic = (
            model_runner.server_args.enable_deterministic_inference
        )
        self.prefill_split_tile_size = None
        self.decode_split_tile_size = None
        self.disable_cuda_graph_kv_split = False
        if self.enable_deterministic:
            self.decode_use_tensor_cores = True
            self.prefill_split_tile_size = get_int_env_var(
                "SGLANG_FLASHINFER_PREFILL_SPLIT_TILE_SIZE", 4096
            )
            self.decode_split_tile_size = get_int_env_var(
                "SGLANG_FLASHINFER_DECODE_SPLIT_TILE_SIZE", 2048
            )
            self.disable_cuda_graph_kv_split = True
            envs.SGLANG_FLASHINFER_WORKSPACE_SIZE.set(2048 * 1024 * 1024)

        self.use_paged = envs.SGLANG_FLASHINFER_USE_PAGED.get()

        # Allocate buffers
        global global_workspace_buffer
        if global_workspace_buffer is None:
            # different from flashinfer zero_init_global_workspace_buffer
            global_workspace_size = envs.SGLANG_FLASHINFER_WORKSPACE_SIZE.get()
            global_workspace_buffer = torch.empty(
                global_workspace_size,
                dtype=torch.uint8,
                device=model_runner.device,
            )
        if init_new_workspace:
            self.workspace_buffer = torch.empty(
                envs.SGLANG_FLASHINFER_WORKSPACE_SIZE.get(),
                dtype=torch.uint8,
                device=model_runner.device,
            )
        else:
            self.workspace_buffer = global_workspace_buffer
        max_bs = model_runner.req_to_token_pool.size
        self.max_bs = max_bs
        if kv_indptr_buf is None:
            self.kv_indptr = [
                torch.zeros(
                    (max_bs + 1,), dtype=torch.int32, device=model_runner.device
                )
                for _ in range(self.num_wrappers)
            ]
        else:
            assert self.num_wrappers == 1
            self.kv_indptr = [kv_indptr_buf]

        if kv_last_page_len_buf is None:
            self.kv_last_page_len = torch.ones(
                (max_bs,), dtype=torch.int32, device=model_runner.device
            )
        else:
            assert self.num_wrappers == 1
            self.kv_last_page_len = kv_last_page_len_buf

        if not self.skip_prefill:
            self.qo_indptr = [
                torch.zeros(
                    (max_bs + 1,), dtype=torch.int32, device=model_runner.device
                )
                for _ in range(self.num_wrappers)
            ]

        fmha_backend = "auto"
        if is_sm100_supported():
            # Disable CUTLASS backend when piecewise cuda graph is enabled
            # due to TMA descriptor initialization issues on B200
            if not model_runner.server_args.disable_piecewise_cuda_graph:
                logger.warning(
                    "CUTLASS backend is disabled when piecewise cuda graph is enabled "
                    "due to TMA descriptor initialization issues on B200. "
                    "Using auto backend instead for stability."
                )
            else:
                fmha_backend = "cutlass"
        self.prefill_wrapper_ragged = BatchPrefillWithRaggedKVCacheWrapper(
            self.workspace_buffer, "NHD", backend=fmha_backend
        )

        # Two wrappers: one for sliding window attention and one for full attention.
        # Using two wrappers is unnecessary in the current PR, but are prepared for future PRs
        self.prefill_wrappers_paged = []
        self.prefill_wrappers_verify = []
        self.decode_wrappers = []
        for _ in range(self.num_wrappers):
            if not skip_prefill:
                self.prefill_wrappers_paged.append(
                    BatchPrefillWithPagedKVCacheWrapper(
                        self.workspace_buffer,
                        "NHD",
                        backend=self.prefill_backend,
                    )
                )
                self.prefill_wrappers_verify.append(
                    BatchPrefillWithPagedKVCacheWrapper(
                        self.workspace_buffer,
                        "NHD",
                        backend=self.prefill_backend,
                    )
                )
            self.decode_wrappers.append(
                BatchDecodeWithPagedKVCacheWrapper(
                    self.workspace_buffer,
                    "NHD",
                    backend=self.decode_backend,
                    use_tensor_cores=self.decode_use_tensor_cores,
                )
            )

        # Create indices updater
        if not skip_prefill:
            self.indices_updater_prefill = SparseFlashInferIndicesUpdaterPrefill(
                model_runner, self
            )  # for verify
        self.indices_updater_decode = SparseFlashInferIndicesUpdaterDecode(
            model_runner, self
        )

        # Other metadata
        self.forward_metadata: Union[PrefillMetadata, DecodeMetadata] = None
        self.sparse_decode_lens: Optional[torch.Tensor] = None
        self.sparse_prefill_lens: Optional[torch.Tensor] = None
        self.sparse_sink_lens: Optional[torch.Tensor] = None
        self.sparse_fixed_device_locs: Optional[torch.Tensor] = None
        self.last_decode_kv_indptr: Optional[torch.Tensor] = None
        self.last_decode_kv_indices: Optional[torch.Tensor] = None
        self.last_decode_kv_last_page_len: Optional[torch.Tensor] = None
        self.sparse_algorithm_runtime = SparseAlgorithmRuntime(
            model_runner=model_runner,
            token_to_kv_pool=model_runner.token_to_kv_pool,
            req_to_token_pool=model_runner.req_to_token_pool,
            start_layer=model_runner.start_layer,
            end_layer=model_runner.end_layer,
        )
        self.headwise_packed_optimal = bool(
            self.sparse_algorithm_runtime.config.sparse_extra_config.get(
                "optimal", True
            )
        )
        self.quest_score_buffer: Optional[torch.Tensor] = None
        self.quest_token_buffer: Optional[torch.Tensor] = None
        # Persistent int32 length buffers + their current sliced views. The
        # seq_lens/sparse_lens int32 conversion is hoisted here (once per decode
        # step) instead of being repeated on every per-layer fused top-k call.
        self._sparse_prefill_lens_i32_buf: Optional[torch.Tensor] = None
        self._sparse_decode_lens_i32_buf: Optional[torch.Tensor] = None
        self.sparse_prefill_lens_i32: Optional[torch.Tensor] = None
        self.sparse_decode_lens_i32: Optional[torch.Tensor] = None
        if (
            self.sparse_algorithm_runtime.enabled
            and self.sparse_algorithm_runtime.config.algorithm == "quest_headwise"
        ):
            max_q_heads = (
                model_runner.model_config.num_attention_heads
                // get_attention_tp_size()
            )
            max_candidate_pages = max(
                self.sparse_algorithm_runtime.config.top_k
                // self.sparse_algorithm_runtime.config.page_size,
                1,
            )
            self.quest_score_buffer = torch.empty(
                (max_bs, max_q_heads, max_candidate_pages),
                dtype=model_runner.dtype,
                device=model_runner.device,
            )
            # Preallocated, CUDA-graph-safe output for the fused top-k op. Width is
            # token_k = topk_pages * page_size; sliced per decode step.
            topk_pages = max_candidate_pages
            token_k = topk_pages * self.sparse_algorithm_runtime.config.page_size
            self.quest_token_buffer = torch.empty(
                (max_bs, max_q_heads, token_k),
                dtype=torch.int32,
                device=model_runner.device,
            )
            # Preallocated selected-page-id output for page-level (page_size > 1)
            # residency: [max_bs, max_q_heads, topk_pages], sliced per decode step.
            # Populated by the fused Quest op's optional page output and consumed
            # by the page-wise union + page residency swap-in.
            self.quest_page_buffer = torch.empty(
                (max_bs, max_q_heads, topk_pages),
                dtype=torch.int32,
                device=model_runner.device,
            )
            # Preallocated [1] int32 "number of real requests" for the fused page
            # residency kernel. Filled in place (no alloc) each step so the fused
            # swap-in path allocates nothing on the hot path (CUDA-graph safe).
            self._fused_num_real_reqs = torch.zeros(
                1, dtype=torch.int32, device=model_runner.device
            )
            self._sparse_prefill_lens_i32_buf = torch.empty(
                (max_bs,), dtype=torch.int32, device=model_runner.device
            )
            self._sparse_decode_lens_i32_buf = torch.empty(
                (max_bs,), dtype=torch.int32, device=model_runner.device
            )

        self.decode_cuda_graph_metadata = {}
        self.prefill_cuda_graph_metadata = {}  # For verify
        self.draft_extend_cuda_graph_metadata = {}  # For draft extend

    def request_finished(self, req_pool_idx: int):
        self.sparse_algorithm_runtime.request_finished(req_pool_idx)

    def _maybe_dump_decode_attention_input(
        self,
        *,
        layer: RadixAttention,
        q_view: torch.Tensor,
        kv_buffer: tuple[torch.Tensor, torch.Tensor],
    ) -> None:
        dump_dir = os.environ.get("SGLANG_DUMP_SPARSEFLASHINFER_DECODE")
        if not dump_dir:
            return
        if self.last_decode_kv_indptr is None or self.last_decode_kv_indices is None:
            return

        os.makedirs(dump_dir, exist_ok=True)
        kv_indptr = self.last_decode_kv_indptr.detach()
        kv_indices = self.last_decode_kv_indices.detach()
        kv_last_page_len = self.last_decode_kv_last_page_len.detach()
        kv_entries = int(kv_indptr[-1].item())
        valid_kv_indices = kv_indices[:kv_entries].to(torch.long)
        k_buffer, v_buffer = kv_buffer

        payload = {
            "layer_id": layer.layer_id,
            "q": q_view.detach().cpu(),
            "selected_k": k_buffer.index_select(0, valid_kv_indices).detach().cpu(),
            "selected_v": v_buffer.index_select(0, valid_kv_indices).detach().cpu(),
            "kv_indices": kv_indices[:kv_entries].detach().cpu(),
            "kv_indptr": kv_indptr.detach().cpu(),
            "kv_last_page_len": kv_last_page_len.detach().cpu(),
            "k_shape": tuple(k_buffer.shape),
            "v_shape": tuple(v_buffer.shape),
            "k_stride": tuple(k_buffer.stride()),
            "v_stride": tuple(v_buffer.stride()),
            "dtype": str(k_buffer.dtype),
            "num_q_heads": layer.tp_q_head_num,
            "num_kv_heads": layer.tp_k_head_num,
            "head_dim": layer.head_dim,
            "sm_scale": layer.scaling,
            "logits_soft_cap": layer.logit_cap,
            "k_scale": layer.k_scale_float,
            "v_scale": layer.v_scale_float,
        }
        path = os.path.join(dump_dir, f"layer_{layer.layer_id:03d}.pt")
        torch.save(payload, path)

    def _process_multi_item_scoring(
        self, forward_batch: ForwardBatch
    ) -> MultiItemScoringParams:
        """Process multi-item scoring tensors for FlashInfer attention.

        This method handles sequences containing multiple "items" separated by delimiter tokens,
        where each item needs specific attention patterns that respect item boundaries.

        The method produces four key tensors for FlashInfer:
        - prefix_len_ptr: uint32 tensor with prefix length for each prompt in batch
        - token_pos_in_items_ptr: uint16 tensor with token positions starting from 0 at delimiters
        - token_pos_in_items_len: padding length for batch processing
        - max_item_len_ptr: uint16 tensor with max item length for each prompt

        Args:
            forward_batch: The forward batch containing input sequences and delimiter info

        Returns:
            MultiItemScoringParams: The processed multi-item scoring parameters

        Examples:
            Following FlashInfer definition: for 3 items of length 3, 2, 4 respectively:
            token_pos_in_items_ptr = [0, 1, 2, 3, 0, 1, 2, 0, 1, 2, 3, 4, 0]

            Case 1: Single sequence
            Text: "What is the capital of France? <delim> London <delim> Paris <delim> Berlin <delim>"
            Tokens: [What, is, the, capital, of, France, ?, <delim>, London, <delim>, Paris, <delim>, Berlin, <delim>]
            Indices: [ 0,   1,  2,   3,      4,  5,     6,   7,     8,      9,     10,    11,    12,     13]
            - prefix_len_ptr: [7] (query length before first delimiter)
            - token_pos_in_items_ptr: [0, 1, 0, 1, 0, 1, 0] (delim=0, London=1, delim=0, Paris=1, delim=0, Berlin=1, delim=0)
            - token_pos_in_items_len: 7 (actual length)
            - max_item_len_ptr: [1] (max item length is 1 token - all options are single tokens)

            Case 2: Batch processing (batch_size=2)
            Sequence 1: 2 items of length 2, 1 → [0, 1, 2, 0, 1, 0] (6 elements)
            Sequence 2: 3 items of length 1, 3, 2 → [0, 1, 0, 1, 2, 3, 0, 1, 2, 0] (10 elements)
            After padding both to length 10:
            - token_pos_in_items_ptr: [0, 1, 2, 0, 1, 0, 0, 0, 0, 0,    0, 1, 0, 1, 2, 3, 0, 1, 2, 0]
            - token_pos_in_items_len: 10 (padded length for batch processing)
            - max_item_len_ptr: [2, 3] (max lengths per sequence)
        """

        if not self.enable_mis or forward_batch.forward_mode == ForwardMode.DECODE:
            return MultiItemScoringParams()

        precomputed_indices = forward_batch.multi_item_delimiter_indices
        if precomputed_indices is None:
            return MultiItemScoringParams()

        prefix_cache_lens = getattr(forward_batch, "extend_prefix_lens_cpu", None)
        extend_seq_lens = getattr(forward_batch, "extend_seq_lens_cpu", None)
        prefix_len_ptr, token_pos_in_items_ptr = [], []
        token_pos_in_items_len = 0
        device = forward_batch.input_ids.device

        # If no extend_seq_lens, treat whole batch as one sequence
        if extend_seq_lens is None or len(extend_seq_lens) <= 1:
            extend_seq_lens = [forward_batch.input_ids.size(0)]

        seq_start = 0
        for i, seq_len in enumerate(extend_seq_lens):
            seq_end = seq_start + seq_len
            delimiter_indices_cpu = precomputed_indices[i]
            if len(delimiter_indices_cpu) == 0:
                seq_start = seq_end
                continue

            first_delim = delimiter_indices_cpu[0].item()  # CPU .item(), no GPU sync
            delimiter_indices = delimiter_indices_cpu.to(device, non_blocking=True)
            prefix_len = first_delim + (
                prefix_cache_lens[i] if prefix_cache_lens is not None else 0
            )
            prefix_len_ptr.append(prefix_len)

            # Compute relative positions within items using searchsorted (no GPU sync).
            #   suffix_range      = [0, 1, 2, 3, 4, ...]
            #   searchsorted      = bucket index for each position
            #   last_delim        = delimiter offset at start of current bucket
            #   pos_within_item   = suffix_range - last_delim
            suffix_len = seq_len - first_delim
            relative_positions = delimiter_indices - first_delim

            suffix_range = torch.arange(suffix_len, dtype=torch.int64, device=device)
            bucket_idx = torch.searchsorted(
                relative_positions, suffix_range, right=True
            )
            last_delim = relative_positions[torch.clamp(bucket_idx - 1, min=0)]
            pos_within_item = suffix_range - last_delim

            token_pos_in_items_ptr.append(pos_within_item.to(torch.uint16))

            forward_batch.positions[seq_start + first_delim : seq_end] = (
                prefix_len + pos_within_item - 1
            )

            seq_start = seq_end

        # Pad token_pos_in_items_ptr for batch processing
        if token_pos_in_items_ptr:
            token_pos_in_items_len = max(t.numel() for t in token_pos_in_items_ptr)
            token_pos_in_items_ptr = [
                torch.cat(
                    [
                        t,
                        torch.zeros(
                            token_pos_in_items_len - t.numel(),
                            dtype=torch.uint16,
                            device=device,
                        ),
                    ]
                )
                for t in token_pos_in_items_ptr
            ]

        if not prefix_len_ptr or not token_pos_in_items_ptr:
            return MultiItemScoringParams()

        return MultiItemScoringParams(
            prefix_len_ptr=torch.tensor(
                prefix_len_ptr, dtype=torch.uint32, device=device
            ),
            token_pos_in_items_ptr=torch.cat(token_pos_in_items_ptr, dim=0),
            token_pos_in_items_len=token_pos_in_items_len & 0xFFFFFFFF,
            max_item_len_ptr=torch.stack(
                [
                    t.to(torch.int32).max().to(torch.uint16)
                    for t in token_pos_in_items_ptr
                ],
                dim=0,
            ),
        )

    def init_forward_metadata(self, forward_batch: ForwardBatch):
        if forward_batch.forward_mode.is_decode_or_idle():
            self.indices_updater_decode.hisparse_coordinator = (
                forward_batch.hisparse_coordinator
            )
            self.indices_updater_decode.update(
                forward_batch.req_pool_indices,
                forward_batch.seq_lens,
                forward_batch.seq_lens_cpu,
                forward_batch.seq_lens_sum,
                decode_wrappers=self.decode_wrappers,
                encoder_lens=forward_batch.encoder_lens,
                spec_info=forward_batch.spec_info,
                fixed_split_size=self.decode_split_tile_size,
                disable_split_kv=False,
            )
            self.forward_metadata = DecodeMetadata(self.decode_wrappers)
        elif forward_batch.forward_mode.is_draft_extend():
            self.indices_updater_prefill.update(
                forward_batch.req_pool_indices,
                forward_batch.seq_lens,
                forward_batch.seq_lens_cpu,
                forward_batch.seq_lens_sum,
                prefix_lens=None,
                prefill_wrappers=self.prefill_wrappers_paged,
                use_ragged=False,
                encoder_lens=forward_batch.encoder_lens,
                spec_info=forward_batch.spec_info,
            )
            self.forward_metadata = PrefillMetadata(
                self.prefill_wrappers_paged, False, False
            )
        elif forward_batch.forward_mode.is_target_verify():
            self.indices_updater_prefill.update(
                forward_batch.req_pool_indices,
                forward_batch.seq_lens,
                forward_batch.seq_lens_cpu,
                forward_batch.seq_lens_sum,
                prefix_lens=None,
                prefill_wrappers=self.prefill_wrappers_verify,
                use_ragged=False,
                encoder_lens=forward_batch.encoder_lens,
                spec_info=forward_batch.spec_info,
            )
            self.forward_metadata = PrefillMetadata(
                self.prefill_wrappers_verify, False, False
            )
        else:
            prefix_lens = forward_batch.extend_prefix_lens

            # Disable ragged wrapper and ensure prefix handling for multimodal and multi-item scoring
            if self.is_multimodal or self.enable_mis:
                # use_ragged = False: Multi-item scoring requires the paged wrapper because:
                # 1. Ragged wrapper doesn't support the specialized multi-item parameters
                #    (prefix_len_ptr, token_pos_in_items_ptr, etc.)
                # 2. Paged wrapper provides better control over attention masking needed
                #    for respecting item boundaries in multi-item sequences
                # 3. Custom masking logic conflicts with ragged wrapper's assumptions
                use_ragged = False
                extend_no_prefix = False
            else:
                use_ragged = (
                    not self.enable_deterministic
                    and not is_in_piecewise_cuda_graph()
                    and not self.use_paged
                )
                extend_no_prefix = not any(forward_batch.extend_prefix_lens_cpu)

            # Process multi-item scoring in attention backend instead of ForwardBatch
            multi_item_params = MultiItemScoringParams()
            if self.enable_mis:
                # Use new backend-specific implementation
                multi_item_params = self._process_multi_item_scoring(forward_batch)

            self.indices_updater_prefill.update(
                forward_batch.req_pool_indices,
                forward_batch.seq_lens,
                forward_batch.seq_lens_cpu,
                forward_batch.seq_lens_sum,
                prefix_lens,
                prefill_wrappers=self.prefill_wrappers_paged,
                use_ragged=use_ragged,
                encoder_lens=forward_batch.encoder_lens,
                spec_info=None,
                fixed_split_size=self.prefill_split_tile_size,
                multi_item_params=multi_item_params,
                cross_attention_custom_mask=forward_batch.cross_attention_custom_mask,
            )
            self.forward_metadata = PrefillMetadata(
                self.prefill_wrappers_paged,
                use_ragged,
                extend_no_prefix,
                multi_item_params,
            )

    def init_cuda_graph_state(
        self,
        max_bs: int,
        max_num_tokens: int,
        kv_indices_buf: Optional[torch.Tensor] = None,
    ):
        if kv_indices_buf is None:
            cuda_graph_kv_indices = torch.zeros(
                (max_num_tokens * self.max_context_len,),
                dtype=torch.int32,
                device="cuda",
            )
        else:
            cuda_graph_kv_indices = kv_indices_buf

        self.cuda_graph_kv_indices = [cuda_graph_kv_indices] + [
            cuda_graph_kv_indices.clone() for _ in range(self.num_wrappers - 1)
        ]

        # Ensure tensors are properly allocated
        for i in range(self.num_wrappers):
            # Force allocation by performing a small operation
            if len(self.cuda_graph_kv_indices[i]) > 0:
                self.cuda_graph_kv_indices[i][0] = 0

        if not self.skip_prefill:
            self.cuda_graph_custom_mask = torch.zeros(
                (max_num_tokens * self.max_context_len),
                dtype=torch.uint8,
                device="cuda",
            )
            self.cuda_graph_qk_indptr = [x.clone() for x in self.kv_indptr]
            self.cuda_graph_qo_indptr = [x.clone() for x in self.kv_indptr]

    def init_forward_metadata_capture_cuda_graph(
        self,
        bs: int,
        num_tokens: int,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        encoder_lens: Optional[torch.Tensor],
        forward_mode: ForwardMode,
        spec_info: Optional[SpecInput],
    ):
        if forward_mode.is_decode_or_idle():
            raise RuntimeError(
                "SparseFlashInfer with HiSparse does not support CUDA Graph. "
                "Please use --disable-cuda-graph."
            )
            decode_wrappers = []
            for i in range(self.num_wrappers):
                decode_wrappers.append(
                    BatchDecodeWithPagedKVCacheWrapper(
                        self.workspace_buffer,
                        "NHD",
                        backend=self.decode_backend,
                        use_cuda_graph=True,
                        use_tensor_cores=self.decode_use_tensor_cores,
                        paged_kv_indptr_buffer=self.kv_indptr[i][: num_tokens + 1],
                        paged_kv_indices_buffer=self.cuda_graph_kv_indices[i],
                        paged_kv_last_page_len_buffer=self.kv_last_page_len[
                            :num_tokens
                        ],
                    )
                )
            seq_lens_sum = seq_lens.sum().item()
            self.indices_updater_decode.update(
                req_pool_indices,
                seq_lens,
                seq_lens.cpu(),  # may add a little overhead in capture stage
                seq_lens_sum,
                decode_wrappers=decode_wrappers,
                encoder_lens=encoder_lens,
                spec_info=spec_info,
                fixed_split_size=None,
                disable_split_kv=self.disable_cuda_graph_kv_split,
            )
            self.decode_cuda_graph_metadata[bs] = decode_wrappers
            self.forward_metadata = DecodeMetadata(decode_wrappers)
            for i in range(self.num_wrappers):
                decode_wrappers[i].begin_forward = partial(
                    fast_decode_plan, decode_wrappers[i]
                )
        elif forward_mode.is_target_verify():
            # FlashInfer's prefill wrapper decides mask mode based on whether
            # `custom_mask_buf` is initialized (not whether a custom mask is provided).
            # For cases like DFLASH draft (ENCODER_ONLY / non-causal) we do NOT use a
            # custom mask, so we must avoid initializing `custom_mask_buf`, otherwise
            # FlashInfer will treat the (zero) buffer as a real mask and block attention.
            use_custom_mask = (
                spec_info is not None
                and getattr(spec_info, "custom_mask", None) is not None
            )
            prefill_wrappers = []
            for i in range(self.num_wrappers):
                wrapper_kwargs = {}
                if use_custom_mask:
                    wrapper_kwargs = {
                        "custom_mask_buf": self.cuda_graph_custom_mask,
                        "mask_indptr_buf": self.cuda_graph_qk_indptr[i][: bs + 1],
                    }

                prefill_wrappers.append(
                    BatchPrefillWithPagedKVCacheWrapper(
                        self.workspace_buffer,
                        "NHD",
                        use_cuda_graph=True,
                        backend=self.prefill_backend,
                        qo_indptr_buf=self.cuda_graph_qo_indptr[i][: bs + 1],
                        paged_kv_indptr_buf=self.kv_indptr[i][: bs + 1],
                        paged_kv_indices_buf=self.cuda_graph_kv_indices[i],
                        paged_kv_last_page_len_buf=self.kv_last_page_len[:bs],
                        **wrapper_kwargs,
                    )
                )
            seq_lens_sum = seq_lens.sum().item()
            self.indices_updater_prefill.update(
                req_pool_indices,
                seq_lens,
                seq_lens.cpu(),  # may add a little overhead in capture stage
                seq_lens_sum,
                prefix_lens=None,
                prefill_wrappers=prefill_wrappers,
                use_ragged=False,
                encoder_lens=encoder_lens,
                spec_info=spec_info,
            )
            self.prefill_cuda_graph_metadata[bs] = prefill_wrappers
            self.forward_metadata = PrefillMetadata(prefill_wrappers, False, False)
        elif forward_mode.is_draft_extend():
            prefill_wrappers = []
            for i in range(self.num_wrappers):
                prefill_wrappers.append(
                    BatchPrefillWithPagedKVCacheWrapper(
                        self.workspace_buffer,
                        "NHD",
                        backend=self.prefill_backend,
                        use_cuda_graph=True,
                        qo_indptr_buf=self.cuda_graph_qo_indptr[i][: bs + 1],
                        paged_kv_indptr_buf=self.kv_indptr[i][: bs + 1],
                        paged_kv_indices_buf=self.cuda_graph_kv_indices[i],
                        paged_kv_last_page_len_buf=self.kv_last_page_len[:bs],
                    )
                )

            seq_lens_sum = seq_lens.sum().item()
            self.indices_updater_prefill.update(
                req_pool_indices,
                seq_lens,
                seq_lens.cpu(),  # may add a little overhead in capture stage
                seq_lens_sum,
                prefix_lens=None,
                prefill_wrappers=prefill_wrappers,
                use_ragged=False,
                encoder_lens=encoder_lens,
                spec_info=spec_info,
            )
            self.prefill_cuda_graph_metadata[bs] = prefill_wrappers
            self.forward_metadata = PrefillMetadata(prefill_wrappers, False, False)
        elif forward_mode.is_dllm_extend():
            prefill_wrappers = []
            for i in range(self.num_wrappers):
                prefill_wrappers.append(
                    BatchPrefillWithPagedKVCacheWrapper(
                        self.workspace_buffer,
                        "NHD",
                        backend=self.prefill_backend,
                        use_cuda_graph=True,
                        qo_indptr_buf=self.cuda_graph_qo_indptr[i][: bs + 1],
                        paged_kv_indptr_buf=self.kv_indptr[i][: bs + 1],
                        paged_kv_indices_buf=self.cuda_graph_kv_indices[i],
                        paged_kv_last_page_len_buf=self.kv_last_page_len[:bs],
                    )
                )
            seq_lens_sum = seq_lens.sum().item()
            self.indices_updater_prefill.update(
                req_pool_indices,
                seq_lens,
                seq_lens.cpu(),  # may add a little overhead in capture stage
                seq_lens_sum,
                prefix_lens=seq_lens - self.dllm_config.block_size,
                prefill_wrappers=prefill_wrappers,
                use_ragged=not self.use_paged,
                encoder_lens=encoder_lens,
                spec_info=None,
            )
            self.prefill_cuda_graph_metadata[bs] = prefill_wrappers
            self.forward_metadata = PrefillMetadata(prefill_wrappers, True, False)
        else:
            raise ValueError(f"Invalid mode: {forward_mode=}")

    def init_forward_metadata_replay_cuda_graph(
        self,
        bs: int,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        seq_lens_sum: int,
        encoder_lens: Optional[torch.Tensor],
        forward_mode: ForwardMode,
        spec_info: Optional[SpecInput],
        seq_lens_cpu: Optional[torch.Tensor],
    ):
        if forward_mode.is_decode_or_idle():
            raise RuntimeError(
                "SparseFlashInfer with HiSparse does not support CUDA Graph. "
                "Please use --disable-cuda-graph."
            )
            self.indices_updater_decode.update(
                req_pool_indices[:bs],
                seq_lens[:bs],
                seq_lens_cpu[:bs] if seq_lens_cpu is not None else None,
                seq_lens_sum,
                decode_wrappers=self.decode_cuda_graph_metadata[bs],
                encoder_lens=encoder_lens[:bs] if encoder_lens is not None else None,
                spec_info=spec_info,
                fixed_split_size=None,
                disable_split_kv=self.disable_cuda_graph_kv_split,
            )
        elif forward_mode.is_target_verify():
            self.indices_updater_prefill.update(
                req_pool_indices[:bs],
                seq_lens[:bs],
                seq_lens_cpu[:bs] if seq_lens_cpu is not None else None,
                seq_lens_sum,
                prefix_lens=None,
                prefill_wrappers=self.prefill_cuda_graph_metadata[bs],
                use_ragged=False,
                encoder_lens=encoder_lens[:bs] if encoder_lens is not None else None,
                spec_info=spec_info,
            )
        elif forward_mode.is_draft_extend():
            self.indices_updater_prefill.update(
                req_pool_indices[:bs],
                seq_lens[:bs],
                seq_lens_cpu[:bs] if seq_lens_cpu is not None else None,
                seq_lens_sum,
                prefix_lens=None,
                prefill_wrappers=self.prefill_cuda_graph_metadata[bs],
                use_ragged=False,
                encoder_lens=encoder_lens[:bs] if encoder_lens is not None else None,
                spec_info=spec_info,
            )
        elif forward_mode.is_dllm_extend():
            self.indices_updater_prefill.update(
                req_pool_indices[:bs],
                seq_lens[:bs],
                seq_lens_cpu[:bs] if seq_lens_cpu is not None else None,
                seq_lens_sum,
                prefix_lens=seq_lens - self.dllm_config.block_size,
                prefill_wrappers=self.prefill_cuda_graph_metadata[bs],
                use_ragged=not self.use_paged,
                encoder_lens=encoder_lens[:bs] if encoder_lens is not None else None,
                spec_info=None,
            )
        else:
            raise ValueError("Invalid forward mode")

    def get_cuda_graph_seq_len_fill_value(self):
        return 1

    @debug_kernel_api
    def forward_extend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache=True,
    ):
        prefill_wrapper_paged = self.forward_metadata.prefill_wrappers[
            self._get_wrapper_idx(layer)
        ]
        cache_loc = (
            forward_batch.out_cache_loc
            if not layer.is_cross_attention
            else forward_batch.encoder_out_cache_loc
        )

        logits_soft_cap = layer.logit_cap

        q = q.contiguous()
        if not self.forward_metadata.use_ragged:
            if k is not None:
                assert v is not None
                if save_kv_cache:
                    forward_batch.token_to_kv_pool.set_kv_buffer(
                        layer, cache_loc, k, v, layer.k_scale, layer.v_scale
                    )

            causal = (
                not layer.is_cross_attention
                and layer.attn_type != AttentionType.ENCODER_ONLY
            )
            o = prefill_wrapper_paged.forward(
                q.view(-1, layer.tp_q_head_num, layer.head_dim),
                forward_batch.token_to_kv_pool.get_kv_buffer(layer.layer_id),
                causal=causal,
                sm_scale=layer.scaling,
                # Disable sliding window attention for multi-item scoring:
                # - Sliding window could cut across item boundaries, breaking semantic coherence
                # - Multi-item sequences need full attention to properly handle delimiter tokens
                # - Specialized multi-item parameters (prefix_len_ptr, token_pos_in_items_ptr)
                #   provide more precise attention control than simple sliding windows
                # - Item-aware masking takes precedence over window-based masking
                window_left=(
                    layer.sliding_window_size
                    if not (
                        self.forward_metadata.multi_item_params
                        and self.forward_metadata.multi_item_params.is_enabled()
                    )
                    else -1
                ),
                logits_soft_cap=logits_soft_cap,
                # Must use _float to avoid device-to-host copy that breaks cuda graph capture.
                k_scale=layer.k_scale_float,
                v_scale=layer.v_scale_float,
            )
        else:
            # If `k`/`v` are not explicitly provided, fall back to the KV cache stored in
            # `forward_batch.token_to_kv_pool` for this layer. This enables attention over
            # previously cached context without re-materializing KV tensors (e.g., the
            # IQuestLoopCoder path uses token_to_kv_pool as the KV source).
            if k is None and v is None:
                k = forward_batch.token_to_kv_pool.get_kv_buffer(layer.layer_id)[0]
                v = forward_batch.token_to_kv_pool.get_kv_buffer(layer.layer_id)[1]
            causal = True
            if (
                layer.is_cross_attention
                or layer.attn_type == AttentionType.ENCODER_ONLY
            ):
                causal = False
            if not self.is_dllm_model and layer.attn_type == AttentionType.ENCODER_ONLY:
                save_kv_cache = False

            if self.forward_metadata.extend_no_prefix:
                # NOTE: FlashInfer currently has limitations with head_dim = 32 or other dimensions
                # The FlashInfer head_dim limitation itself is tracked here:
                # https://github.com/flashinfer-ai/flashinfer/issues/1048
                o = self.prefill_wrapper_ragged.forward(
                    q.view(-1, layer.tp_q_head_num, layer.head_dim),
                    k.view(-1, layer.tp_k_head_num, layer.head_dim),
                    v.view(-1, layer.tp_v_head_num, layer.head_dim),
                    causal=causal,
                    sm_scale=layer.scaling,
                    logits_soft_cap=logits_soft_cap,
                )

            else:
                o1, s1 = self.prefill_wrapper_ragged.forward_return_lse(
                    q.view(-1, layer.tp_q_head_num, layer.head_dim),
                    k.view(-1, layer.tp_k_head_num, layer.head_dim),
                    v.view(-1, layer.tp_v_head_num, layer.head_dim),
                    causal=causal,
                    sm_scale=layer.scaling,
                    logits_soft_cap=logits_soft_cap,
                )
                o2, s2 = prefill_wrapper_paged.forward_return_lse(
                    q.view(-1, layer.tp_q_head_num, layer.head_dim),
                    forward_batch.token_to_kv_pool.get_kv_buffer(layer.layer_id),
                    causal=False,
                    sm_scale=layer.scaling,
                    logits_soft_cap=logits_soft_cap,
                )

                o, _ = merge_state(o1, s1, o2, s2)

            if save_kv_cache:
                forward_batch.token_to_kv_pool.set_kv_buffer(
                    layer, cache_loc, k, v, layer.k_scale, layer.v_scale
                )

        self.sparse_algorithm_runtime.update_representations(
            layer=layer,
            forward_batch=forward_batch,
            k_buffer=forward_batch.token_to_kv_pool.get_key_buffer(layer.layer_id),
        )
        return o.view(-1, layer.tp_q_head_num * layer.head_dim)

    @debug_kernel_api
    def forward_decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache=True,
    ):
        profile_events = [
            torch.cuda.Event(enable_timing=True) for _ in range(5)
        ]
        profile_events[0].record()

        decode_wrapper = self.forward_metadata.decode_wrappers[
            self._get_wrapper_idx(layer)
        ]
        cache_loc = (
            forward_batch.out_cache_loc
            if not layer.is_cross_attention
            else forward_batch.encoder_out_cache_loc
        )

        if k is not None:
            assert v is not None
            if save_kv_cache:
                forward_batch.token_to_kv_pool.set_kv_buffer(
                    layer, cache_loc, k, v, layer.k_scale, layer.v_scale
                )

        coordinator = forward_batch.hisparse_coordinator
        if coordinator is None:
            raise RuntimeError(
                "SparseFlashInfer decode requires a HiSparse coordinator."
            )
        # if (
        #     self.sparse_decode_lens is None
        #     or self.sparse_prefill_lens is None
        #     or self.sparse_sink_lens is None
        #     or self.sparse_fixed_device_locs is None
        # ):
        #     raise RuntimeError("SparseFlashInfer fixed KV slots are not initialized.")

        profile_events[1].record()
        # 默认前提会全部需要稀疏，并且长度默认是满足TopK约束
        top_k_result = self._select_top_k_token_positions_fused_quest_headwise(
            q=q,
            seq_lens=self.sparse_prefill_lens,
            start_lens=self.sparse_sink_lens,
            sparse_lens=self.sparse_decode_lens,
            layer=layer,
            forward_batch=forward_batch,
        )
        # else:
        #     top_k_result = None
        profile_events[2].record()
        # swap_stats = {}
        swap_stats = self._swap_in_layer_to_fixed_slots(
            coordinator=coordinator,
            req_pool_indices=forward_batch.req_pool_indices,
            seq_lens=forward_batch.seq_lens,
            sparse_lens=self.sparse_decode_lens,
            top_k_result=top_k_result,
            fixed_device_locs=self.sparse_fixed_device_locs,
            layer_id=layer.layer_id,
        )

        # for batch_idx, req_pool_idx in enumerate(
        #     forward_batch.req_pool_indices.tolist()
        # ):
        #     sink_count = int(self.sparse_sink_lens[batch_idx].item())
        #     topk_count = int(self.sparse_decode_lens[batch_idx].item())
        #     prefill_count = int(self.sparse_prefill_lens[batch_idx].item())
        #     seq_count = int(forward_batch.seq_lens[batch_idx].item())
        #     recent_count = max(seq_count - prefill_count, 0)
        #     attention_count = sink_count + topk_count + recent_count
        #     logger.error(
        #         "MHA HiSparse attention length summary: layer=%d req_pool_idx=%d "
        #         "attention_sink=%d attention_topk=%d attention_recent=%d "
        #         "attention_total=%d",
        #         layer.layer_id,
        #         int(req_pool_idx),
        #         sink_count,
        #         topk_count,
        #         recent_count,
        #         attention_count,
        #     )

        post_swap_events = [
            torch.cuda.Event(enable_timing=True) for _ in range(3)
        ]
        post_swap_events[0].record()
        torch.cuda.synchronize()
        post_swap_events[1].record()
        kv_buffer = forward_batch.token_to_kv_pool.get_kv_buffer(layer.layer_id)
        post_swap_events[2].record()
        # logger.error(
        #     "MHA HiSparse KV buffer metadata: layer=%d k_shape=%s k_stride=%s "
        #     "k_dtype=%s v_shape=%s v_stride=%s v_dtype=%s",
        #     layer.layer_id,
        #     tuple(kv_buffer[0].shape),
        #     kv_buffer[0].stride(),
        #     kv_buffer[0].dtype,
        #     tuple(kv_buffer[1].shape),
        #     kv_buffer[1].stride(),
        #     kv_buffer[1].dtype,
        # )
        profile_events[3].record()
        # Call the wrapped function
        q_view = q.contiguous().view(-1, layer.tp_q_head_num, layer.head_dim)
        # self._maybe_dump_decode_attention_input(
        #     layer=layer,
        #     q_view=q_view,
        #     kv_buffer=kv_buffer,
        # )
        o = decode_wrapper.forward(
            q_view,
            kv_buffer,
            sm_scale=layer.scaling,
            logits_soft_cap=layer.logit_cap,
            # Must use _float to avoid device-to-host copy that breaks cuda graph capture.
            k_scale=layer.k_scale_float,
            v_scale=layer.v_scale_float,
        )
        profile_events[4].record()
        profile_events[4].synchronize()
        post_swap_events[2].synchronize()

        set_kv_ms = profile_events[0].elapsed_time(profile_events[1])
        top_k_ms = profile_events[1].elapsed_time(profile_events[2])
        swap_in_ms = profile_events[2].elapsed_time(profile_events[3])
        attention_ms = profile_events[3].elapsed_time(profile_events[4])
        total_ms = profile_events[0].elapsed_time(profile_events[4])
        post_swap_sync_ms = post_swap_events[0].elapsed_time(post_swap_events[1])
        post_swap_get_kv_ms = post_swap_events[1].elapsed_time(post_swap_events[2])
        post_swap_total_ms = post_swap_events[0].elapsed_time(post_swap_events[2])
        logger.error(
            "MHA HiSparse forward_decode profile: layer=%d set_kv_ms=%.3f "
            "top_k_ms=%.3f swap_in_ms=%.3f attention_ms=%.3f total_ms=%.3f",
            layer.layer_id,
            set_kv_ms,
            top_k_ms,
            swap_in_ms,
            attention_ms,
            total_ms,
        )
        logger.error(
            "MHA HiSparse post-swap profile: layer=%d sync_ms=%.3f "
            "get_kv_buffer_ms=%.3f total_ms=%.3f",
            layer.layer_id,
            post_swap_sync_ms,
            post_swap_get_kv_ms,
            post_swap_total_ms,
        )

        return o.view(-1, layer.tp_q_head_num * layer.head_dim)

    def _select_top_k_token_positions_fused_quest_headwise(
        self,
        q: torch.Tensor,
        seq_lens: torch.Tensor,
        start_lens: torch.Tensor,
        sparse_lens: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
    ) -> Optional[torch.Tensor]:
        runtime = self.sparse_algorithm_runtime
        # if (
        #     not runtime.enabled
        #     or runtime.config.algorithm != "quest_headwise"
        #     or headwise_pages_to_tokens is None
        # ):
        #     return None

        algorithm = runtime.algorithm
        # if (
        #     getattr(algorithm, "cached_candidate_pages", None) is None
        #     or getattr(algorithm, "cached_candidate_page_lens", None) is None
        #     or getattr(algorithm, "cached_candidate_start_pages", None) is None
        # ):
        #     return None

        req_pool_indices = forward_batch.req_pool_indices
        q_view = q.view(-1, layer.tp_q_head_num, layer.head_dim)

        page_size = runtime.config.page_size
        topk_pages = algorithm.topk_pages
        token_k = topk_pages * page_size
        batch_size, q_head_num = q_view.shape[0], q_view.shape[1]
        top_k_result = self.quest_token_buffer[
            :batch_size, :q_head_num, :token_k
        ]
        # For page_size > 1 residency we also expose the selected page ids so the
        # downstream union/residency stays at page granularity. The buffer is
        # sliced (CUDA-graph-safe, preallocated) and passed as the fused op's
        # optional page output; page_size == 1 keeps the token-only path.
        if page_size > 1:
            top_k_pages = self.quest_page_buffer[
                :batch_size, :q_head_num, :topk_pages
            ]
        else:
            top_k_pages = None
        self.quest_page_result = top_k_pages

        # The int32 seq_lens/sparse_lens are hoisted to once-per-decode-step
        # persistent views built alongside sparse_decode_lens. Fail fast (no host
        # sync) if they are missing or sized for a different batch, so a stale/
        # unbuilt view can never be silently consumed by the kernel.
        seq_lens_i32 = self.sparse_prefill_lens_i32
        sparse_lens_i32 = self.sparse_decode_lens_i32
        if (
            seq_lens_i32 is None
            or sparse_lens_i32 is None
            or seq_lens_i32.shape[0] != batch_size
            or sparse_lens_i32.shape[0] != batch_size
        ):
            raise RuntimeError(
                "Hoisted int32 sparse length views are not built for this decode "
                f"step (batch_size={batch_size}); sparse decode metadata must be "
                "prepared each step before the fused Quest top-k call."
            )

        # Single fused kernel over the FULL per-layer caches: the kernel resolves
        # req = req_pool_indices[b] internally, so no per-layer metadata gather, no
        # per-layer candidate gather, and no per-layer int32 cast happen here.
        # seq_lens/sparse_lens were converted to int32 once per decode step into
        # self.sparse_prefill_lens_i32 / self.sparse_decode_lens_i32.
        quest_kernels.quest_headwise_select_tokens(
            q_view,
            algorithm.cached_quest_metadata_data[layer.layer_id],
            algorithm.cached_candidate_page_lens,
            algorithm.cached_candidate_start_pages,
            req_pool_indices,
            seq_lens_i32,
            sparse_lens_i32,
            top_k_result,
            page_size,
            topk_pages,
            top_k_pages,
        )
        return top_k_result

    # TODO: implement kernel
    def _swap_in_layer_to_fixed_slots(
        self,
        coordinator,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        sparse_lens: torch.Tensor,
        top_k_result: torch.Tensor,
        fixed_device_locs: torch.Tensor,
        layer_id: int,
    ) -> dict[int, dict[str, int]]:
        """Load one layer's selected host KV into plan-stable device slots."""
        profile_events = [torch.cuda.Event(enable_timing=True) for _ in range(6)]
        profile_events[0].record()

        host_k = coordinator.mem_pool_host.k_buffer[layer_id]
        host_v = coordinator.mem_pool_host.v_buffer[layer_id]
        device_k = coordinator.mem_pool_device.k_buffer[layer_id]
        device_v = coordinator.mem_pool_device.v_buffer[layer_id]
        kv_head_num = device_k.shape[1]

        if top_k_result.dim() == 2:
            top_k_result = top_k_result.unsqueeze(1).expand(-1, kv_head_num, -1)
        elif top_k_result.dim() != 3:
            raise ValueError(
                f"Unsupported Top-K shape for swap-in: {top_k_result.shape}"
            )

        q_head_num = top_k_result.shape[1]
        if q_head_num % kv_head_num != 0:
            raise ValueError(
                f"Q heads {q_head_num} not divisible by KV heads {kv_head_num}"
            )
        q_per_kv_group = q_head_num // kv_head_num
        swap_stats = {}
        batch_size = len(req_pool_indices)
        num_top_k = top_k_result.shape[-1]
        for batch_idx in range(batch_size):
            req_idx = int(req_pool_indices[batch_idx].item())
            selected_count = int(sparse_lens[batch_idx].item())
            req_stats = {
                "topk_slots": selected_count,
                "selected_head_values": 0,
                "h2d_head_values": 0,
                "d2d_head_values": 0,
            }
            swap_stats[req_idx] = req_stats

        def prepare_headwise_tokens_for_token_path():
            try:
                headwise_tokens, missing_count = prepare_headwise_tokens_cuda(
                    top_k_result=top_k_result.to(torch.int32).contiguous(),
                    req_pool_indices=req_pool_indices,
                    sparse_lens=sparse_lens,
                    req_to_host_pool=coordinator.req_to_host_pool,
                    kv_head_num=kv_head_num,
                    block_size=256,
                )
            except Exception as exc:
                logger.error(
                    "MHA HiSparse CUDA prepare failed, falling back to torch prepare: "
                    "layer=%d error=%s",
                    layer_id,
                    exc,
                )
                headwise_tokens = self._prepare_headwise_tokens_torch(
                    coordinator=coordinator,
                    req_pool_indices=req_pool_indices,
                    sparse_lens=sparse_lens,
                    top_k_result=top_k_result,
                    kv_head_num=kv_head_num,
                    q_per_kv_group=q_per_kv_group,
                    layer_id=layer_id,
                )
                missing_count = None

            if missing_count is not None and torch.any(missing_count > 0):
                bad_pos = torch.nonzero(missing_count > 0, as_tuple=False)[:16]
                bad_values = missing_count[
                    bad_pos[:, 0], bad_pos[:, 1]
                ].detach().cpu().tolist()
                raise RuntimeError(
                    "Selected Top-K KV is not available in the host pool: "
                    f"layer={layer_id} bad_positions={bad_pos.tolist()} "
                    f"missing_count={bad_values}"
                )

            kv_pool_size = int(coordinator.mem_pool_device.size)
            for batch_idx in range(batch_size):
                req_idx = int(req_pool_indices[batch_idx].item())
                selected_count = int(sparse_lens[batch_idx].item())
                selected_head_tokens = headwise_tokens[batch_idx, :, :selected_count]
                if torch.any(selected_head_tokens < 0):
                    bad_pos = torch.nonzero(
                        selected_head_tokens < 0, as_tuple=False
                    )[:16]
                    raise RuntimeError(
                        "MHA HiSparse swap-in did not fill all fixed Top-K slots: "
                        f"layer={layer_id} req_pool_idx={req_idx} "
                        f"selected_count={selected_count} bad_positions={bad_pos.tolist()}"
                    )
                selected_device_locs = fixed_device_locs[
                    batch_idx, :, :selected_count
                ]
                invalid_device_locs = (selected_device_locs <= 0) | (
                    selected_device_locs >= kv_pool_size
                )
                if torch.any(invalid_device_locs):
                    bad_pos = torch.nonzero(invalid_device_locs, as_tuple=False)[:16]
                    bad_values = selected_device_locs[
                        bad_pos[:, 0], bad_pos[:, 1]
                    ].detach().cpu().tolist()
                    raise RuntimeError(
                        "MHA HiSparse swap-in has invalid fixed device slots: "
                        f"layer={layer_id} req_pool_idx={req_idx} "
                        f"kv_pool_size={kv_pool_size} bad_positions={bad_pos.tolist()} "
                        f"bad_values={bad_values}"
                    )

            return headwise_tokens

        item_size_bytes = host_k.shape[-1] * host_k.element_size()
        residency_skip_enabled = getattr(
            coordinator, "residency_skip_enabled", False
        )
        page_size = self.sparse_algorithm_runtime.config.page_size
        profile_events[1].record()
        if residency_skip_enabled and page_size > 1:
            # Page-level residency (page_size > 1): keep page identity through the
            # union and set diff, expanding each miss page to its page_size token
            # copies inside the kernel. active_len is page-aligned per the
            # all-pages-full precondition (a fail-fast guard lives in
            # call_begin_forward); active_page_len = active_len / page_size is a
            # pure device op (no host sync, CUDA-graph safe). top_k_pages is the
            # per-step selected-page slice stashed by the fused select.
            top_k_pages = getattr(self, "quest_page_result", None)
            if top_k_pages is None:
                raise RuntimeError(
                    "Page-level residency requires selected page ids, but "
                    "quest_page_result is not set for this decode step."
                )
            top_k_pages = top_k_pages.to(torch.int32).contiguous()
            topk_page_num = num_top_k // page_size
            active_page_lens = sparse_lens // page_size
            resident_pages_layer = coordinator.req_fixed_topk_resident_pages[layer_id]
            counters = getattr(coordinator, "residency_counters", None)
            if page_size in FUSED_PAGE_SUPPORTED_PAGE_SIZES:
                # Fused single-kernel page residency: in-kernel q->kv union +
                # set-diff + full-page copy, dropping the prepare_headwise_pages
                # launch and the headwise_pages/headwise_page_lens tensors. The
                # preallocated num_real_reqs is filled in place (no hot-path
                # allocation), keeping the path CUDA-graph capturable.
                q_head_num = top_k_pages.shape[1]
                q_per_kv = q_head_num // kv_head_num
                self._fused_num_real_reqs.fill_(top_k_pages.shape[0])
                profile_events[2].record()
                fused_page_residency_swap_in_mha(
                    top_k_pages=top_k_pages,
                    resident_pages=resident_pages_layer,
                    host_cache_locs=coordinator.req_to_host_pool,
                    fixed_device_locs=fixed_device_locs,
                    host_cache_k=host_k,
                    host_cache_v=host_v,
                    device_buffer_k=device_k,
                    device_buffer_v=device_v,
                    req_pool_indices=req_pool_indices,
                    seq_lens=seq_lens,
                    active_page_lens=active_page_lens,
                    item_size_bytes=item_size_bytes,
                    page_k=topk_page_num,
                    page_size=page_size,
                    q_per_kv=q_per_kv,
                    counters=counters,
                    num_real_reqs=self._fused_num_real_reqs,
                )
            else:
                # Fallback to the two-stage oracle for page_size values the fused
                # kernel is not compiled for.
                headwise_pages, headwise_page_lens = prepare_headwise_pages_cuda(
                    top_k_pages=top_k_pages,
                    page_lens=active_page_lens,
                    kv_head_num=kv_head_num,
                )
                profile_events[2].record()
                residency_swap_in_pages_mha(
                    new_pages=headwise_pages,
                    resident_pages=resident_pages_layer,
                    host_cache_locs=coordinator.req_to_host_pool,
                    fixed_device_locs=fixed_device_locs,
                    host_cache_k=host_k,
                    host_cache_v=host_v,
                    device_buffer_k=device_k,
                    device_buffer_v=device_v,
                    req_pool_indices=req_pool_indices,
                    seq_lens=seq_lens,
                    active_page_lens=active_page_lens,
                    item_size_bytes=item_size_bytes,
                    page_k=topk_page_num,
                    page_size=page_size,
                    counters=counters,
                )
            profile_events[3].record()
        elif residency_skip_enabled:
            # Token-level residency (page_size == 1): the already-verified path.
            headwise_tokens = prepare_headwise_tokens_for_token_path()
            profile_events[2].record()
            residency_swap_in_mha(
                new_tokens=headwise_tokens,
                resident_tokens=coordinator.req_fixed_topk_resident_token_positions[
                    layer_id
                ],
                host_cache_locs=coordinator.req_to_host_pool,
                fixed_device_locs=fixed_device_locs,
                host_cache_k=host_k,
                host_cache_v=host_v,
                device_buffer_k=device_k,
                device_buffer_v=device_v,
                req_pool_indices=req_pool_indices,
                seq_lens=seq_lens,
                sparse_lens=sparse_lens,
                item_size_bytes=item_size_bytes,
                num_top_k=num_top_k,
                counters=getattr(coordinator, "residency_counters", None),
            )
            profile_events[3].record()
        else:
            headwise_tokens = prepare_headwise_tokens_for_token_path()
            profile_events[2].record()
            load_headwise_cache_to_device_buffer_mha(
                top_k_tokens=headwise_tokens,
                host_cache_locs=coordinator.req_to_host_pool,
                fixed_device_locs=fixed_device_locs,
                host_cache_k=host_k,
                host_cache_v=host_v,
                device_buffer_k=device_k,
                device_buffer_v=device_v,
                req_pool_indices=req_pool_indices,
                seq_lens=seq_lens,
                item_size_bytes=item_size_bytes,
                num_top_k=num_top_k,
                block_size=128,
            )
            profile_events[3].record()
        profile_events[4].record()
        profile_events[4].synchronize()
        profile_events[5].record()
        profile_events[5].synchronize()

        setup_ms = profile_events[0].elapsed_time(profile_events[1])
        prepare_ms = profile_events[1].elapsed_time(profile_events[2])
        launch_to_record_ms = profile_events[2].elapsed_time(profile_events[3])
        post_record_ms = profile_events[3].elapsed_time(profile_events[4])
        sync_wait_ms = profile_events[4].elapsed_time(profile_events[5])
        kernel_ms = profile_events[2].elapsed_time(profile_events[4])
        total_ms = profile_events[0].elapsed_time(profile_events[5])
        logger.error(
            "MHA HiSparse swap-in profile: layer=%d setup_ms=%.3f "
            "prepare_ms=%.3f launch_to_record_ms=%.3f post_record_ms=%.3f "
            "sync_wait_ms=%.3f swap_kernel_ms=%.3f total_ms=%.3f "
            "batch=%d kv_heads=%d top_k=%d",
            layer_id,
            setup_ms,
            prepare_ms,
            launch_to_record_ms,
            post_record_ms,
            sync_wait_ms,
            kernel_ms,
            total_ms,
            batch_size,
            kv_head_num,
            num_top_k,
        )

        return swap_stats

    def _prepare_headwise_tokens_torch(
        self,
        *,
        coordinator,
        req_pool_indices: torch.Tensor,
        sparse_lens: torch.Tensor,
        top_k_result: torch.Tensor,
        kv_head_num: int,
        q_per_kv_group: int,
        layer_id: int,
    ) -> torch.Tensor:
        batch_size = len(req_pool_indices)
        num_top_k = top_k_result.shape[-1]
        headwise_tokens = torch.full(
            (batch_size, kv_head_num, num_top_k),
            -1,
            dtype=torch.int32,
            device=top_k_result.device,
        )
        for batch_idx in range(batch_size):
            req_idx = int(req_pool_indices[batch_idx].item())
            selected_count = int(sparse_lens[batch_idx].item())
            for kv_head_idx in range(kv_head_num):
                q_head_start = kv_head_idx * q_per_kv_group
                q_group_tokens = top_k_result[
                    batch_idx,
                    q_head_start : q_head_start + q_per_kv_group,
                    :selected_count,
                ]
                selected_tokens = torch.unique(q_group_tokens.reshape(-1))
                selected_tokens = selected_tokens[selected_tokens >= 0]
                if selected_tokens.numel() > selected_count:
                    # TODO: Expand the per-request device buffer so the full
                    # Q-head union can be retained instead of truncating it.
                    selected_tokens = selected_tokens[:selected_count]
                head_selected_count = selected_tokens.numel()
                if head_selected_count > 0:
                    headwise_tokens[
                        batch_idx, kv_head_idx, :head_selected_count
                    ] = selected_tokens.to(torch.int32)

                host_locs = coordinator.req_to_host_pool[
                    req_idx, selected_tokens
                ]
                host_mask = host_locs >= 0
                missing_positions = torch.nonzero(
                    ~host_mask, as_tuple=False
                ).flatten()
                if missing_positions.numel() > 0:
                    missing_tokens = selected_tokens[missing_positions].tolist()
                    raise RuntimeError(
                        "Selected Top-K KV is not available in the host pool: "
                        f"layer={layer_id} req_pool_idx={req_idx} "
                        f"kv_head={kv_head_idx} token_ids={missing_tokens}"
                    )

        return headwise_tokens

    def _get_wrapper_idx(self, layer: RadixAttention):
        if self.num_wrappers == 1:
            return 0

        if self.dispatch_reason == WrapperDispatch.SLIDING_WINDOW:
            return layer.sliding_window_size == -1
        if self.dispatch_reason == WrapperDispatch.CROSS_ATTENTION:
            return layer.is_cross_attention

        raise ValueError(f"Unknown dispatch reason: {self.dispatch_reason}")


class SparseFlashInferIndicesUpdaterDecode:
    def __init__(
        self, model_runner: ModelRunner, attn_backend: SparseFlashInferAttnBackend
    ):
        # Parse Constants
        self.num_qo_heads = (
            model_runner.model_config.num_attention_heads // get_attention_tp_size()
        )
        self.num_kv_heads = model_runner.model_config.get_num_kv_heads(
            get_attention_tp_size()
        )
        self.head_dim = model_runner.model_config.head_dim
        self.data_type = model_runner.kv_cache_dtype
        self.q_data_type = model_runner.dtype
        self.sliding_window_size = model_runner.sliding_window_size
        self.attn_backend = attn_backend

        # Buffers and wrappers
        self.kv_indptr = attn_backend.kv_indptr
        self.kv_last_page_len = attn_backend.kv_last_page_len
        self.req_to_token = model_runner.req_to_token_pool.req_to_token
        self.token_to_kv_pool_allocator = model_runner.token_to_kv_pool_allocator
        self.hisparse_coordinator = None

        # Dispatch the update function
        if self.attn_backend.dispatch_reason == WrapperDispatch.SLIDING_WINDOW:
            self.update = self.update_sliding_window
        elif self.attn_backend.dispatch_reason == WrapperDispatch.CROSS_ATTENTION:
            self.update = self.update_cross_attention
        else:
            assert self.attn_backend.num_wrappers == 1
            self.update = self.update_single_wrapper

    def update(
        self,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        seq_lens_cpu: Optional[torch.Tensor],
        seq_lens_sum: int,
        decode_wrappers: List[BatchDecodeWithPagedKVCacheWrapper],
        encoder_lens: Optional[torch.Tensor],
        spec_info: Optional[SpecInput],
        fixed_split_size: Optional[int] = None,
        disable_split_kv: Optional[bool] = None,
    ):
        # Keep the signature for type checking. It will be assigned during runtime.
        raise NotImplementedError()

    def update_single_wrapper(
        self,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        seq_lens_cpu: Optional[torch.Tensor],
        seq_lens_sum: int,
        decode_wrappers: List[BatchDecodeWithPagedKVCacheWrapper],
        encoder_lens: Optional[torch.Tensor],
        spec_info: Optional[SpecInput],
        fixed_split_size: Optional[int] = None,
        disable_split_kv: Optional[bool] = None,
    ):
        decode_wrappers = decode_wrappers or self.decode_wrappers
        self.call_begin_forward(
            decode_wrappers[0],
            req_pool_indices,
            seq_lens,
            seq_lens_sum,
            self.kv_indptr[0],
            None,
            spec_info,
            seq_lens_cpu,
            fixed_split_size=fixed_split_size,
            disable_split_kv=disable_split_kv,
        )

    def update_sliding_window(
        self,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        seq_lens_cpu: Optional[torch.Tensor],
        seq_lens_sum: int,
        decode_wrappers: List[BatchDecodeWithPagedKVCacheWrapper],
        encoder_lens: Optional[torch.Tensor],
        spec_info: Optional[SpecInput],
        fixed_split_size: Optional[int] = None,
        disable_split_kv: Optional[bool] = None,
    ):
        assert self.sliding_window_size is not None
        for wrapper_id in range(2):
            if wrapper_id == 0:
                # Sliding window attention
                paged_kernel_lens_tmp = torch.clamp(
                    seq_lens, max=self.sliding_window_size + 1
                )
                if seq_lens_cpu is not None:
                    seq_lens_cpu_tmp = torch.clamp(
                        seq_lens_cpu, max=self.sliding_window_size + 1
                    )
                    paged_kernel_lens_sum_tmp = seq_lens_cpu_tmp.sum().item()
                else:
                    paged_kernel_lens_sum_tmp = paged_kernel_lens_tmp.sum().item()
                kv_start_idx_tmp = seq_lens - paged_kernel_lens_tmp
            else:
                # Full attention
                paged_kernel_lens_tmp = seq_lens
                paged_kernel_lens_sum_tmp = seq_lens_sum
                seq_lens_cpu_tmp = seq_lens_cpu
                kv_start_idx_tmp = None

            use_sliding_window_kv_pool = wrapper_id == 0 and isinstance(
                self.token_to_kv_pool_allocator, SWATokenToKVPoolAllocator
            )

            self.call_begin_forward(
                decode_wrappers[wrapper_id],
                req_pool_indices,
                paged_kernel_lens_tmp,
                paged_kernel_lens_sum_tmp,
                self.kv_indptr[wrapper_id],
                kv_start_idx_tmp,
                spec_info,
                seq_lens_cpu=seq_lens_cpu_tmp,
                use_sliding_window_kv_pool=use_sliding_window_kv_pool,
            )

    def update_cross_attention(
        self,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        seq_lens_cpu: Optional[torch.Tensor],
        seq_lens_sum: int,
        decode_wrappers: List[BatchDecodeWithPagedKVCacheWrapper],
        encoder_lens: Optional[torch.Tensor],
        spec_info: Optional[SpecInput],
        fixed_split_size: Optional[int] = None,
        disable_split_kv: Optional[bool] = None,
    ):
        # Cache encoder_lens on CPU to avoid GPU→CPU transfer per call
        encoder_lens_cpu = encoder_lens.cpu() if encoder_lens is not None else None
        for wrapper_id in range(2):
            if wrapper_id == 0:
                paged_kernel_lens = seq_lens
                kv_start_idx = encoder_lens
                kv_lens_cpu = seq_lens_cpu
            else:
                # Cross-attention: attend to encoder tokens only
                paged_kernel_lens = encoder_lens
                kv_start_idx = torch.zeros_like(encoder_lens)
                seq_lens_sum = encoder_lens.sum().item()
                kv_lens_cpu = encoder_lens_cpu

            self.call_begin_forward(
                decode_wrappers[wrapper_id],
                req_pool_indices,
                paged_kernel_lens,
                seq_lens_sum,
                self.kv_indptr[wrapper_id],
                kv_start_idx,
                spec_info,
                seq_lens_cpu=kv_lens_cpu,
            )

    def call_begin_forward(
        self,
        wrapper: BatchDecodeWithPagedKVCacheWrapper,
        req_pool_indices: torch.Tensor,
        paged_kernel_lens: torch.Tensor,
        paged_kernel_lens_sum: int,
        kv_indptr: torch.Tensor,
        kv_start_idx: torch.Tensor,
        spec_info: Optional[SpecInput],
        seq_lens_cpu: Optional[torch.Tensor],
        use_sliding_window_kv_pool: bool = False,
        fixed_split_size: Optional[int] = None,
        disable_split_kv: Optional[bool] = None,
    ):
        if spec_info is None:
            bs = len(req_pool_indices)
            coordinator = self.hisparse_coordinator
            if coordinator is None:
                raise RuntimeError(
                    "SparseFlashInfer decode requires a HiSparse coordinator."
                )

            prefill_lens_cpu = coordinator.req_prefill_len[
                req_pool_indices.to("cpu")
            ]
            prefill_lens = prefill_lens_cpu.to(
                device=paged_kernel_lens.device,
                non_blocking=True,
            )
            sink_lens_cpu = coordinator.req_sink_len[
                req_pool_indices.to("cpu")
            ]
            sink_lens = sink_lens_cpu.to(
                device=paged_kernel_lens.device,
                non_blocking=True,
            )
            eligible_history_lens = prefill_lens - sink_lens
            sparse_lens = torch.clamp(
                eligible_history_lens, max=coordinator.top_k
            )
            # Page-residency fail-fast (once per decode step, CPU tensors only, no
            # device sync): when residency skip is ON and page_size > 1, the active
            # window must be page-aligned (all-pages-full precondition). A
            # misconfiguration raises here instead of silently producing a wrong
            # resident page set. page_size == 1 and skip OFF are unaffected.
            page_size = self.attn_backend.sparse_algorithm_runtime.config.page_size
            if (
                page_size > 1
                and getattr(coordinator, "residency_skip_enabled", False)
            ):
                sparse_lens_cpu = torch.clamp(
                    prefill_lens_cpu - sink_lens_cpu, max=coordinator.top_k
                )
                if bool((sparse_lens_cpu % page_size != 0).any().item()):
                    raise RuntimeError(
                        "Page-level residency skip requires page-aligned active "
                        f"lengths (active_len % page_size == 0, page_size={page_size}), "
                        f"got sparse_lens={sparse_lens_cpu.tolist()}. Disable "
                        "coordinator.residency_skip_enabled to run the unconditional "
                        "baseline for unaligned lengths."
                    )
            recent_lens = paged_kernel_lens - prefill_lens
            attention_lens = sink_lens + sparse_lens + recent_lens
            kv_indptr[0] = 0
            kv_indptr[1 : bs + 1] = torch.cumsum(attention_lens, dim=0)
            kv_indptr = kv_indptr[: bs + 1]

            use_headwise_layout = (
                self.attn_backend.sparse_algorithm_runtime.config.algorithm
                == "quest_headwise"
            )
            use_packed_slots = (
                not use_headwise_layout
                or self.attn_backend.headwise_packed_optimal
            )
            if use_packed_slots:
                base_device_locs = coordinator.req_to_device_buffer[
                    req_pool_indices, : coordinator.top_k
                ]
                fixed_device_locs = base_device_locs.unsqueeze(1).expand(
                    -1, self.num_kv_heads, -1
                )
            else:
                required_slots = self.num_kv_heads * coordinator.top_k
                available_slots = int(
                    coordinator.req_device_buffer_size[
                        req_pool_indices.to("cpu")
                    ].min()
                )
                if available_slots < required_slots:
                    raise RuntimeError(
                        "Head-wise non-packed slots require "
                        f"{required_slots} device slots per request, but only "
                        f"{available_slots} are allocated."
                    )
                fixed_device_locs = coordinator.req_to_device_buffer[
                    req_pool_indices, :required_slots
                ].reshape(bs, self.num_kv_heads, coordinator.top_k)
                raise NotImplementedError(
                    "FlashInfer uses one request-level KV page table and cannot "
                    "consume independent per-KV-head physical slots. Use "
                    '"optimal": true for packed virtual token slots.'
                )
            self.attn_backend.sparse_decode_lens = sparse_lens
            self.attn_backend.sparse_prefill_lens = prefill_lens
            self.attn_backend.sparse_sink_lens = sink_lens
            self.attn_backend.sparse_fixed_device_locs = fixed_device_locs

            # Convert seq_lens/sparse_lens to int32 once per decode step into
            # persistent buffers, so the per-layer fused top-k call reuses them
            # instead of casting every layer.
            ab = self.attn_backend
            if getattr(ab, "_sparse_decode_lens_i32_buf", None) is not None:
                ab.sparse_prefill_lens_i32 = ab._sparse_prefill_lens_i32_buf[:bs]
                ab.sparse_prefill_lens_i32.copy_(prefill_lens)
                ab.sparse_decode_lens_i32 = ab._sparse_decode_lens_i32_buf[:bs]
                ab.sparse_decode_lens_i32.copy_(sparse_lens)

            per_request_kv_indices = []
            for batch_idx in range(bs):
                history_len = int(sparse_lens[batch_idx].item())
                sink_len = int(sink_lens[batch_idx].item())
                prefill_len = int(prefill_lens[batch_idx].item())
                seq_len = int(paged_kernel_lens[batch_idx].item())
                sink_locs = coordinator.req_to_sink_slots[
                    req_pool_indices[batch_idx], :sink_len
                ].to(torch.int32)
                history_locs = fixed_device_locs[
                    batch_idx, 0, :history_len
                ]

                if seq_len > prefill_len:
                    recent_logical_locs = self.req_to_token[
                        req_pool_indices[batch_idx],
                        prefill_len:seq_len,
                    ]
                    recent_device_locs = (
                        coordinator.mem_pool_device.translate_loc_from_full_to_hisparse_device(
                            recent_logical_locs
                        )
                    ).to(torch.int32)
                    if torch.any(recent_device_locs <= 0):
                        raise RuntimeError(
                            "GPU-resident Recent KV contains an invalid physical slot."
                        )
                    request_kv_indices = torch.cat(
                        [sink_locs, history_locs, recent_device_locs]
                    )
                else:
                    request_kv_indices = torch.cat([sink_locs, history_locs])
                # logger.error(
                #     "MHA HiSparse FlashInfer KV indices: req_pool_idx=%d "
                #     "sink_slot_ids=%s history_slot_ids=%s "
                #     "recent_slot_ids=%s kv_indices=%s",
                #     int(req_pool_indices[batch_idx].item()),
                #     sink_locs.tolist(),
                #     history_locs.tolist(),
                #     (
                #         recent_device_locs.tolist()
                #         if seq_len > prefill_len
                #         else []
                #     ),
                #     request_kv_indices.tolist(),
                # )
                per_request_kv_indices.append(request_kv_indices)

            kv_indices = torch.cat(per_request_kv_indices).to(torch.int32)
            self._check_flashinfer_kv_indices(
                kv_indptr=kv_indptr,
                kv_indices=kv_indices,
                bs=bs,
                req_pool_indices=req_pool_indices,
                context="mha_hisparse_decode",
            )
            # logger.error(
            #     "MHA HiSparse FlashInfer flattened KV indices: kv_indptr=%s "
            #     "kv_indices=%s",
            #     kv_indptr.tolist(),
            #     kv_indices.tolist(),
            # )
            seq_lens_cpu = attention_lens.cpu()
        else:
            kv_indptr, kv_indices = spec_info.kv_indptr, spec_info.kv_indices
            bs = kv_indptr.shape[0] - 1

        if use_sliding_window_kv_pool:
            kv_last_index = kv_indptr[-1]
            kv_indices[:kv_last_index] = (
                self.token_to_kv_pool_allocator.translate_loc_from_full_to_swa(
                    kv_indices[:kv_last_index]
                )
            )
            self._check_flashinfer_kv_indices(
                kv_indptr=kv_indptr,
                kv_indices=kv_indices,
                bs=bs,
                req_pool_indices=req_pool_indices,
                context="sliding_window_decode",
            )

        global global_override_indptr_cpu
        locally_override = False
        if seq_lens_cpu is not None and global_override_indptr_cpu is None:
            locally_override = True
            global_override_indptr_cpu = torch.empty_like(kv_indptr, device="cpu")
            global_override_indptr_cpu[0] = 0
            global_override_indptr_cpu[1 : bs + 1] = torch.cumsum(seq_lens_cpu, dim=0)

        # Check if this specific wrapper's begin_forward has been replaced with fast_decode_plan
        # by checking if it's a partial function with fast_decode_plan as the func
        wrapper_uses_fast_decode_plan = (
            hasattr(wrapper.begin_forward, "func")
            and wrapper.begin_forward.func == fast_decode_plan
        )
        kv_last_index = int(kv_indptr[bs].item())
        valid_kv_indices = kv_indices[:kv_last_index]
        if valid_kv_indices.numel() > 0:
            diffs = valid_kv_indices[1:] - valid_kv_indices[:-1]
            values_are_contiguous = bool(
                valid_kv_indices.numel() <= 1 or torch.all(diffs == 1).item()
            )
            logger.error(
                "MHA HiSparse FlashInfer metadata: bs=%d kv_entries=%d "
                "kv_values_contiguous=%s tensor_contiguous=%s min=%d max=%d "
                "head=%s tail=%s kv_indptr=%s fast_decode_plan=%s "
                "fixed_split_size=%s disable_split_kv=%s",
                bs,
                kv_last_index,
                values_are_contiguous,
                kv_indices.is_contiguous(),
                int(valid_kv_indices.min().item()),
                int(valid_kv_indices.max().item()),
                valid_kv_indices[:16].detach().cpu().tolist(),
                valid_kv_indices[-16:].detach().cpu().tolist(),
                kv_indptr[: bs + 1].detach().cpu().tolist(),
                wrapper_uses_fast_decode_plan,
                fixed_split_size,
                disable_split_kv if disable_split_kv is not None else False,
            )

        self.attn_backend.last_decode_kv_indptr = kv_indptr[: bs + 1].detach().clone()
        self.attn_backend.last_decode_kv_indices = kv_indices[:kv_last_index].detach().clone()
        self.attn_backend.last_decode_kv_last_page_len = (
            self.kv_last_page_len[:bs].detach().clone()
        )

        if wrapper_uses_fast_decode_plan:
            # When begin_forward is replaced with fast_decode_plan, pass global_override_indptr_cpu
            wrapper.begin_forward(
                kv_indptr,
                kv_indices,
                self.kv_last_page_len[:bs],
                self.num_qo_heads,
                self.num_kv_heads,
                self.head_dim,
                1,
                data_type=self.data_type,
                q_data_type=self.q_data_type,
                non_blocking=True,
                fixed_split_size=fixed_split_size,
                disable_split_kv=(
                    disable_split_kv if disable_split_kv is not None else False
                ),
                global_override_indptr_cpu=global_override_indptr_cpu,
            )
        else:
            # When using original begin_forward, don't pass global_override_indptr_cpu
            wrapper.begin_forward(
                kv_indptr,
                kv_indices,
                self.kv_last_page_len[:bs],
                self.num_qo_heads,
                self.num_kv_heads,
                self.head_dim,
                1,
                data_type=self.data_type,
                q_data_type=self.q_data_type,
                non_blocking=True,
                fixed_split_size=fixed_split_size,
                disable_split_kv=(
                    disable_split_kv if disable_split_kv is not None else False
                ),
            )

        if locally_override:
            global_override_indptr_cpu = None

    def _check_flashinfer_kv_indices(
        self,
        *,
        kv_indptr: torch.Tensor,
        kv_indices: torch.Tensor,
        bs: int,
        req_pool_indices: torch.Tensor,
        context: str,
    ) -> None:
        if bs <= 0:
            return

        kv_indptr_cpu = kv_indptr[: bs + 1].detach().cpu()
        if int(kv_indptr_cpu[0].item()) != 0:
            raise RuntimeError(
                f"Invalid FlashInfer kv_indptr in {context}: "
                f"kv_indptr[0]={int(kv_indptr_cpu[0].item())}"
            )
        if torch.any(kv_indptr_cpu[1:] < kv_indptr_cpu[:-1]):
            raise RuntimeError(
                f"Invalid FlashInfer kv_indptr in {context}: "
                f"kv_indptr must be non-decreasing, got {kv_indptr_cpu.tolist()}"
            )

        kv_last_index = int(kv_indptr_cpu[-1].item())
        if kv_last_index != int(kv_indices.numel()):
            raise RuntimeError(
                f"Invalid FlashInfer KV table in {context}: "
                f"kv_indptr[-1]={kv_last_index}, kv_indices.numel()={kv_indices.numel()}, "
                f"kv_indptr={kv_indptr_cpu.tolist()}"
            )

        valid_kv_indices = kv_indices[:kv_last_index]
        if valid_kv_indices.numel() == 0:
            return

        kvcache = self.token_to_kv_pool_allocator.get_kvcache()
        kv_pool_size = int(kvcache.size)
        invalid_mask = (valid_kv_indices <= 0) | (valid_kv_indices >= kv_pool_size)
        if not torch.any(invalid_mask):
            logger.error(
                "FlashInfer KV check passed: context=%s bs=%d "
                "kv_entries=%d kv_pool_size=%d min=%d max=%d kv_indptr=%s",
                context,
                bs,
                kv_last_index,
                kv_pool_size,
                int(valid_kv_indices.min().item()),
                int(valid_kv_indices.max().item()),
                kv_indptr_cpu.tolist(),
            )
            return

        invalid_pos = torch.nonzero(invalid_mask, as_tuple=False).flatten()
        sample_pos = invalid_pos[:16]
        sample_values = valid_kv_indices[sample_pos].detach().cpu().tolist()
        sample_pos_cpu = sample_pos.detach().cpu()
        sample_reqs = []
        for pos in sample_pos_cpu.tolist():
            req_offset = int(torch.searchsorted(kv_indptr_cpu, pos, right=True).item()) - 1
            req_offset = max(0, min(req_offset, bs - 1))
            sample_reqs.append(int(req_pool_indices[req_offset].item()))

        raise RuntimeError(
            f"Invalid FlashInfer kv_indices in {context}: "
            f"kv_pool_size={kv_pool_size}, invalid_count={int(invalid_mask.sum().item())}, "
            f"min={int(valid_kv_indices.min().item())}, "
            f"max={int(valid_kv_indices.max().item())}, "
            f"sample_positions={sample_pos_cpu.tolist()}, "
            f"sample_values={sample_values}, "
            f"sample_req_pool_indices={sample_reqs}, "
            f"kv_indptr={kv_indptr_cpu.tolist()}"
        )


class SparseFlashInferIndicesUpdaterPrefill:
    def __init__(
        self, model_runner: ModelRunner, attn_backend: SparseFlashInferAttnBackend
    ):
        # Parse Constants
        self.num_qo_heads = (
            model_runner.model_config.num_attention_heads // get_attention_tp_size()
        )
        self.num_kv_heads = model_runner.model_config.get_num_kv_heads(
            get_attention_tp_size()
        )
        self.head_dim = model_runner.model_config.head_dim
        self.data_type = model_runner.kv_cache_dtype
        self.q_data_type = model_runner.dtype
        self.sliding_window_size = model_runner.sliding_window_size
        self.attn_backend = attn_backend
        # Buffers and wrappers
        self.kv_indptr = attn_backend.kv_indptr
        self.kv_last_page_len = attn_backend.kv_last_page_len
        self.qo_indptr = attn_backend.qo_indptr
        self.req_to_token = model_runner.req_to_token_pool.req_to_token
        self.token_to_kv_pool_allocator = model_runner.token_to_kv_pool_allocator
        self.prefill_wrapper_ragged = attn_backend.prefill_wrapper_ragged

        # Dispatch the update function
        if self.attn_backend.dispatch_reason == WrapperDispatch.SLIDING_WINDOW:
            self.update = self.update_sliding_window
        elif self.attn_backend.dispatch_reason == WrapperDispatch.CROSS_ATTENTION:
            self.update = self.update_cross_attention
        else:
            assert self.attn_backend.num_wrappers == 1
            self.update = self.update_single_wrapper

    def update(
        self,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        seq_lens_cpu: Optional[torch.Tensor],
        seq_lens_sum: int,
        prefix_lens: torch.Tensor,
        prefill_wrappers: List[BatchPrefillWithPagedKVCacheWrapper],
        use_ragged: bool,
        encoder_lens: Optional[torch.Tensor],
        spec_info: Optional[SpecInput],
        fixed_split_size: Optional[int] = None,
        multi_item_params: Optional[MultiItemScoringParams] = None,
        cross_attention_custom_mask: Optional[torch.Tensor] = None,
    ):
        # Keep the signature for type checking. It will be assigned during runtime.
        raise NotImplementedError()

    def update_single_wrapper(
        self,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        seq_lens_cpu: Optional[torch.Tensor],
        seq_lens_sum: int,
        prefix_lens: torch.Tensor,
        prefill_wrappers: List[BatchPrefillWithPagedKVCacheWrapper],
        use_ragged: bool,
        encoder_lens: Optional[torch.Tensor],
        spec_info: Optional[SpecInput],
        fixed_split_size: Optional[int] = None,
        multi_item_params: Optional[MultiItemScoringParams] = None,
        cross_attention_custom_mask: Optional[torch.Tensor] = None,
    ):
        if use_ragged:
            # TODO: remove this device sync, we can use forward_batch.extend_prefix_lens_cpu
            # and forward_batch.extend_seq_lens_cpu
            paged_kernel_lens = prefix_lens
            paged_kernel_lens_sum = paged_kernel_lens.sum().item()
        else:
            paged_kernel_lens = seq_lens
            paged_kernel_lens_sum = seq_lens_sum

        self.call_begin_forward(
            self.prefill_wrapper_ragged,
            prefill_wrappers[0],
            req_pool_indices,
            paged_kernel_lens,
            paged_kernel_lens_sum,
            seq_lens,
            prefix_lens,
            None,
            self.kv_indptr[0],
            self.qo_indptr[0],
            use_ragged,
            spec_info,
            fixed_split_size=fixed_split_size,
            multi_item_params=multi_item_params,
        )

    def update_sliding_window(
        self,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        seq_lens_cpu: Optional[torch.Tensor],
        seq_lens_sum: int,
        prefix_lens: torch.Tensor,
        prefill_wrappers: List[BatchPrefillWithPagedKVCacheWrapper],
        use_ragged: bool,
        encoder_lens: Optional[torch.Tensor],
        spec_info: Optional[SpecInput],
        fixed_split_size: Optional[int] = None,
        multi_item_params: Optional[MultiItemScoringParams] = None,
        cross_attention_custom_mask: Optional[torch.Tensor] = None,
    ):
        for wrapper_id in range(2):
            if wrapper_id == 0:
                # window attention use paged only
                paged_kernel_lens = torch.minimum(
                    seq_lens,
                    torch.tensor(self.sliding_window_size) + seq_lens - prefix_lens,
                )
                paged_kernel_lens_sum = paged_kernel_lens.sum().item()
            else:
                # full attention
                paged_kernel_lens = seq_lens
                paged_kernel_lens_sum = seq_lens_sum

            kv_start_idx = seq_lens - paged_kernel_lens
            use_sliding_window_kv_pool = wrapper_id == 0 and isinstance(
                self.token_to_kv_pool_allocator, SWATokenToKVPoolAllocator
            )

            self.call_begin_forward(
                self.prefill_wrapper_ragged,
                prefill_wrappers[wrapper_id],
                req_pool_indices,
                paged_kernel_lens,
                paged_kernel_lens_sum,
                seq_lens,
                prefix_lens,
                kv_start_idx,
                self.kv_indptr[wrapper_id],
                self.qo_indptr[wrapper_id],
                use_ragged,
                spec_info,
                use_sliding_window_kv_pool=use_sliding_window_kv_pool,
                multi_item_params=multi_item_params,
            )

    def update_cross_attention(
        self,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        seq_lens_cpu: Optional[torch.Tensor],
        seq_lens_sum: int,
        prefix_lens: torch.Tensor,
        prefill_wrappers: List[BatchPrefillWithPagedKVCacheWrapper],
        use_ragged: bool,
        encoder_lens: Optional[torch.Tensor],
        spec_info: Optional[SpecInput],
        fixed_split_size: Optional[int] = None,
        multi_item_params: Optional[MultiItemScoringParams] = None,
        cross_attention_custom_mask: Optional[torch.Tensor] = None,
    ):
        for wrapper_id in range(2):
            if wrapper_id == 0:
                # normal attention
                paged_kernel_lens = seq_lens
                kv_start_idx = encoder_lens
                paged_kernel_lens_sum = seq_lens_sum
            else:
                # cross attention
                paged_kernel_lens = encoder_lens
                kv_start_idx = torch.zeros_like(encoder_lens)
                paged_kernel_lens_sum = paged_kernel_lens.sum().item()

            self.call_begin_forward(
                self.prefill_wrapper_ragged,
                prefill_wrappers[wrapper_id],
                req_pool_indices,
                paged_kernel_lens,
                paged_kernel_lens_sum,
                seq_lens,
                prefix_lens,
                kv_start_idx,
                self.kv_indptr[wrapper_id],
                self.qo_indptr[wrapper_id],
                use_ragged,
                spec_info,
                multi_item_params=multi_item_params,
                cross_attention_custom_mask=(
                    cross_attention_custom_mask if wrapper_id == 1 else None
                ),
            )

    def call_begin_forward(
        self,
        wrapper_ragged: BatchPrefillWithRaggedKVCacheWrapper,
        wrapper_paged: BatchPrefillWithPagedKVCacheWrapper,
        req_pool_indices: torch.Tensor,
        paged_kernel_lens: torch.Tensor,
        paged_kernel_lens_sum: int,
        seq_lens: torch.Tensor,
        prefix_lens: torch.Tensor,
        kv_start_idx: torch.Tensor,
        kv_indptr: torch.Tensor,
        qo_indptr: torch.Tensor,
        use_ragged: bool,
        spec_info: Optional[SpecInput],
        use_sliding_window_kv_pool: bool = False,
        fixed_split_size: Optional[int] = None,
        multi_item_params: Optional[MultiItemScoringParams] = None,
        cross_attention_custom_mask: Optional[torch.Tensor] = None,
    ):
        bs = len(seq_lens)
        if spec_info is None:
            assert len(seq_lens) == len(req_pool_indices)
            # Normal extend
            kv_indptr[1 : bs + 1] = torch.cumsum(paged_kernel_lens, dim=0)
            kv_indptr = kv_indptr[: bs + 1]
            kv_indices = torch.empty(
                paged_kernel_lens_sum + 256,
                dtype=torch.int32,
                device=req_pool_indices.device,
            )
            create_flashinfer_kv_indices_triton[(bs,)](
                self.req_to_token,
                req_pool_indices,
                paged_kernel_lens,
                kv_indptr,
                kv_start_idx,
                kv_indices,
                self.req_to_token.shape[1],
            )
            qo_indptr[1 : bs + 1] = torch.cumsum(seq_lens - prefix_lens, dim=0)
            qo_indptr = qo_indptr[: bs + 1]

            custom_mask = cross_attention_custom_mask
        else:
            assert isinstance(spec_info, SpecInput)
            kv_indices, kv_indptr, qo_indptr, custom_mask = (
                spec_info.generate_attn_arg_prefill(
                    req_pool_indices,
                    paged_kernel_lens,
                    paged_kernel_lens_sum,
                    self.req_to_token,
                )
            )

        # extend part
        if use_ragged:
            wrapper_ragged.begin_forward(
                qo_indptr,
                qo_indptr,
                self.num_qo_heads,
                self.num_kv_heads,
                self.head_dim,
                q_data_type=self.q_data_type,
            )

        if use_sliding_window_kv_pool:
            kv_last_index = kv_indptr[-1]
            kv_indices[:kv_last_index] = (
                self.token_to_kv_pool_allocator.translate_loc_from_full_to_swa(
                    kv_indices[:kv_last_index]
                )
            )

        # cached part
        # Conditionally set multi-item parameters
        if multi_item_params is not None and multi_item_params.is_enabled():
            # Multi-item scoring is active - use specialized parameters and disable generic custom_mask
            use_custom_mask = None
            prefix_len_ptr = multi_item_params.prefix_len_ptr
            token_pos_in_items_ptr = multi_item_params.token_pos_in_items_ptr
            token_pos_in_items_len = multi_item_params.token_pos_in_items_len
            max_item_len_ptr = multi_item_params.max_item_len_ptr
        else:
            # No multi-item scoring - use standard parameters
            use_custom_mask = custom_mask
            prefix_len_ptr = None
            token_pos_in_items_ptr = None
            token_pos_in_items_len = 0
            max_item_len_ptr = None

        wrapper_paged.begin_forward(
            qo_indptr,
            kv_indptr,
            kv_indices,
            self.kv_last_page_len[:bs],
            self.num_qo_heads,
            self.num_kv_heads,
            self.head_dim,
            1,
            q_data_type=self.q_data_type,
            kv_data_type=self.data_type,
            custom_mask=use_custom_mask,
            non_blocking=True,
            fixed_split_size=fixed_split_size,
            prefix_len_ptr=prefix_len_ptr,
            token_pos_in_items_ptr=token_pos_in_items_ptr,
            token_pos_in_items_len=token_pos_in_items_len,
            max_item_len_ptr=max_item_len_ptr,
        )


class SparseFlashInferMultiStepDraftBackend:
    """
    Wrap multiple flashinfer attention backends as one for multiple consecutive
    draft decoding steps.
    """

    def __init__(
        self,
        model_runner: ModelRunner,
        topk: int,
        speculative_num_steps: int,
    ):
        from sglang.srt.speculative.spec_utils import generate_draft_decode_kv_indices

        self.topk = topk
        self.speculative_num_steps = speculative_num_steps
        self.generate_draft_decode_kv_indices = generate_draft_decode_kv_indices
        self.page_size = model_runner.page_size

        max_bs = model_runner.req_to_token_pool.size * self.topk
        self.kv_indptr = torch.zeros(
            (
                self.speculative_num_steps,
                max_bs + 1,
            ),
            dtype=torch.int32,
            device=model_runner.device,
        )
        self.kv_last_page_len = torch.ones(
            (max_bs,), dtype=torch.int32, device=model_runner.device
        )
        self.attn_backends: List[SparseFlashInferAttnBackend] = []
        for i in range(self.speculative_num_steps - 1):
            self.attn_backends.append(
                SparseFlashInferAttnBackend(
                    model_runner,
                    skip_prefill=True,
                    kv_indptr_buf=self.kv_indptr[i],
                    kv_last_page_len_buf=self.kv_last_page_len,
                )
            )

        self.max_context_len = self.attn_backends[0].max_context_len

        # Cached variables for generate_draft_decode_kv_indices
        self.pool_len = model_runner.req_to_token_pool.req_to_token.shape[1]

    def common_template(
        self,
        forward_batch: ForwardBatch,
        kv_indices_buffer: torch.Tensor,
        call_fn: Callable,
    ):
        num_seqs = forward_batch.batch_size
        bs = self.topk * num_seqs
        seq_lens_sum = forward_batch.seq_lens_sum

        self.generate_draft_decode_kv_indices[
            (self.speculative_num_steps, num_seqs, self.topk)
        ](
            forward_batch.req_pool_indices,
            forward_batch.req_to_token_pool.req_to_token,
            forward_batch.seq_lens,
            kv_indices_buffer,
            self.kv_indptr,
            forward_batch.positions,
            self.pool_len,
            kv_indices_buffer.shape[1],
            self.kv_indptr.shape[1],
            next_power_of_2(num_seqs),
            next_power_of_2(self.speculative_num_steps),
            next_power_of_2(bs),
            self.page_size,
        )

        assert forward_batch.spec_info is not None
        assert forward_batch.spec_info.is_draft_input()

        # Copy the kv_indptr once to avoid multiple device-to-host copies in flashinfer's plan.
        indptr_cpu_whole = self.kv_indptr[:, : bs + 1].cpu()
        global global_override_indptr_cpu

        for i in range(self.speculative_num_steps - 1):
            forward_batch.spec_info.kv_indptr = self.kv_indptr[i, : bs + 1]
            forward_batch.spec_info.kv_indices = kv_indices_buffer[i][
                : seq_lens_sum * self.topk + bs * (i + 1)
            ]
            global_override_indptr_cpu = indptr_cpu_whole[i]
            call_fn(i, forward_batch)

        global_override_indptr_cpu = None

    def init_forward_metadata(self, forward_batch: ForwardBatch):
        kv_indices = torch.empty(
            (
                self.speculative_num_steps,
                forward_batch.batch_size * self.topk * self.max_context_len,
            ),
            dtype=torch.int32,
            device="cuda",
        )

        def call_fn(i, forward_batch):
            forward_batch.spec_info.kv_indptr = (
                forward_batch.spec_info.kv_indptr.clone()
            )
            forward_batch.spec_info.kv_indices = (
                forward_batch.spec_info.kv_indices.clone()
            )
            self.attn_backends[i].init_forward_metadata(forward_batch)

        self.common_template(forward_batch, kv_indices, call_fn)

    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int):
        self.cuda_graph_kv_indices = torch.zeros(
            (self.speculative_num_steps, max_bs * self.max_context_len),
            dtype=torch.int32,
            device="cuda",
        )

        for i in range(self.speculative_num_steps - 1):
            self.attn_backends[i].init_cuda_graph_state(
                max_bs, max_num_tokens, kv_indices_buf=self.cuda_graph_kv_indices[i]
            )

    def init_forward_metadata_capture_cuda_graph(self, forward_batch: ForwardBatch):
        def call_fn(i, forward_batch):
            self.attn_backends[i].init_forward_metadata_capture_cuda_graph(
                forward_batch.batch_size,
                forward_batch.batch_size * self.topk,
                forward_batch.req_pool_indices,
                forward_batch.seq_lens,
                encoder_lens=None,
                forward_mode=ForwardMode.DECODE,
                spec_info=forward_batch.spec_info,
            )

        self.common_template(forward_batch, self.cuda_graph_kv_indices, call_fn)

    def init_forward_metadata_replay_cuda_graph(
        self, forward_batch: ForwardBatch, bs: int
    ):
        def call_fn(i, forward_batch):
            self.attn_backends[i].init_forward_metadata_replay_cuda_graph(
                bs,
                forward_batch.req_pool_indices,
                forward_batch.seq_lens,
                seq_lens_sum=-1,
                encoder_lens=None,
                forward_mode=ForwardMode.DECODE,
                spec_info=forward_batch.spec_info,
                seq_lens_cpu=forward_batch.seq_lens_cpu,
            )

        self.common_template(forward_batch, self.cuda_graph_kv_indices, call_fn)


def should_use_tensor_core(
    kv_cache_dtype: torch.dtype,
    num_attention_heads: int,
    num_kv_heads: int,
) -> bool:
    """
    Determine whether to use tensor cores for attention computation.

    Args:
        kv_cache_dtype: Data type of the KV cache
        num_attention_heads: Number of attention heads
        num_kv_heads: Number of key/value heads

    Returns:
        bool: Whether to use tensor cores
    """
    # Try to use environment variable first
    env_override = os.environ.get("SGLANG_FLASHINFER_USE_TENSOR_CORE")
    if env_override is not None:
        return env_override.lower() == "true"

    # Try to use _grouped_size_compiled_for_decode_kernels if available
    # This is for flashinfer <=0.1.6. Otherwise, there is an accuracy bug
    try:
        from flashinfer.decode import _grouped_size_compiled_for_decode_kernels

        if not _grouped_size_compiled_for_decode_kernels(
            num_attention_heads,
            num_kv_heads,
        ):
            return True
        else:
            return False
    except (ImportError, AttributeError):
        pass

    # Calculate GQA group size
    gqa_group_size = num_attention_heads // num_kv_heads

    # For Flashinfer, a GQA group size of at least 4 is needed to efficiently
    # use Tensor Cores, as it fuses the head group with the token dimension in MMA.
    if kv_cache_dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        return True
    elif kv_cache_dtype in (torch.float16, torch.half, torch.bfloat16):
        return gqa_group_size >= 4
    else:
        return False
