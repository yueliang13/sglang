import logging
from typing import TYPE_CHECKING

import torch

try:
    from sglang.jit_kernel.headwise_pages_to_tokens import headwise_pages_to_tokens
except Exception:
    headwise_pages_to_tokens = None

from sglang.srt.mem_cache.sparsity.core.sparse_coordinator import RequestTrackers
from sglang.srt.mem_cache.sparsity.factory import (
    create_sparse_algorithm,
    parse_hisparse_config,
)

if TYPE_CHECKING:
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

logger = logging.getLogger(__name__)


class SparseAlgorithmRuntime:
    """Backend-independent lifecycle for retrievable sparse algorithms."""

    def __init__(
        self,
        model_runner,
        token_to_kv_pool,
        req_to_token_pool,
        start_layer: int,
        end_layer: int,
    ):
        self.config = parse_hisparse_config(model_runner.server_args)
        if self.config.algorithm is None:
            self.algorithm = None
            return

        self.config.page_size = self.config.page_size or token_to_kv_pool.page_size
        self.config.min_sparse_prompt_len = (
            self.config.min_sparse_prompt_len or self.config.top_k + 1
        )
        self.algorithm = create_sparse_algorithm(
            self.config, torch.device(model_runner.device)
        )
        token_to_kv_pool.sparse_representation_num_tokens = (
            model_runner.token_to_kv_pool_allocator.size
        )
        self.start_layer = start_layer
        self.end_layer = end_layer
        self.states = RequestTrackers(
            max_pool_size=req_to_token_pool.req_to_token.shape[0],
            device=torch.device(model_runner.device),
            num_layers=end_layer - start_layer,
            min_sparse_prompt_len=self.config.min_sparse_prompt_len,
            max_context_len=req_to_token_pool.max_context_len,
        )
        self.algorithm.initialize_representation_pool(
            start_layer=start_layer,
            end_layer=end_layer,
            token_to_kv_pool=token_to_kv_pool,
            req_to_token_pool=req_to_token_pool,
            states=self.states,
        )
        logger.info(
            "SparseFlashInfer algorithm runtime initialized: algorithm=%s "
            "page_size=%d top_k=%d",
            type(self.algorithm).__name__,
            self.config.page_size,
            self.config.top_k,
        )

    @property
    def enabled(self) -> bool:
        return self.algorithm is not None

    def request_finished(self, req_pool_idx: int):
        if not self.enabled:
            return
        self.algorithm.request_finished(req_pool_idx)

    def update_representations(
        self,
        layer: "RadixAttention",
        forward_batch: "ForwardBatch",
        k_buffer: torch.Tensor,
    ) -> None:
        if not self.enabled:
            return

        if forward_batch.forward_mode.is_extend():
            if layer.layer_id == self.start_layer:
                for req_idx, prompt_len in zip(
                    forward_batch.req_pool_indices.tolist(),
                    forward_batch.seq_lens.tolist(),
                ):
                    self.states.register(req_idx, prompt_len)
            self.algorithm.construct_representations(
                layer_id=layer.layer_id,
                req_pool_indices=forward_batch.req_pool_indices,
                seq_lens=forward_batch.seq_lens,
                k_buffer=k_buffer,
                forward_batch=forward_batch,
            )
        elif forward_batch.forward_mode.is_decode_or_idle():
            self.algorithm.update_representations(
                layer_id=layer.layer_id,
                req_pool_indices=forward_batch.req_pool_indices,
                seq_lens=forward_batch.seq_lens,
                k_buffer=k_buffer,
                forward_batch=forward_batch,
            )

    def select_token_positions(
        self,
        queries: torch.Tensor,
        layer: "RadixAttention",
        forward_batch: "ForwardBatch",
        seq_lens: torch.Tensor,
        start_lens: torch.Tensor,
        target_lens: torch.Tensor,
        sparse_mask: torch.Tensor,
    ) -> torch.Tensor:
        profile_events = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
        profile_events[0].record()
        # sparse_mask = sparse_mask & (
        #     self.states.prompt_lens[forward_batch.req_pool_indices]
        #     >= self.config.min_sparse_prompt_len
        # )
        selected_pages, valid_page_lens = self.algorithm.retrieve_topk(
            queries=queries,
            layer_id=layer.layer_id,
            req_pool_indices=forward_batch.req_pool_indices,
            seq_lens=seq_lens,
            start_lens=start_lens,
        )
        profile_events[1].record()
        effective_sparse_mask = sparse_mask
        if selected_pages.dim() == 3:
            effective_sparse_mask = (
                valid_page_lens > 0
                if valid_page_lens.dim() == 1
                else torch.any(valid_page_lens > 0, dim=1)
            )
        output = self._pages_to_fixed_token_positions(
            selected_pages=selected_pages,
            valid_page_lens=valid_page_lens,
            seq_lens=seq_lens,
            target_lens=target_lens,
            sparse_mask=effective_sparse_mask,
            start_lens=start_lens,
        )
        profile_events[2].record()
        profile_events[-1].synchronize()
        logger.error(
            "SparseAlgorithmRuntime select_token_positions profile: layer=%d "
            "batch=%d selected_shape=%s target_max=%d "
            "retrieve_topk_ms=%.3f pages_to_tokens_ms=%.3f "
            "total_ms=%.3f",
            layer.layer_id,
            int(forward_batch.req_pool_indices.shape[0]),
            tuple(selected_pages.shape),
            int(target_lens.max().item()),
            profile_events[0].elapsed_time(profile_events[1]),
            profile_events[1].elapsed_time(profile_events[2]),
            profile_events[0].elapsed_time(profile_events[2]),
        )
        return output

    def _pages_to_fixed_token_positions(
        self,
        selected_pages: torch.Tensor,
        valid_page_lens: torch.Tensor,
        seq_lens: torch.Tensor,
        target_lens: torch.Tensor,
        sparse_mask: torch.Tensor,
        start_lens: torch.Tensor,
    ) -> torch.Tensor:
        if selected_pages.dim() == 3:
            return self._headwise_pages_to_fixed_token_positions(
                selected_pages,
                valid_page_lens,
                seq_lens,
                target_lens,
                sparse_mask,
                start_lens,
            )

        batch_size = len(seq_lens)
        max_tokens = int(target_lens.max().item())
        output = torch.full(
            (batch_size, max_tokens),
            -1,
            dtype=torch.int32,
            device=seq_lens.device,
        )
        page_offsets = torch.arange(
            self.config.page_size, device=seq_lens.device, dtype=torch.int64
        )

        for batch_idx in range(batch_size):
            target_len = int(target_lens[batch_idx].item())
            if target_len == 0:
                continue
            if not bool(sparse_mask[batch_idx].item()):
                output[batch_idx, :target_len] = torch.arange(
                    int(start_lens[batch_idx].item()),
                    int(start_lens[batch_idx].item()) + target_len,
                    dtype=torch.int32,
                    device=seq_lens.device,
                )
                continue

            page_count = int(valid_page_lens[batch_idx].item())
            pages = selected_pages[batch_idx, :page_count].to(torch.int64)
            tokens = (pages.unsqueeze(1) * self.config.page_size + page_offsets).reshape(
                -1
            )
            tokens = tokens[
                (tokens >= start_lens[batch_idx])
                & (tokens < seq_lens[batch_idx])
            ]
            tokens = torch.unique(tokens, sorted=True)

            if tokens.numel() < target_len:
                history_tokens = torch.arange(
                    int(start_lens[batch_idx].item()),
                    int(seq_lens[batch_idx].item()),
                    device=seq_lens.device,
                    dtype=torch.int64,
                )
                unselected_mask = ~torch.isin(history_tokens, tokens)
                missing_count = target_len - tokens.numel()
                fallback_tokens = history_tokens[unselected_mask][:missing_count]
                tokens = torch.cat([tokens, fallback_tokens]).sort().values

            output[batch_idx, :target_len] = tokens[:target_len].to(torch.int32)

        return output

    def _headwise_pages_to_fixed_token_positions(
        self,
        selected_pages: torch.Tensor,
        valid_page_lens: torch.Tensor,
        seq_lens: torch.Tensor,
        target_lens: torch.Tensor,
        sparse_mask: torch.Tensor,
        start_lens: torch.Tensor,
    ) -> torch.Tensor:
        if headwise_pages_to_tokens is not None:
            output = headwise_pages_to_tokens(
                selected_pages=selected_pages,
                valid_page_lens=valid_page_lens,
                seq_lens=seq_lens,
                target_lens=target_lens,
                sparse_mask=sparse_mask,
                start_lens=start_lens,
                page_size=self.config.page_size,
            )
            if output is not None:
                return output

        profile_events = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
        profile_events[0].record()
        batch_size, q_head_num, _ = selected_pages.shape
        max_tokens = int(target_lens.max().item())
        output = torch.full(
            (batch_size, q_head_num, max_tokens),
            -1,
            dtype=torch.int32,
            device=seq_lens.device,
        )
        profile_events[1].record()
        page_offsets = torch.arange(
            self.config.page_size, device=seq_lens.device, dtype=torch.int64
        )
        profile_events[2].record()

        for batch_idx in range(batch_size):
            target_len = int(target_lens[batch_idx].item())
            for head_idx in range(q_head_num):
                if target_len == 0:
                    continue
                if not bool(sparse_mask[batch_idx].item()):
                    output[batch_idx, head_idx, :target_len] = torch.arange(
                        int(start_lens[batch_idx].item()),
                        int(start_lens[batch_idx].item()) + target_len,
                        dtype=torch.int32,
                        device=seq_lens.device,
                    )
                    continue

                page_count = int(valid_page_lens[batch_idx, head_idx].item())
                pages = selected_pages[
                    batch_idx, head_idx, :page_count
                ].to(torch.int64)
                tokens = (
                    pages.unsqueeze(1) * self.config.page_size + page_offsets
                ).reshape(-1)
                tokens = tokens[
                    (tokens >= start_lens[batch_idx])
                    & (tokens < seq_lens[batch_idx])
                ]

                output[batch_idx, head_idx, :target_len] = tokens[
                    :target_len
                ].to(torch.int32)

        profile_events[3].record()
        profile_events[3].synchronize()
        logger.error(
            "SparseAlgorithmRuntime headwise pages_to_tokens profile: "
            "batch=%d q_heads=%d selected_pages=%d max_tokens=%d "
            "alloc_ms=%.3f offsets_ms=%.3f loop_ms=%.3f total_ms=%.3f",
            int(batch_size),
            int(q_head_num),
            int(selected_pages.shape[-1]),
            int(max_tokens),
            profile_events[0].elapsed_time(profile_events[1]),
            profile_events[1].elapsed_time(profile_events[2]),
            profile_events[2].elapsed_time(profile_events[3]),
            profile_events[0].elapsed_time(profile_events[3]),
        )
        return output
