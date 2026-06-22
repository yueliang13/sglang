"""
Head-wise Quest sparse attention algorithm.

This implementation is the head-wise Quest variant scaffold. It currently
retains the original Quest computation and will be adapted to preserve the
head dimension in page scoring and Top-K selection.
"""

import logging

import torch

from sglang.srt.mem_cache.sparsity.algorithms.base_algorithm import (
    BaseSparseAlgorithmImpl,
)

logger = logging.getLogger(__name__)


class QuestHeadWiseAlgorithm(BaseSparseAlgorithmImpl):
    """Head-wise Quest page selection using bounding-box criticality."""

    def __init__(self, config, device: torch.device, **kwargs):
        super().__init__(config, device, **kwargs)
        self.page_k_min = {}
        self.page_k_max = {}
        self.page_valid = {}

    def _initialize_representation_pools(
        self, start_layer: int, end_layer: int, total_num_pages: int
    ):
        key_buf = self.token_to_kv_pool.get_key_buffer(start_layer)
        head_num, head_dim = key_buf.shape[1], key_buf.shape[2]

        for layer_id in range(start_layer, end_layer):
            self.page_k_min[layer_id] = torch.zeros(
                (total_num_pages, head_num, head_dim),
                dtype=torch.float32,
                device=self.device,
            )
            self.page_k_max[layer_id] = torch.zeros_like(self.page_k_min[layer_id])
            self.page_valid[layer_id] = torch.zeros(
                total_num_pages, dtype=torch.bool, device=self.device
            )

        logger.info(
            "Initialized head-wise Quest page reps: %d pages, %d layers, "
            "head_num=%d, head_dim=%d",
            total_num_pages,
            end_layer - start_layer,
            head_num,
            head_dim,
        )

    def _compute_page_representations(
        self,
        layer_id: int,
        reqs: torch.Tensor,
        seq_lens: torch.Tensor,
        start_page,
        end_page: torch.Tensor,
        k_buffer: torch.Tensor,
    ):
        if isinstance(start_page, int):
            start_page = torch.full_like(end_page, start_page)

        device = k_buffer.device
        req_to_token = self.req_to_token_pool.req_to_token
        n = reqs.shape[0]
        max_pages = int((end_page - start_page).max().item())
        if max_pages <= 0:
            return torch.ones(n, dtype=torch.bool, device=device)

        pg_off = torch.arange(max_pages, device=device).unsqueeze(0)
        pg_id = start_page.unsqueeze(1) + pg_off
        pg_mask = pg_id < end_page.unsqueeze(1)

        tok_start = pg_id * self.page_size
        tok_off = torch.arange(self.page_size, device=device).view(1, 1, -1)
        tok_pos = tok_start.unsqueeze(2) + tok_off
        tok_mask = (
            tok_pos
            < (tok_start + self.page_size).clamp(max=seq_lens.unsqueeze(1)).unsqueeze(2)
        ) & pg_mask.unsqueeze(2)

        logical_tok = req_to_token[
            reqs.view(n, 1, 1).expand(n, max_pages, self.page_size),
            tok_pos.clamp(0, req_to_token.shape[1] - 1),
        ]
        if hasattr(
            self.token_to_kv_pool, "translate_loc_from_full_to_hisparse_device"
        ):
            phys_tok = (
                self.token_to_kv_pool.translate_loc_from_full_to_hisparse_device(
                    logical_tok
                )
            )
        else:
            phys_tok = logical_tok
        page_ready = torch.all(~tok_mask | (phys_tok > 0), dim=2)
        tok_mask = tok_mask & (phys_tok > 0)
        phys_tok = phys_tok.clamp(0, k_buffer.shape[0] - 1)

        keys = k_buffer[phys_tok].to(torch.float32)
        mask = tok_mask.unsqueeze(-1).unsqueeze(-1)

        page_min = torch.where(mask, keys, torch.full_like(keys, float("inf"))).amin(
            dim=2
        )
        page_max = torch.where(mask, keys, torch.full_like(keys, float("-inf"))).amax(
            dim=2
        )

        logical_pg = (
            req_to_token[
                reqs.unsqueeze(1).expand(n, max_pages),
                tok_start.clamp(0, req_to_token.shape[1] - 1),
            ]
            // self.page_size
        )

        idx = (pg_mask & page_ready).nonzero(as_tuple=False)
        if idx.numel() == 0:
            return page_ready.all(dim=1)

        target_pages = logical_pg[idx[:, 0], idx[:, 1]].clamp(
            0, self.page_k_min[layer_id].shape[0] - 1
        )
        self.page_k_min[layer_id][target_pages] = page_min[idx[:, 0], idx[:, 1]]
        self.page_k_max[layer_id][target_pages] = page_max[idx[:, 0], idx[:, 1]]
        self.page_valid[layer_id][target_pages] = True
        return page_ready.all(dim=1)

    def _retrieve_page_scores(
        self,
        layer_id: int,
        phys_pages: torch.Tensor,
        req_pool_indices: torch.Tensor,
        queries: torch.Tensor,
    ) -> torch.Tensor:
        # Clamp pages to valid storage range
        phys_pages_clamped = phys_pages.clamp(0, self.page_k_min[layer_id].shape[0] - 1)

        k_min = self.page_k_min[layer_id][phys_pages_clamped]
        k_max = self.page_k_max[layer_id][phys_pages_clamped]
        valid_mask = self.page_valid[layer_id][phys_pages_clamped]
        # Preserve Q heads and expand each KV head to its GQA query-head group.
        head_dim = k_min.shape[-1]
        if queries.dim() == 2:
            bs, hidden = queries.shape
            if hidden % head_dim != 0:
                raise ValueError(
                    f"Head-wise Quest query hidden size {hidden} not divisible "
                    f"by head_dim {head_dim}"
                )
            q_heads = hidden // head_dim
            q = queries.view(bs, q_heads, head_dim)
        elif queries.dim() == 3:
            q = queries
        else:
            raise ValueError(
                f"Unsupported query shape for head-wise Quest: {queries.shape}"
            )

        kv_heads = k_min.shape[-2]
        q_heads = q.shape[1]
        if q_heads % kv_heads != 0:
            raise ValueError(
                f"Query heads {q_heads} not divisible by KV heads {kv_heads}"
            )

        group = q_heads // kv_heads
        if group > 1:
            k_min = k_min.repeat_interleave(group, dim=2)
            k_max = k_max.repeat_interleave(group, dim=2)

        # q:       [batch, 1,        q_head, head_dim]
        # k_min/max:[batch, page_num, q_head, head_dim]
        # scores:  [batch, q_head, page_num]
        q = q.to(k_min.dtype).unsqueeze(1)
        criticality = torch.where(q >= 0, q * k_max, q * k_min).sum(dim=-1)
        criticality = criticality.permute(0, 2, 1)
        criticality = torch.where(
            valid_mask[:, None, :],
            criticality,
            torch.full_like(criticality, float("-inf")),
        )

        return criticality

    def retrieve_topk(
        self,
        queries: torch.Tensor,
        layer_id: int,
        req_pool_indices: torch.Tensor,
        sparse_mask: torch.Tensor,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return head-wise logical page indices."""
        forward_batch = kwargs.get("forward_batch")
        if forward_batch is None:
            raise ValueError(
                "forward_batch with seq_lens is required for TopK retrieval"
            )

        seq_lens = forward_batch.seq_lens.to(queries.device)
        start_lens = getattr(
            forward_batch,
            "sparse_start_lens",
            torch.zeros_like(seq_lens),
        ).to(queries.device)
        req_to_token = self.req_to_token_pool.req_to_token
        max_req_tokens = req_to_token.shape[1]
        q_head_num = queries.shape[1]
        per_request_indices = []
        per_request_lengths = []

        for batch_idx in range(len(req_pool_indices)):
            start_len = int(start_lens[batch_idx].item())
            candidate_len = int(seq_lens[batch_idx].item()) - start_len
            num_pages = (candidate_len + self.page_size - 1) // self.page_size
            if not sparse_mask[batch_idx] or num_pages <= self.num_recent_pages:
                per_request_indices.append(
                    torch.empty(
                        (q_head_num, 0), dtype=torch.int32, device=queries.device
                    )
                )
                per_request_lengths.append(
                    torch.zeros(q_head_num, dtype=torch.int32, device=queries.device)
                )
                continue

            start_page = start_len // self.page_size
            page_idx = start_page + torch.arange(
                num_pages, device=queries.device
            )
            page_start_token = req_to_token[
                req_pool_indices[batch_idx],
                (page_idx * self.page_size).clamp(0, max_req_tokens - 1),
            ]
            physical_pages = (page_start_token // self.page_size).unsqueeze(0)
            scores = self._retrieve_page_scores(
                layer_id,
                physical_pages,
                req_pool_indices[batch_idx : batch_idx + 1],
                queries[batch_idx : batch_idx + 1],
            ).squeeze(0)

            recent_start = max(num_pages - self.num_recent_pages, 0)
            scores = scores.clone()
            scores[..., recent_start:] = float("-inf")

            recent_pages = start_page + torch.arange(
                recent_start,
                min(recent_start + self.num_recent_pages, num_pages),
                device=queries.device,
                dtype=torch.int64,
            )
            target_pages = max(
                max(self.config.top_k // self.page_size, 1),
                recent_pages.numel(),
            )
            history_k = min(
                max(target_pages - recent_pages.numel(), 0),
                recent_start,
            )
            if history_k > 0:
                topk_idx = torch.topk(
                    scores, k=history_k, dim=-1, sorted=False
                ).indices
                topk_idx = topk_idx + start_page
            else:
                topk_idx = torch.empty(
                    (q_head_num, 0), dtype=torch.int64, device=queries.device
                )

            recent_pages = recent_pages.unsqueeze(0).expand(q_head_num, -1)
            selected = torch.cat([topk_idx, recent_pages], dim=-1)
            selected = selected.sort(dim=-1).values.to(torch.int32)
            per_request_indices.append(selected)
            per_request_lengths.append(
                torch.full(
                    (q_head_num,),
                    selected.shape[-1],
                    dtype=torch.int32,
                    device=queries.device,
                )
            )

        max_selected = max(
            (selected.shape[-1] for selected in per_request_indices), default=1
        )
        max_selected = max(max_selected, 1)
        selected_indices = torch.full(
            (len(req_pool_indices), q_head_num, max_selected),
            -1,
            dtype=torch.int32,
            device=queries.device,
        )
        valid_lengths = torch.zeros(
            (len(req_pool_indices), q_head_num),
            dtype=torch.int32,
            device=queries.device,
        )
        for batch_idx, selected in enumerate(per_request_indices):
            selected_indices[batch_idx, :, : selected.shape[-1]] = selected
            valid_lengths[batch_idx] = per_request_lengths[batch_idx]

        return selected_indices, valid_lengths
