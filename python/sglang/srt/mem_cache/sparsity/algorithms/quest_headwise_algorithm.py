"""
Head-wise Quest sparse attention algorithm.

This implementation is the head-wise Quest variant scaffold. It currently
retains the original Quest computation and will be adapted to preserve the
head dimension in page scoring and Top-K selection.
"""

import logging

import torch

try:
    from sglang.srt.mem_cache.sparsity.algorithms.quest_headwise_tilelang_kernel import (
        build_candidate_pages,
        quest_headwise_score,
    )
except Exception:
    build_candidate_pages = None
    quest_headwise_score = None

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
        self.cached_candidate_pages = None
        self.cached_candidate_page_lens = None
        self.cached_candidate_start_pages = None
        self.cached_candidate_valid = None
        self.cached_quest_metadata_data = {}
        self.topk_pages = self.config.top_k // self.page_size

    def _initialize_representation_pools(
        self, start_layer: int, end_layer: int, total_num_pages: int
    ):
        key_buf = self.token_to_kv_pool.get_key_buffer(start_layer)
        head_num, head_dim = key_buf.shape[1], key_buf.shape[2]
        rep_dtype = key_buf.dtype

        for layer_id in range(start_layer, end_layer):
            self.page_k_min[layer_id] = torch.zeros(
                (total_num_pages, head_num, head_dim),
                dtype=rep_dtype,
                device=self.device,
            )
            self.page_k_max[layer_id] = torch.zeros_like(self.page_k_min[layer_id])

        max_req = self.req_to_token_pool.req_to_token.shape[0]
        max_context_pages = (
            self.req_to_token_pool.max_context_len + self.page_size - 1
        ) // self.page_size
        self.cached_candidate_pages = torch.full(
            (max_req, max_context_pages),
            -1,
            dtype=torch.int32,
            device=self.device,
        )
        self.cached_candidate_page_lens = torch.zeros(
            max_req, dtype=torch.int32, device=self.device
        )
        self.cached_candidate_start_pages = torch.zeros(
            max_req, dtype=torch.int32, device=self.device
        )
        self.cached_candidate_valid = torch.zeros(
            max_req, dtype=torch.bool, device=self.device
        )
        metadata_pages = max(self.topk_pages, 1)
        for layer_id in range(start_layer, end_layer):
            self.cached_quest_metadata_data[layer_id] = torch.zeros(
                (max_req, metadata_pages, 2, 1, head_num, head_dim),
                dtype=rep_dtype,
                device=self.device,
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

        keys = k_buffer[phys_tok].to(self.page_k_min[layer_id].dtype)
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

        self._cache_candidate_pages(reqs, seq_lens)

        idx = (pg_mask & page_ready).nonzero(as_tuple=False)
        if idx.numel() == 0:
            return page_ready.all(dim=1)

        target_pages = logical_pg[idx[:, 0], idx[:, 1]].clamp(
            0, self.page_k_min[layer_id].shape[0] - 1
        )
        self.page_k_min[layer_id][target_pages] = page_min[idx[:, 0], idx[:, 1]]
        self.page_k_max[layer_id][target_pages] = page_max[idx[:, 0], idx[:, 1]]
        self._cache_quest_metadata(layer_id, reqs)
        return page_ready.all(dim=1)

    def _cache_quest_metadata(self, layer_id: int, reqs: torch.Tensor) -> None:
        """Pack page_k_max/page_k_min into fixed-length Quest metadata."""
        if (
            self.cached_candidate_pages is None
            or layer_id not in self.cached_quest_metadata_data
        ):
            return

        page_k_min = self.page_k_min[layer_id]
        page_k_max = self.page_k_max[layer_id]
        metadata_cache = self.cached_quest_metadata_data[layer_id]

        for req in reqs:
            req_idx = int(req.item())
            candidate_len = int(self.cached_candidate_page_lens[req_idx].item())
            metadata_cache[req_idx].zero_()
            if candidate_len <= 0:
                continue

            metadata_len = min(candidate_len, metadata_cache.shape[1])
            pages = self.cached_candidate_pages[req_idx, :metadata_len].to(torch.long)
            pages = pages.clamp(0, page_k_min.shape[0] - 1)
            metadata_cache[req_idx, :metadata_len, 0, 0] = page_k_max[pages]
            metadata_cache[req_idx, :metadata_len, 1, 0] = page_k_min[pages]

    def _cache_candidate_pages(
        self,
        reqs: torch.Tensor,
        seq_lens: torch.Tensor,
    ) -> None:
        if self.cached_candidate_pages is None:
            return

        req_to_token = self.req_to_token_pool.req_to_token
        for row in range(reqs.shape[0]):
            req_idx = reqs[row]
            self.cached_candidate_page_lens[req_idx] = 0
            self.cached_candidate_start_pages[req_idx] = 0
            self.cached_candidate_valid[req_idx] = True

            prompt_len = int(seq_lens[row].item())
            end = int(
                ((seq_lens[row] + self.page_size - 1) // self.page_size).item()
            )
            start = min(int(self.config.sink_page_num), end)
            candidate_len = end - start
            self.cached_candidate_start_pages[req_idx] = start
            if (
                candidate_len <= 0
                or candidate_len <= self.topk_pages
                or prompt_len < self.config.min_sparse_prompt_len
            ):
                continue
            page_idx = start + torch.arange(candidate_len, device=reqs.device)
            page_start_token = req_to_token[
                req_idx,
                (page_idx * self.page_size).clamp(0, req_to_token.shape[1] - 1),
            ]
            self.cached_candidate_pages[req_idx, :candidate_len] = (
                page_start_token // self.page_size
            ).to(torch.int32)
            self.cached_candidate_page_lens[req_idx] = candidate_len
            self.cached_candidate_start_pages[req_idx] = start
            self.cached_candidate_valid[req_idx] = True

    def _get_cached_candidate_pages(
        self,
        req_pool_indices: torch.Tensor,
    ):
        # if (
        #     self.cached_candidate_pages is None
        #     or self.cached_candidate_valid is None
        #     or self.cached_candidate_page_lens is None
        #     or self.cached_candidate_start_pages is None
        # ):
        #     return None

        cached_page_lens = self.cached_candidate_page_lens[req_pool_indices]
        candidate_pages = self.cached_candidate_pages[
            req_pool_indices, :
        ]
        return (
            candidate_pages,
            cached_page_lens,
            self.cached_candidate_start_pages[req_pool_indices],
        )

    def request_finished(self, req_pool_idx: int):
        if self.cached_candidate_page_lens is None:
            return
        self.cached_candidate_page_lens[req_pool_idx] = 0
        self.cached_candidate_start_pages[req_pool_idx] = 0
        self.cached_candidate_valid[req_pool_idx] = False
        for metadata_cache in self.cached_quest_metadata_data.values():
            metadata_cache[req_pool_idx].zero_()

    def retrieve_topk(
        self,
        queries: torch.Tensor,
        layer_id: int,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        start_lens: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return head-wise logical page indices."""
        q_head_num = queries.shape[1]
        profile_events = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
        profile_events[0].record()

        # candidate_result = self._get_cached_candidate_pages(
        #     req_pool_indices=req_pool_indices,
        # )
        candidate_page_lens = self.cached_candidate_page_lens[req_pool_indices]
        profile_events[1].record()

        # if not bool(torch.any(candidate_page_lens > 0).item()):
        #     batch = len(req_pool_indices)
        #     selected_indices = torch.full(
        #         (batch, q_head_num, 1),
        #         -1,
        #         dtype=torch.int32,
        #         device=queries.device,
        #     )
        #     valid_lengths = torch.zeros(
        #         (batch, q_head_num), dtype=torch.int32, device=queries.device
        #     )
        #     return selected_indices, valid_lengths

        scores = quest_headwise_score(
            queries,
            self.page_k_min[layer_id],
            self.page_k_max[layer_id],
            self.cached_candidate_pages[req_pool_indices],
            self.cached_candidate_page_lens[req_pool_indices],
        )
        profile_events[2].record()

        topk_idx = torch.topk(scores, k=self.topk_pages, dim=-1, sorted=False).indices
        profile_events[3].record()

        selected = topk_idx + self.cached_candidate_start_pages[req_pool_indices][:, None, None].to(topk_idx.dtype)

        profile_events[4].record()
        profile_events[4].synchronize()

        logger.error(
            "QuestHeadWise retrieve_topk profile: layer=%d batch=%d q_heads=%d "
            "candidate_setup_ms=%.3f"
            "score_ms=%.3f "
            "torch_topk_ms=%.3f postprocess_ms=%.3f total_ms=%.3f",
            layer_id,
            int(req_pool_indices.shape[0]),
            int(q_head_num),
            profile_events[0].elapsed_time(profile_events[1]),
            profile_events[1].elapsed_time(profile_events[2]),
            profile_events[2].elapsed_time(profile_events[3]),
            profile_events[3].elapsed_time(profile_events[4]),
            profile_events[0].elapsed_time(profile_events[4]),
        )
        return selected, candidate_page_lens
