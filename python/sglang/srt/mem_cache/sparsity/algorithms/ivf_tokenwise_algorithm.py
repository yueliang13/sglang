"""Token-level IVF sparse attention algorithm.

This ports the standalone token-level IVF clustering retrieval (originally
sketched in ``cluster_headwise_demo.py``) into the HiSparse framework as a
``BaseSparseAlgorithmImpl`` subclass that operates at ``page_size == 1``.

Design (see humanize_docs/ivf_plan.md for the full plan and decisions):

* Per-layer centroids are loaded from a configured tensor artifact (no runtime
  ``faiss`` dependency, no hard-coded path).
* Persistent assignment metadata (``key_ids`` / ``token_valid`` / ``slot_epoch``)
  is keyed by the global allocator slot obtained from
  ``req_to_token_pool.req_to_token``; ``retrieve_topk`` emits request-local token
  positions, which the existing ``SparseAlgorithmRuntime`` head-wise path
  ownership-filters, dedups, sorts and truncates.
* Retrieval is a request-scoped membership scan over the request's own tokens
  (no global inverted list); a per-slot epoch tag prevents stale/reused slots
  from leaking across requests.
"""

import logging

import torch

from sglang.srt.mem_cache.sparsity.algorithms.base_algorithm import (
    BaseSparseAlgorithmImpl,
)

logger = logging.getLogger(__name__)

_SUPPORTED_METRICS = ("l2", "ip")
_EPS = 1e-8


class IVFTokenWiseAlgorithm(BaseSparseAlgorithmImpl):
    """Token-level IVF cluster retrieval over a shared, slot-keyed KV pool."""

    def __init__(self, config, device: torch.device, **kwargs):
        super().__init__(config, device, **kwargs)

        # page_size is token-level only; a non-1 page_size would make the
        # runtime interpret returned positions as page ids (token*page_size).
        if self.page_size != 1:
            raise ValueError(
                f"IVFTokenWiseAlgorithm requires page_size == 1, got {self.page_size}"
            )

        extra = config.sparse_extra_config
        self.nlist = int(extra.get("nlist", 0))
        self.n_probe = int(extra.get("n_probe", 0))
        # top_k is the final selected-token budget (SparseConfig top-level field).
        self.top_k = int(config.top_k)
        # Centroid artifact path; required before pools are initialized.
        self.centroid_path = extra.get("centroid_path", None)
        # Metric is authoritatively declared by the artifact; this is a hint only.
        self._configured_metric = extra.get("metric", None)

        if self.nlist <= 0:
            raise ValueError(f"nlist must be > 0, got {self.nlist}")
        if not (1 <= self.n_probe <= self.nlist):
            raise ValueError(
                f"n_probe must satisfy 1 <= n_probe <= nlist ({self.nlist}), "
                f"got {self.n_probe}"
            )
        if self.top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {self.top_k}")

        # Per-layer state (populated in _initialize_representation_pools).
        self.l1_cent = {}  # layer_id -> [kv_heads, n_list, head_dim]
        self.key_ids = {}  # layer_id -> [num_slots, kv_heads] cluster id per slot/head
        self.token_valid = {}  # layer_id -> [num_slots] bool
        self.slot_epoch = {}  # layer_id -> [num_slots] int64 owner epoch
        self.metric = None
        self.kv_heads = None
        self.head_dim = None

        # Global monotonic epoch counter + per-request current epoch. A slot is
        # only selectable for a request if its stored epoch matches the request's
        # current epoch, which excludes stale writes from a previous slot owner.
        self._epoch_counter = 0
        self.req_epoch = None  # [max_pool_size] int64

    # ------------------------------------------------------------------
    # Centroid artifact loading (no faiss, no hard-coded path)
    # ------------------------------------------------------------------
    def _load_centroid_artifact(self):
        """Load and shallow-validate the centroid artifact.

        Artifact schema (a dict saved via ``torch.save``)::

            {
              "metric": "l2" | "ip",          # optional, default "l2"
              "centroids": {layer_id(int): FloatTensor[kv_heads, n_list, head_dim]},
            }
        """
        if self.centroid_path is None:
            raise ValueError(
                "IVFTokenWiseAlgorithm requires sparse_extra_config['centroid_path']"
            )
        artifact = torch.load(self.centroid_path, map_location="cpu", weights_only=False)
        if not isinstance(artifact, dict) or "centroids" not in artifact:
            raise ValueError(
                "Centroid artifact must be a dict containing a 'centroids' mapping"
            )
        metric = artifact.get("metric", self._configured_metric or "l2")
        metric = str(metric).lower()
        if metric not in _SUPPORTED_METRICS:
            raise ValueError(
                f"Unsupported centroid metric '{metric}'; supported: {_SUPPORTED_METRICS}"
            )
        centroids = artifact["centroids"]
        if not isinstance(centroids, dict):
            raise ValueError("Centroid artifact 'centroids' must be a layer_id->tensor dict")
        return centroids, metric

    def _initialize_representation_pools(
        self, start_layer: int, end_layer: int, total_num_pages: int
    ):
        key_buf = self.token_to_kv_pool.get_key_buffer(start_layer)
        self.kv_heads = int(key_buf.shape[1])
        self.head_dim = int(key_buf.shape[2])

        centroids, metric = self._load_centroid_artifact()
        self.metric = metric

        for layer_id in range(start_layer, end_layer):
            if layer_id not in centroids:
                raise ValueError(
                    f"Centroid artifact missing layer {layer_id} "
                    f"(need every layer in [{start_layer}, {end_layer}))"
                )
            cent = centroids[layer_id]
            if not torch.is_tensor(cent) or not torch.is_floating_point(cent):
                raise ValueError(
                    f"Centroid for layer {layer_id} must be a floating tensor"
                )
            if tuple(cent.shape) != (self.kv_heads, self.nlist, self.head_dim):
                raise ValueError(
                    f"Centroid for layer {layer_id} has shape {tuple(cent.shape)}, "
                    f"expected {(self.kv_heads, self.nlist, self.head_dim)}"
                )
            if not torch.isfinite(cent).all():
                raise ValueError(f"Centroid for layer {layer_id} contains non-finite values")
            self.l1_cent[layer_id] = cent.to(
                device=self.device, dtype=torch.float32
            ).contiguous()

            self.key_ids[layer_id] = torch.full(
                (total_num_pages, self.kv_heads),
                -1,
                dtype=torch.int64,
                device=self.device,
            )
            self.token_valid[layer_id] = torch.zeros(
                total_num_pages, dtype=torch.bool, device=self.device
            )
            self.slot_epoch[layer_id] = torch.zeros(
                total_num_pages, dtype=torch.int64, device=self.device
            )

        max_pool_size = self.req_to_token_pool.req_to_token.shape[0]
        self.req_epoch = torch.zeros(
            max_pool_size, dtype=torch.int64, device=self.device
        )

        logger.info(
            "Initialized IVFTokenWise pools: %d slots, %d layers, kv_heads=%d, "
            "head_dim=%d, nlist=%d, n_probe=%d, top_k=%d, metric=%s",
            total_num_pages,
            end_layer - start_layer,
            self.kv_heads,
            self.head_dim,
            self.nlist,
            self.n_probe,
            self.top_k,
            self.metric,
        )

    # ------------------------------------------------------------------
    # Metric helpers (assignment + probing must use the same metric)
    # ------------------------------------------------------------------
    def _assign_clusters(self, keys: torch.Tensor, centroids: torch.Tensor) -> torch.Tensor:
        """Assign each (token, kv_head) key to its nearest centroid.

        keys: [n, kv_heads, head_dim] (float32); centroids: [kv_heads, n_list, head_dim].
        Returns [n, kv_heads] int64 cluster ids.
        """
        n, kvh, _ = keys.shape
        out = torch.empty((n, kvh), dtype=torch.int64, device=keys.device)
        cents = centroids.to(keys.device)
        for h in range(kvh):
            ch = cents[h]
            if self.metric == "l2":
                dist = torch.cdist(keys[:, h, :], ch)  # [n, n_list]
                out[:, h] = torch.argmin(dist, dim=-1)
            else:  # ip
                kn = keys[:, h, :] / (
                    keys[:, h, :].norm(dim=-1, keepdim=True) + _EPS
                )
                cn = ch / (ch.norm(dim=-1, keepdim=True) + _EPS)
                out[:, h] = torch.argmax(kn @ cn.t(), dim=-1)
        return out

    def _cluster_scores(self, q_vec: torch.Tensor, cent: torch.Tensor) -> torch.Tensor:
        """Score every centroid for a single query head.

        q_vec: [head_dim]; cent: [n_list, head_dim]. Returns [n_list] (higher=better).
        """
        cent = cent.to(q_vec.device)
        if self.metric == "l2":
            return -torch.linalg.vector_norm(cent - q_vec.unsqueeze(0), dim=-1)
        qn = q_vec / (q_vec.norm() + _EPS)
        cn = cent / (cent.norm(dim=-1, keepdim=True) + _EPS)
        return cn @ qn

    # ------------------------------------------------------------------
    # Representation construction
    # ------------------------------------------------------------------
    def _compute_page_representations(
        self,
        layer_id: int,
        reqs: torch.Tensor,
        seq_lens: torch.Tensor,
        start_page,
        end_page: torch.Tensor,
        k_buffer: torch.Tensor,
    ):
        # Despite the inherited method name, this builds token-level IVF reps.
        is_prefill = isinstance(start_page, int)
        if is_prefill:
            start = torch.full_like(end_page, start_page)
            # Bump a fresh epoch per request once per prefill (at the first layer
            # of this algorithm's range). Construction runs once per request, so
            # the epoch stays stable across the request's decode steps.
            if layer_id == self.start_layer:
                for r in reqs.tolist():
                    self._epoch_counter += 1
                    self.req_epoch[int(r)] = self._epoch_counter
        else:
            start = start_page

        req_to_token = self.req_to_token_pool.req_to_token
        max_req_tokens = req_to_token.shape[1]
        num_slots = self.token_valid[layer_id].shape[0]
        translate = getattr(
            self.token_to_kv_pool, "translate_loc_from_full_to_hisparse_device", None
        )
        cents = self.l1_cent[layer_id]

        for idx in range(reqs.shape[0]):
            r = int(reqs[idx].item())
            s = int(start[idx].item())
            e = int(end_page[idx].item())
            if e <= s:
                continue
            pos = torch.arange(s, e, device=req_to_token.device)
            raw_slots = req_to_token[r, pos.clamp(0, max_req_tokens - 1)].to(torch.long)
            # Mask (never clamp) invalid/unallocated slot ids: clamping would
            # alias them onto a real boundary slot and corrupt its metadata.
            slot_valid = (raw_slots >= 0) & (raw_slots < num_slots)
            if not bool(slot_valid.any()):
                continue
            slots = raw_slots[slot_valid]

            device_slots = translate(slots) if translate is not None else slots
            device_slots = device_slots.clamp(0, k_buffer.shape[0] - 1)
            keys = k_buffer[device_slots].to(torch.float32)
            clusters = self._assign_clusters(keys, cents)

            self.key_ids[layer_id][slots] = clusters
            self.token_valid[layer_id][slots] = True
            self.slot_epoch[layer_id][slots] = int(self.req_epoch[r].item())

        return None

    # ------------------------------------------------------------------
    # Retrieval (request-scoped membership scan)
    # ------------------------------------------------------------------
    def retrieve_topk(
        self,
        queries: torch.Tensor,
        layer_id: int,
        req_pool_indices: torch.Tensor,
        sparse_mask: torch.Tensor,
        **kwargs,
    ):
        forward_batch = kwargs.get("forward_batch")
        if forward_batch is None or not hasattr(forward_batch, "seq_lens"):
            raise ValueError("forward_batch with seq_lens is required for TopK retrieval")

        device = queries.device
        seq_lens = forward_batch.seq_lens.to(device)
        start_lens = getattr(
            forward_batch, "sparse_start_lens", torch.zeros_like(seq_lens)
        ).to(device)

        # Normalize queries to [bs, q_heads, head_dim].
        if queries.dim() == 2:
            bs, hidden = queries.shape
            if self.head_dim and hidden % self.head_dim == 0:
                queries = queries.view(bs, hidden // self.head_dim, self.head_dim)
            else:
                raise ValueError(
                    f"Cannot infer q_heads from query hidden size {hidden}"
                )
        elif queries.dim() != 3:
            raise ValueError(f"Unsupported query shape: {tuple(queries.shape)}")

        bs = queries.shape[0]
        q_head_num = queries.shape[1]
        kv_heads = self.kv_heads
        if q_head_num % kv_heads != 0:
            raise ValueError(
                f"Query heads {q_head_num} not divisible by KV heads {kv_heads}"
            )
        group = q_head_num // kv_heads

        req_to_token = self.req_to_token_pool.req_to_token
        max_req_tokens = req_to_token.shape[1]
        num_slots = self.token_valid[layer_id].shape[0]
        key_ids = self.key_ids[layer_id]
        token_valid = self.token_valid[layer_id]
        slot_epoch = self.slot_epoch[layer_id]
        cents = self.l1_cent[layer_id]

        # per_request_indices[i][h] = 1D int32 tensor of request-local positions
        per_request_indices = []
        max_selected = 1

        for i in range(bs):
            req = int(req_pool_indices[i].item())
            head_selections = [
                torch.empty(0, dtype=torch.int32, device=device)
                for _ in range(q_head_num)
            ]

            start_len = int(start_lens[i].item())
            seq_len = int(seq_lens[i].item())
            cand_len = seq_len - start_len

            if bool(sparse_mask[i].item()) and cand_len > 0:
                pos = torch.arange(start_len, seq_len, device=device)
                raw_slots = req_to_token[req, pos.clamp(0, max_req_tokens - 1)].to(
                    torch.long
                )
                # Mask (never clamp) invalid slot ids: a clamped -1/out-of-range
                # slot would alias onto a real slot and could leak it.
                slot_valid = (raw_slots >= 0) & (raw_slots < num_slots)
                slots = raw_slots.clamp(0, num_slots - 1)

                req_ep = int(self.req_epoch[req].item())
                keep = (
                    slot_valid
                    & token_valid[slots]
                    & (slot_epoch[slots] == req_ep)
                )

                if keep.any():
                    keep_idx = keep.nonzero(as_tuple=False).squeeze(-1)
                    cand_pos = pos[keep_idx]  # request-local positions
                    cand_cl_all = key_ids[slots][keep_idx]  # [n_keep, kv_heads]
                    q_i = queries[i].to(torch.float32)  # [q_heads, head_dim]

                    for qh in range(q_head_num):
                        kv = qh // group
                        score = self._cluster_scores(q_i[qh], cents[kv])  # [n_list]
                        cand_cl = cand_cl_all[:, kv]  # [n_keep]
                        sel = self._select_head(cand_pos, cand_cl, score)
                        if sel.numel() > 0:
                            head_selections[qh] = sel.to(torch.int32)
                            max_selected = max(max_selected, int(sel.numel()))

            per_request_indices.append(head_selections)

        selected_indices = torch.full(
            (bs, q_head_num, max_selected), -1, dtype=torch.int32, device=device
        )
        valid_lengths = torch.zeros(
            (bs, q_head_num), dtype=torch.int32, device=device
        )
        for i in range(bs):
            for qh in range(q_head_num):
                sel = per_request_indices[i][qh]
                n = int(sel.numel())
                if n > 0:
                    selected_indices[i, qh, :n] = sel
                    valid_lengths[i, qh] = n

        return selected_indices, valid_lengths

    def _select_head(
        self,
        cand_pos: torch.Tensor,
        cand_cl: torch.Tensor,
        score: torch.Tensor,
    ) -> torch.Tensor:
        """Select up to top_k request-local positions for one query head.

        Probe the top ``min(n_probe, occupied_clusters)`` clusters by score
        (ties: lower cluster id), then take members ordered by cluster score
        (desc), cluster id (asc), position (asc), capped at top_k.
        """
        if cand_pos.numel() == 0:
            return cand_pos

        occupied = torch.unique(cand_cl)  # ascending cluster ids, only non-empty
        occ_scores = score[occupied]
        # Order occupied clusters by score desc, tie-break lower cluster id.
        # occupied is already ascending; a stable descending sort on score keeps
        # lower cluster id first within equal scores.
        order = torch.argsort(occ_scores, descending=True, stable=True)
        eff = min(self.n_probe, occupied.numel())
        probe = occupied[order][:eff]

        in_probe = torch.isin(cand_cl, probe)
        if not in_probe.any():
            return torch.empty(0, dtype=cand_pos.dtype, device=cand_pos.device)

        sel_pos = cand_pos[in_probe]
        sel_cl = cand_cl[in_probe]
        sel_score = score[sel_cl]

        # Stable multi-key ordering: position asc, then cluster id asc, then
        # score desc -> final primary score desc, secondary cluster id asc,
        # tertiary position asc.
        o1 = torch.argsort(sel_pos, stable=True)
        o2 = torch.argsort(sel_cl[o1], stable=True)
        chain = o1[o2]
        o3 = torch.argsort(sel_score[chain], descending=True, stable=True)
        final = chain[o3]

        return sel_pos[final][: self.top_k]
