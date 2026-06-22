class Index:
    def __init__(self, config: LlamaConfig, layer: int) -> None:
        self.l1_cent: torch.Tensor = None

        # key_ids[h, t] = token t in kv head h belongs to which cluster
        self.key_ids: torch.Tensor = None  # [n_kv_heads, total_tokens]

        # cent_bin[h, c] = how many tokens in cluster c of head h
        self.cent_bin: torch.Tensor = None  # [n_kv_heads, n_list]

        # IVF / CSR-style inverted list
        # key_position_ids[h] stores token ids sorted by cluster id
        self.key_position_ids: torch.Tensor = None  # [n_kv_heads, total_tokens]
        self.ivf_start: torch.Tensor = None         # [n_kv_heads, n_list]
        self.ivf_len: torch.Tensor = None           # [n_kv_heads, n_list]

        self.kvcache_len = 0

        self.n_list = config.nlist
        self.sparse_ratio = config.sparse_ratio
        self.dim = config.hidden_size // config.num_attention_heads
        self.n_heads = config.num_attention_heads
        self.n_kv_heads = config.num_key_value_heads
        model_name = config.model_name
        self.device = None

        for head in range(self.n_kv_heads):
            # 注意：如果现在按 token 聚类，最好这里加载 token-level 训练出来的 index
            index_path = (
                f"/home/liangyue/project/spare-attention/index/pg19/"
                f"{model_name}/IVF{self.n_list}/key_{layer}_{head}.index"
            )

            faiss_index = faiss.read_index(index_path)
            l1_cent_h = (
                faiss_index.quantizer
                .reconstruct_n()
                .unsqueeze(0)
                .to(torch.float16)
            )

            if self.l1_cent is None:
                self.l1_cent = l1_cent_h
            else:
                self.l1_cent = torch.cat((self.l1_cent, l1_cent_h), dim=0)

    def add(self, key: torch.Tensor, value: torch.Tensor = None, layer_idx=None) -> None:
        """
        Add token-level key states to the index.

        key shape: [bsz, n_kv_heads, seq_len, dim]
        only support batch size == 1

        语义：append 新 token。
        如果传入的是完整 KV cache，需要先 reset 或不要重复 cat。
        """
        if self.device is None:
            self.device = key.device

        if self.l1_cent.device != self.device:
            self.l1_cent = self.l1_cent.to(self.device, non_blocking=True)

        bsz, n_kv_heads, seq_len, head_dim = key.shape
        assert bsz == 1
        assert n_kv_heads == self.n_kv_heads
        assert head_dim == self.dim

        # token-level keys: [n_kv_heads, seq_len, dim]
        key_token = key.squeeze(0)

        # assign every token to nearest centroid
        # distances: [n_kv_heads, seq_len, n_list]
        distances = torch.cdist(
            key_token.to(torch.float32),
            self.l1_cent.to(torch.float32),
        )

        nearest_centroids = torch.argmin(distances, dim=-1)  # [n_kv_heads, seq_len]
        nearest_centroids = nearest_centroids.to(torch.long)
        del distances

        if self.key_ids is None:
            self.key_ids = nearest_centroids
        else:
            self.key_ids = torch.cat([self.key_ids, nearest_centroids], dim=1)

        self.kvcache_len = self.key_ids.shape[1]

        self._build_ivf_lists()

    def _build_ivf_lists(self) -> None:
        """
        Build tensorized inverted lists.

        key_ids:
            [n_kv_heads, total_tokens]

        key_position_ids:
            [n_kv_heads, total_tokens]
            token ids sorted by cluster id

        ivf_start / ivf_len:
            for cluster c in head h:
            tokens = key_position_ids[h, ivf_start[h, c] : ivf_start[h, c] + ivf_len[h, c]]
        """
        device = self.key_ids.device
        n_kv_heads, total_tokens = self.key_ids.shape

        # count tokens per cluster
        self.ivf_len = torch.zeros(
            (n_kv_heads, self.n_list),
            dtype=torch.long,
            device=device,
        )

        src = torch.ones_like(self.key_ids, dtype=torch.long)
        self.ivf_len.scatter_add_(dim=-1, index=self.key_ids, src=src)

        self.cent_bin = self.ivf_len

        self.ivf_start = torch.cumsum(self.ivf_len, dim=-1) - self.ivf_len

        # sort token ids by cluster id
        _, order = torch.sort(self.key_ids, dim=-1)

        token_ids = torch.arange(
            total_tokens,
            device=device,
            dtype=torch.long,
        ).unsqueeze(0).expand(n_kv_heads, total_tokens)

        self.key_position_ids = token_ids.gather(dim=-1, index=order)

    def get_topk_clusters(self, query: torch.Tensor, topk: int) -> torch.Tensor:
        """
        Return top-k cluster ids for each query.

        query shape:
            [bsz, n_heads, seq_len, dim]

        这里默认 decode 阶段，只用最后一个 query token。

        return:
            [bsz, n_kv_heads, num_group, topk]
        """
        bsz, _, seq_len, _ = query.shape
        num_group = self.n_heads // self.n_kv_heads

        # use last query token
        query = query[:, :, -1, :]  # [bsz, n_heads, dim]

        query_grouped = query.view(
            bsz,
            self.n_kv_heads,
            num_group,
            query.shape[-1],
        )

        # [bsz, n_kv_heads, num_group, n_list]
        d_l1_cent = torch.einsum(
            "bhgk,hck->bhgc",
            query_grouped,
            self.l1_cent.to(query_grouped.device),
        )

        if self.cent_bin is not None:
            mask_empty = self.cent_bin == 0
            mask_empty = mask_empty.unsqueeze(0).unsqueeze(2)
            d_l1_cent = d_l1_cent.masked_fill(
                mask_empty,
                torch.finfo(d_l1_cent.dtype).min,
            )

        topk = min(topk, self.n_list)

        _, topk_clusters = torch.topk(
            d_l1_cent,
            k=topk,
            dim=-1,
            largest=True,
            sorted=True,
        )

        return topk_clusters

    def get_token_ids_from_clusters(
        self,
        topk_clusters: torch.Tensor,
        sort_token_ids: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Given top-k clusters, return all token ids inside these clusters.

        topk_clusters shape:
            [bsz, n_kv_heads, num_group, topk]

        return:
            token_ids: [bsz, n_kv_heads, num_group, max_num_tokens]
                padded with -1

            token_lens: [bsz, n_kv_heads, num_group]
                valid token count
        """
        assert self.key_position_ids is not None
        assert self.ivf_start is not None
        assert self.ivf_len is not None

        device = topk_clusters.device
        bsz, n_kv_heads, num_group, topk = topk_clusters.shape

        all_token_ids = []
        all_lens = torch.zeros(
            (bsz, n_kv_heads, num_group),
            dtype=torch.long,
            device=device,
        )

        max_len = 0

        for b in range(bsz):
            for h in range(n_kv_heads):
                for g in range(num_group):
                    clusters = topk_clusters[b, h, g]

                    token_chunks = []

                    for c in clusters:
                        c = int(c.item())

                        start = int(self.ivf_start[h, c].item())
                        length = int(self.ivf_len[h, c].item())

                        if length > 0:
                            ids = self.key_position_ids[h, start : start + length]
                            token_chunks.append(ids)

                    if len(token_chunks) == 0:
                        token_ids = torch.empty(
                            0, dtype=torch.long, device=device
                        )
                    else:
                        token_ids = torch.cat(token_chunks, dim=0)

                        if sort_token_ids:
                            token_ids = torch.sort(token_ids).values

                    all_token_ids.append(token_ids)
                    all_lens[b, h, g] = token_ids.numel()
                    max_len = max(max_len, token_ids.numel())

        max_len = max(max_len, 1)

        padded_token_ids = torch.full(
            (bsz, n_kv_heads, num_group, max_len),
            -1,
            dtype=torch.long,
            device=device,
        )

        idx = 0
        for b in range(bsz):
            for h in range(n_kv_heads):
                for g in range(num_group):
                    token_ids = all_token_ids[idx]
                    padded_token_ids[b, h, g, : token_ids.numel()] = token_ids
                    idx += 1

        return padded_token_ids, all_lens

    def get_topk_token_ids(
        self,
        query: torch.Tensor,
        topk: int,
        sort_token_ids: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Convenience method.

        return:
            topk_clusters: [bsz, n_kv_heads, num_group, topk]
            token_ids:     [bsz, n_kv_heads, num_group, max_num_tokens]
            token_lens:    [bsz, n_kv_heads, num_group]
        """
        topk_clusters = self.get_topk_clusters(query, topk)

        token_ids, token_lens = self.get_token_ids_from_clusters(
            topk_clusters,
            sort_token_ids=sort_token_ids,
        )

        return topk_clusters, token_ids, token_lens