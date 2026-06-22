# 将 token-level IVF Index 改造成 QuestHeadWiseAlgorithm 接口形式

## Goal

将现有独立的 `Index` token-level IVF 聚类检索逻辑(python/sglang/srt/mem_cache/sparsity/algorithms/cluster_headwise_demo.py)，改造成与 `QuestHeadWiseAlgorithm`(python/sglang/srt/mem_cache/sparsity/algorithms/quest_headwise_algorithm.py) 类似的 `BaseSparseAlgorithmImpl`(python/sglang/srt/mem_cache/sparsity/algorithms/base_algorithm.py) 接口形式，使其可以在 SGLang sparse attention 框架中按 layer / request / head 返回候选 token ids。

## Current State

当前 `Index` 是一个独立索引类，主要流程是：

1. 初始化时从 FAISS index 中读取每个 KV head 的 centroid：

```python
self.l1_cent  # [n_kv_heads, n_list, head_dim]
```

2. `add(key)` 时对每个 token 的 key 做最近 centroid 分配：

```python
self.key_ids  # [n_kv_heads, total_tokens]
```

其中：

```python
key_ids[h, t] = token t 在 KV head h 上属于哪个 cluster
```

3. 通过 `_build_ivf_lists()` 构造 cluster 到 token 的倒排结构：

```python
self.key_position_ids  # [n_kv_heads, total_tokens]
self.ivf_start         # [n_kv_heads, n_list]
self.ivf_len           # [n_kv_heads, n_list]
```

4. query 时先取 top-k clusters：

```python
get_topk_clusters(query, topk)
```

5. 再根据 top-k clusters 返回其中所有 token ids：

```python
get_token_ids_from_clusters(topk_clusters)
```

当前问题是：
该类没有接入 `BaseSparseAlgorithmImpl` 的生命周期，也没有使用 `req_to_token_pool` / `token_to_kv_pool` / `forward_batch` 等 serving 框架中的 request/token 映射。

## Desired Behavior

改造后新增一个类似下面的类：

```python
class IVFTokenWiseAlgorithm(BaseSparseAlgorithmImpl):
    ...
```

它应当具备和 `QuestHeadWiseAlgorithm` 类似的接口：

```python
_initialize_representation_pools(...)
_compute_page_representations(...)
retrieve_topk(...)
```

但语义改为 token-level IVF：

1. 初始化阶段按 layer 加载 FAISS centroids。
2. 表示构建阶段从 `k_buffer` 中读取 token-level key。
3. 每个 token 分配到最近 centroid。
4. 为每个 layer 构建 token-level IVF 倒排表。
5. query 阶段先选 top-k clusters，再返回这些 clusters 中的 token ids。
6. 返回值格式对齐 sparse attention 框架：

```python
selected_indices  # [batch, q_heads, max_selected]
valid_lengths     # [batch, q_heads]
```

其中 `selected_indices` 存的是 logical token ids，而不是 page ids。

## Scope

本次修改包含以下模块。

### 1. 新增 algorithm class

新增：

```python
IVFTokenWiseAlgorithm(BaseSparseAlgorithmImpl)
```

职责是替代独立 `Index`，统一接入 sparse framework。

### 2. 初始化 per-layer 存储结构

将原来的单 layer 成员：

```python
self.l1_cent
self.key_ids
self.key_position_ids
self.ivf_start
self.ivf_len
self.cent_bin
```

改成按 layer 存储：

```python
self.l1_cent[layer_id]
self.key_ids[layer_id]
self.key_position_ids[layer_id]
self.ivf_start[layer_id]
self.ivf_len[layer_id]
self.cent_bin[layer_id]
self.token_valid[layer_id]
```

推荐形状：

```python
self.l1_cent[layer_id]          # [kv_heads, n_list, head_dim]
self.key_ids[layer_id]          # [total_tokens, kv_heads]
self.key_position_ids[layer_id] # [kv_heads, total_tokens]
self.ivf_start[layer_id]        # [kv_heads, n_list]
self.ivf_len[layer_id]          # [kv_heads, n_list]
self.cent_bin[layer_id]         # [kv_heads, n_list]
self.token_valid[layer_id]      # [total_tokens]
```

### 3. 改造 `_initialize_representation_pools`

对应 `QuestHeadWiseAlgorithm._initialize_representation_pools()`。

需要完成：

1. 从 `token_to_kv_pool.get_key_buffer(start_layer)` 推断：

```python
head_num
head_dim
```

2. 为每个 layer 加载 FAISS centroids：

```python
self.l1_cent[layer_id] = ...
```

3. 初始化 token-level metadata tensor：

```python
self.key_ids[layer_id]
self.token_valid[layer_id]
self.key_position_ids[layer_id]
self.ivf_start[layer_id]
self.ivf_len[layer_id]
self.cent_bin[layer_id]
```

### 4. 改造 `_compute_page_representations`

虽然接口名仍然叫 `_compute_page_representations`，但内部语义应改成 token-level representation update。

它应该：

1. 根据 `reqs`、`seq_lens`、`start_page`、`end_page` 找到需要更新的 token 范围。
2. 通过 `req_to_token_pool.req_to_token` 得到 logical token。
3. 通过 `token_to_kv_pool` 映射到 physical token。
4. 从 `k_buffer` 读取 key：

```python
keys = k_buffer[phys_tok]  # [num_tokens, kv_heads, head_dim]
```

5. 对每个 token、每个 KV head 分配最近 centroid：

```python
cluster_id = argmin(cdist(key, l1_cent))
```

6. 写入：

```python
self.key_ids[layer_id][logical_token] = cluster_id
self.token_valid[layer_id][logical_token] = True
```

7. 重建或增量更新 IVF 倒排结构。

### 5. 新增 cluster 到 token 的 retrieval helper

保留代码1中的核心能力：

```python
_get_token_ids_from_clusters(...)
```

输入：

```python
topk_clusters  # [batch, kv_heads, group, topk]
```

输出：

```python
token_ids   # padded token ids
token_lens  # valid length
```

但是在新框架中最终需要 reshape / expand 成：

```python
selected_indices  # [batch, q_heads, max_selected]
valid_lengths     # [batch, q_heads]
```

### 6. 改造 `retrieve_topk`

`retrieve_topk` 是最终对外接口。

它应该：

1. 读取：

```python
queries
layer_id
req_pool_indices
sparse_mask
forward_batch.seq_lens
forward_batch.sparse_start_lens
```

2. 对每个 request 计算 candidate token range：

```python
[start_len, seq_len)
```

3. 对 query 计算 top-k clusters：

```python
topk_clusters = query · centroid
```

4. 从 IVF 倒排表取出这些 clusters 内的 token ids。
5. 过滤掉不属于当前 request candidate range 的 token。
6. 按 query head 返回 token ids。
7. 返回：

```python
selected_indices, valid_lengths
```

## Out of Scope

本次不做以下事情：

1. 不修改 attention kernel。
2. 不修改 KV cache allocator。
3. 不重新设计 sparse attention 的 top-k 策略。
4. 不实现 page-level Quest bounding-box scoring。
5. 不保证与原 Quest page selection 结果一致。
6. 不在本次处理 FAISS index 的重新训练流程。
7. 不把 token-level IVF 强行转成 page-level 输出，除非下游 kernel 仍然只接受 page ids。

## Constraints

### 1. 不破坏 BaseSparseAlgorithmImpl 接口

新的类必须保留框架调用入口：

```python
_initialize_representation_pools(...)
_compute_page_representations(...)
retrieve_topk(...)
```

即使内部已经不是 page-level，也不要改外部调用签名。

### 2. 返回格式必须兼容下游

`retrieve_topk` 必须返回：

```python
selected_indices: torch.Tensor
valid_lengths: torch.Tensor
```

推荐 dtype：

```python
selected_indices.dtype == torch.int32
valid_lengths.dtype == torch.int32
```

### 3. GQA head mapping 不能错

KV head 和 Q head 的关系必须保持：

```python
group = q_heads // kv_heads
```

每个 KV head 的 IVF 结果要扩展到对应的 query heads。

### 4. token ownership 不能混

不同 request 的 token 不能互相泄漏。

从 IVF cluster 取出的 token ids 必须再用当前 request 的 token range 过滤：

```python
start_len <= token_id < seq_len
```

如果 token id 是 physical token，还需要映射回 logical token；如果返回 logical token，则必须保证下游接受 logical token。

### 5. recent token 策略需要明确

如果现有框架依赖 `num_recent_pages`，token-level IVF 需要定义对应策略，例如：

```python
num_recent_tokens = self.config.top_k_recent
```

或者临时将 recent 逻辑关闭。

不能继续直接使用：

```python
num_recent_pages
```

否则语义会错。

## Acceptance Criteria

完成后应满足：

1. 新增 `IVFTokenWiseAlgorithm`，继承 `BaseSparseAlgorithmImpl`。
2. 可以按 layer 初始化 FAISS centroid。
3. 可以从 `k_buffer` 中读取 token-level key 并完成聚类分配。
4. 每个 token 的 cluster id 可查询：

```python
self.key_ids[layer_id]
```

5. 每个 cluster 内的 token ids 可查询：

```python
self.key_position_ids[layer_id]
self.ivf_start[layer_id]
self.ivf_len[layer_id]
```

6. `retrieve_topk(...)` 能返回：

```python
selected_indices  # [batch, q_heads, max_selected]
valid_lengths     # [batch, q_heads]
```

7. `selected_indices` 中不包含其他 request 的 token。
8. 空 cluster 不会被选中。
9. sparse disabled 时返回空结果。
10. 对 GQA 模型，Q head 和 KV head 的映射正确。

## Notes / Risks

### 1. token id 类型最容易混淆

需要明确 `selected_indices` 返回的是：

* logical token id
* physical token id
* 还是 request-local token position

这三者不能混用。

建议优先返回 request-local logical token position，除非下游 kernel 明确需要 physical token id。

### 2. `_compute_page_representations` 名字和语义不一致

为了兼容框架，函数名可以不改，但内部实际做的是 token-level representation。

建议在注释里明确：

```python
# Despite the method name, this implementation builds token-level IVF reps.
```

### 3. IVF 倒排表重建成本

每次更新 token 后全量 `_build_ivf_lists()` 简单但可能贵。

第一版可以先全量重建，保证正确性；后续再做增量维护。

### 4. FAISS centroid 训练粒度要匹配

如果 FAISS index 原来是基于 page mean 训练的，现在直接用于 token-level key，分布可能不匹配。

最好重新训练 token-level centroid。

### 5. top-k cluster 不等于 top-k token

IVF 返回的是 cluster 内所有 token，数量可能远大于 `config.top_k`。

如果下游要求固定 top-k token，需要额外做 token-level rerank。

本次默认行为是：

```text
top-k clusters -> all tokens inside selected clusters -> 根据hisparse config的topk的数量，进行对all tokens inside selected clusters进行截断
```

### 6. ordering 需要稳定

返回 token ids 前建议排序：

```python
selected = selected.sort(dim=-1).values
```

这样可以保持 causal / position order，避免 attention kernel 侧出现顺序假设问题。

### 7. lifecycle 要和 KV cache 对齐

当 request 结束、KV cache slot 被复用时，对应 token 的 `token_valid` 和 IVF metadata 必须被清理或覆盖。

否则旧 request token 可能污染新 request 检索结果。
