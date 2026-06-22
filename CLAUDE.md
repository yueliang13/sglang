# SGLang Runtime (srt/) 架构概览

## 代码环境
使用uv构造的虚拟环境: .venv/bin

## 核心子目录与职责

| 目录 | 职责 |
|---|---|
| `managers/` | 调度与管理层：`scheduler.py`（请求调度）、`tokenizer_manager.py`（tokenize/detokenize）、`tp_worker.py`（张量并行工作进程） |
| `layers/` | 模型算子层：attention、linear、MoE、quantization、rotary_embedding、sampler 等 |
| `models/` | 各种模型架构实现（DeepSeek、LLaMA、Baichuan、ChatGLM、DBRX 等） |
| `model_executor/` | 模型执行器，负责模型推理的实际执行 |
| `mem_cache/` | KV cache 内存管理（RadixAttention 的核心） |
| `sampling/` | 采样策略实现 |
| `speculative/` | 推测解码（speculative decoding） |
| `constrained/` | 约束解码 / 正则表达式引导生成 |
| `entrypoints/` | 服务入口（HTTP/OpenAI 兼容 API） |
| `distributed/` | 分布式推理通信 |
| `lora/` | LoRA 适配器支持 |
| `multimodal/` | 多模态输入处理（图像、视频等） |
| `disaggregation/` | PD 分离部署（Prefill/Decode 分离） |
| `compilation/` | 图编译优化（CUDA Graph 等） |
| `observability/` | 可观测性（metrics、logging） |
| `platforms/` | 硬件平台抽象（NVIDIA、AMD、TPU 等） |
| `tokenizer/` | Tokenizer 封装 |
| `hardware_backend/` | 硬件后端适配 |

## `mem_cache/` 子目录与职责

| 目录 | 职责 |
|---|---|
| `cpp_radix_tree/` | C++ 实现的 radix tree，用于更高性能的前缀缓存树结构 |
| `hybrid_cache/` | Hybrid/HiCache 控制逻辑，组合 GPU、CPU、外部存储等多级 cache |
| `sparsity/` | HiSparse 相关逻辑，用稀疏 KV / 稀疏 attention 降低长上下文 cache 成本 |
| `sparsity/algorithms/` | 具体稀疏算法实现，如 Quest、DeepSeek NSA |
| `sparsity/backend/` | 稀疏算法对接 attention backend，如 FlashAttention、NSA backend |
| `sparsity/core/` | 稀疏 cache 的核心协调器和配置 |
| `storage/` | HiCache 的外部/后端存储抽象入口 |
| `storage/aibrix_kvcache/` | Aibrix KV cache 后端 |
| `storage/eic/` | EIC 存储后端 |
| `storage/hf3fs/` | HF3FS 文件系统存储后端 |
| `storage/lmcache/` | LMCache 集成后端 |
| `storage/mooncake_store/` | Mooncake 存储后端 |
| `storage/nixl/` | NIXL 存储/传输后端 |
| `storage/simm/` | SiMM 存储后端 |
| `unified_cache_components/` | UnifiedRadixCache 的组件化实现，统一 Full attention、SWA、Mamba cache |

## 数据流

```
请求 → entrypoints/ → tokenizer_manager.py → scheduler.py → model_executor/ → layers/ + models/
                                ↑                      ↓
                          mem_cache/            distributed/
```

1. `entrypoints/` 接收 HTTP 请求，转发给 `tokenizer_manager.py`
2. `tokenizer_manager.py` 做 tokenize 后将请求发往 `scheduler.py`
3. `scheduler.py` 负责批调度，管理 `mem_cache/` 中的 KV cache
4. `model_executor/` 调用 `layers/` 和 `models/` 执行实际推理
5. 分布式场景由 `distributed/` 处理通信p