# to be combined with the sparse coordinator class and sparse algorithm family

import logging
from typing import List, NamedTuple, Optional, Union

import torch

from sglang.srt.managers.schedule_batch import Req
from sglang.srt.mem_cache.hisparse_memory_pool import (
    DeepSeekV4HiSparseTokenToKVPoolAllocator,
    DeepSeekV4SingleKVPoolHost,
    HiSparseMHATokenToKVPool,
    HiSparseNSATokenToKVPool,
    HiSparseTokenToKVPoolAllocator,
)
from sglang.srt.mem_cache.memory_pool_host import (
    MHATokenToKVPoolHost,
    MLATokenToKVPoolHost,
)
from sglang.srt.utils import get_device_module

device_module = get_device_module()

from sglang.jit_kernel.hisparse import (
    load_cache_to_device_buffer_dsv4_mla,
    load_cache_to_device_buffer_mla,
)
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool

logger = logging.getLogger(__name__)


class HiSparseAct(NamedTuple):
    start_event: device_module.Event
    finish_event: device_module.Event
    req: Req


class HiSparseTokenStats(NamedTuple):
    device_tokens: int
    device_token_usage: float
    host_tokens: int
    host_token_usage: float


class HiSparseCoordinator:
    def __init__(
        self,
        req_to_token_pool: ReqToTokenPool,
        token_to_kv_pool_allocator: Union[
            HiSparseTokenToKVPoolAllocator,
            DeepSeekV4HiSparseTokenToKVPoolAllocator,
        ],
        top_k: int,
        device_buffer_size: int,
        device: str,
        tp_group,
        host_to_device_ratio: int = 2,
        sink_page_num: int = 0,
    ):
        self.req_to_token_pool = req_to_token_pool
        self.token_to_kv_pool_allocator = token_to_kv_pool_allocator
        self.top_k = top_k
        self.device_buffer_size = device_buffer_size
        self.device = device
        self.compress_ratio = self.token_to_kv_pool_allocator.compress_ratio

        self.is_dsv4_hisparse = isinstance(
            self.token_to_kv_pool_allocator, DeepSeekV4HiSparseTokenToKVPoolAllocator
        )
        if self.is_dsv4_hisparse:
            self.mem_pool_device = self.token_to_kv_pool_allocator.hisparse_kvcache
            host_size = self.token_to_kv_pool_allocator.size_full // self.compress_ratio
            self.mem_pool_host = DeepSeekV4SingleKVPoolHost(
                self.mem_pool_device, host_size, 1
            )
            self.item_size_bytes = (
                self.mem_pool_host.kv_cache_total_dim
                * self.mem_pool_host.dtype.itemsize
            )
        else:
            assert isinstance(
                self.token_to_kv_pool_allocator, HiSparseTokenToKVPoolAllocator
            )
            self.mem_pool_device: HiSparseNSATokenToKVPool | HiSparseMHATokenToKVPool = (
                self.token_to_kv_pool_allocator.get_kvcache()
            )
            if isinstance(self.mem_pool_device, HiSparseMHATokenToKVPool):
                self.mem_pool_host = MHATokenToKVPoolHost(
                    device_pool=self.mem_pool_device,
                    host_to_device_ratio=host_to_device_ratio,
                    host_size=0,
                    page_size=1,
                    layout="layer_first",
                )
            elif isinstance(self.mem_pool_device, HiSparseNSATokenToKVPool):
                self.mem_pool_host = MLATokenToKVPoolHost(
                    device_pool=self.mem_pool_device,
                    host_to_device_ratio=host_to_device_ratio,
                    host_size=0,
                    page_size=1,
                    layout="layer_first",
                    override_kv_cache_dim=self.mem_pool_device.kv_cache_dim,
                )
            else:
                raise TypeError(
                    "Unsupported HiSparse device pool: "
                    f"{type(self.mem_pool_device).__name__}"
                )
            self.item_size_bytes = self.mem_pool_host.token_stride_size

        max_num_req_slots = req_to_token_pool.req_to_token.shape[0]
        max_context_len = req_to_token_pool.max_context_len
        max_compressed_context_len = (
            max_context_len + self.compress_ratio - 1
        ) // self.compress_ratio

        # to have an extra page for new tokens
        self.padded_buffer_size = (
            self.device_buffer_size + self.mem_pool_device.page_size
        )

        self.req_to_device_buffer = torch.zeros(
            (max_num_req_slots, self.padded_buffer_size),
            dtype=torch.int64,
            device=device,
        )
        self.req_device_buffer_size = torch.zeros(
            max_num_req_slots, dtype=torch.int64, device="cpu"
        )
        self.req_to_host_pool = torch.full(
            (max_num_req_slots, max_compressed_context_len),
            -1,
            dtype=torch.int64,
            device=device,
        )

        self.write_staging_stream = device_module.Stream()
        self.decode_backup_stream = device_module.Stream()
        self.ack_staging_queue: List[HiSparseAct] = []
        self.decode_producer_stream = None
        self._backup_done_event = device_module.Event()
        self._has_pending_backup = False

        self.tp_group = tp_group
        self.tp_world_size = torch.distributed.get_world_size(group=self.tp_group)

        # initialize data structures for swap-in kernel
        layer_num = self.mem_pool_device.layer_num
        self.req_device_buffer_tokens = torch.full(
            (layer_num, max_num_req_slots, self.padded_buffer_size),
            -1,
            dtype=torch.int32,
            device=device,
        )
        self.req_device_buffer_token_locs = torch.full(
            (layer_num, max_num_req_slots, self.padded_buffer_size),
            -1,
            dtype=torch.int32,
            device=device,
        )
        self._lru_init = torch.arange(
            self.device_buffer_size, dtype=torch.int16, device=device
        )
        self.lru_slots = (
            self._lru_init.view(1, 1, -1)
            .repeat(layer_num, max_num_req_slots, 1)
            .contiguous()
        )
        self._device_buffer_arange_i32 = torch.arange(
            self.device_buffer_size, dtype=torch.int32, device=device
        )

        # Pre-allocated output buffer for swap_in_selected_pages (CUDA-graph safe)
        self.top_k_device_locs_buffer = torch.full(
            (max_num_req_slots, self.top_k), -1, dtype=torch.int32, device=device
        )
        self.raw_indices_buffer = torch.full(
            (max_num_req_slots, self.top_k), -1, dtype=torch.int32, device=device
        )
        # Scalar tensor: number of real (non-padded) requests in the batch.
        # Updated before each graph replay so padded blocks early-return.
        self.num_real_reqs = torch.zeros(1, dtype=torch.int32, device=device)

        # CPU flag: True means "skip backup on the next decode step" because
        # staging already backed up all prefill tokens.  Cleared after one step.
        self._skip_first_backup = [False] * max_num_req_slots

    def set_decode_producer_stream(self, stream) -> None:
        self.decode_producer_stream = stream

    def get_token_stats(self) -> HiSparseTokenStats:
        device_allocator = self.token_to_kv_pool_allocator.hisparse_attn_allocator
        device_capacity = device_allocator.size
        device_tokens = device_capacity - device_allocator.available_size()
        host_capacity = self.mem_pool_host.size
        host_tokens = host_capacity - self.mem_pool_host.available_size()
        return HiSparseTokenStats(
            device_tokens=device_tokens,
            device_token_usage=(
                device_tokens / device_capacity if device_capacity > 0 else 0.0
            ),
            host_tokens=host_tokens,
            host_token_usage=(
                host_tokens / host_capacity if host_capacity > 0 else 0.0
            ),
        )

    def admit_request_into_staging(self, req: Req) -> None:
        req.hisparse_staging = True

        full_kv_indices = self.req_to_token_pool.req_to_token[
            req.req_pool_idx, : len(req.fill_ids)
        ].to(dtype=torch.int64, copy=True)
        device_indices = (
            self.mem_pool_device.translate_loc_from_full_to_hisparse_device(
                full_kv_indices
            )
        )

        prefill_len = len(device_indices)
        if isinstance(self.mem_pool_device, HiSparseMHATokenToKVPool):
            logger.error(
                "MHA HiSparse staging start: req=%s req_pool_idx=%d tokens=%d",
                req.rid,
                req.req_pool_idx,
                prefill_len,
            )
        host_indices = self.mem_pool_host.alloc(prefill_len)
        if host_indices is None:
            logger.error(
                "HiSparse: host mem pool alloc failed for %d tokens (req %s)",
                prefill_len,
                req.rid,
            )
            raise RuntimeError(
                f"HiSparse host mem pool alloc failed for {prefill_len} tokens"
            )
        host_indices = host_indices.to(device=self.device)
        self.req_to_host_pool[req.req_pool_idx, :prefill_len] = host_indices

        start_event = device_module.Event()
        finish_event = device_module.Event()
        start_event.record()
        with device_module.stream(self.write_staging_stream):
            start_event.wait(self.write_staging_stream)
            self.mem_pool_host.backup_from_device_all_layer(
                self.mem_pool_device,
                host_indices,
                device_indices,
                io_backend="kernel",
            )
            finish_event.record()
            if host_indices.is_cuda:
                host_indices.record_stream(self.write_staging_stream)
            if device_indices.is_cuda:
                device_indices.record_stream(self.write_staging_stream)

        self.ack_staging_queue.append(HiSparseAct(start_event, finish_event, req))
        if isinstance(self.mem_pool_device, HiSparseMHATokenToKVPool):
            logger.error(
                "MHA HiSparse staging queued: req=%s pending=%d",
                req.rid,
                len(self.ack_staging_queue),
            )

    def admit_request_direct(self, req: Req) -> None:
        """Direct-to-host path: KV data already resides in host pool via RDMA.

        Skips staging DMA entirely. Only allocates a small device buffer
        (4KB) for decode-time swap-in, then marks the request as ready.
        Host indices were already written to req_to_host_pool.

        Metadata fixups after alloc_device_buffer():
        - alloc_device_buffer() sets device_buffer_tokens = [0, 1, ..., buf_size-1],
          which tells the swap-in kernel that those tokens are cached in the device
          buffer.  In the staging path this is correct (prefill filled the buffer),
          but here the buffer is empty.
        """
        if self.is_dsv4_hisparse:
            # TODO(dsv4): wire PD direct-to-host. Needs (a) load_to_device_per_layer
            raise NotImplementedError(
                "PD direct-to-host admission is not supported for dsv4 hisparse yet."
            )

        self.alloc_device_buffer(req)

        if req.kv_allocated_len <= self.device_buffer_size:
            # Short sequences (seq_len <= device_buffer_size): the kernel fast path
            # returns device_buffer_locs directly without any host loading, so we
            # must preload all tokens from host pool into the device buffer
            # TODO(hzh0425): Optimize this.
            self._preload_to_device_buffer(req)
        else:
            # Long sequence: reset device_buffer_tokens to -1 so the kernel
            # sees all slots as empty -> every top-k lookup is a miss -> host load.
            self.req_device_buffer_tokens[
                :, req.req_pool_idx, : self.device_buffer_size
            ] = -1

        req.hisparse_staging = False
        self._skip_first_backup[req.req_pool_idx] = True
        logger.debug("HiSparse: admitting request %s directly", req.rid)

    def _preload_to_device_buffer(self, req: Req) -> None:
        """Preload all tokens from host pool into the device buffer."""
        n = req.kv_allocated_len
        host_indices = self.req_to_host_pool[req.req_pool_idx, :n]
        device_locs = self.req_to_device_buffer[req.req_pool_idx, :n]

        for layer_id in range(self.mem_pool_device.layer_num):
            self.mem_pool_host.load_to_device_per_layer(
                self.mem_pool_device,
                host_indices,
                device_locs,
                layer_id,
                io_backend="kernel",
            )

    def alloc_device_buffer(self, req: Req) -> None:
        if self.is_dsv4_hisparse:
            allocated_len = len(req.fill_ids)
            alloc_size = self.padded_buffer_size
        else:
            allocated_len = req.kv_allocated_len
            page_size = self.mem_pool_device.page_size
            # Allocate only enough for current tokens (page-aligned).
            # When prefill already fills device_buffer_size, include the reserved page.
            alloc_size = min(
                ((allocated_len + page_size - 1) // page_size) * page_size,
                self.device_buffer_size,
            )
            if alloc_size == self.device_buffer_size:
                alloc_size = self.padded_buffer_size

        compressed_logical_indices = (
            self.mem_pool_device.translate_loc_from_full_to_compressed(
                self.req_to_token_pool.req_to_token[req.req_pool_idx, :allocated_len]
            )
        )
        compressed_len = len(compressed_logical_indices)

        buffer_indices = self.token_to_kv_pool_allocator.alloc_device_buffer(
            compressed_logical_indices, alloc_size
        )
        if buffer_indices is None:
            logger.error(
                "HiSparse: alloc_device_buffer failed for req %s "
                "(compressed_len=%d, alloc_size=%d)",
                req.rid,
                compressed_len,
                alloc_size,
            )
            raise RuntimeError("HiSparse alloc_device_buffer returned None")

        buffer_indices = buffer_indices.to(torch.int32)
        self.req_to_device_buffer[req.req_pool_idx, :alloc_size] = buffer_indices
        self.req_device_buffer_size[req.req_pool_idx] = alloc_size

        self.req_device_buffer_tokens[
            :, req.req_pool_idx, : self.device_buffer_size
        ] = self._device_buffer_arange_i32
        self.req_device_buffer_token_locs[:, req.req_pool_idx, :alloc_size] = (
            buffer_indices[:alloc_size]
        )
        if isinstance(self.mem_pool_device, HiSparseMHATokenToKVPool):
            logger.error(
                "MHA HiSparse device buffer allocated: req=%s "
                "allocated_len=%d slots=%d",
                req.rid,
                allocated_len,
                alloc_size,
            )

    def _grow_device_buffers(
        self,
        seq_lens: torch.Tensor,
        req_pool_indices: torch.Tensor,
        seq_lens_cpu: torch.Tensor,
        req_pool_indices_cpu: torch.Tensor,
    ) -> torch.Tensor:
        """Grow device buffers for requests whose sequence length exceeds current capacity."""
        current_caps = self.req_device_buffer_size[req_pool_indices_cpu]
        short_reqs_cpu = seq_lens_cpu <= self.device_buffer_size
        needs_grow_cpu = short_reqs_cpu & (seq_lens_cpu > current_caps)

        if torch.any(needs_grow_cpu):
            page_size = self.mem_pool_device.page_size
            grow_indices = torch.where(needs_grow_cpu)[0]

            # Compute all grow sizes on CPU, then do a single bulk allocation
            req_idxs = []
            old_caps = []
            new_caps = []
            grow_sizes = []
            total_grow = 0
            for i in grow_indices.tolist():
                req_idx = int(req_pool_indices_cpu[i])
                current_cap = int(current_caps[i])
                seq_len = int(seq_lens_cpu[i])

                new_cap = min(
                    ((seq_len + page_size - 1) // page_size) * page_size,
                    self.device_buffer_size,
                )
                if new_cap == self.device_buffer_size:
                    new_cap = self.padded_buffer_size
                grow_size = new_cap - current_cap
                if grow_size <= 0:
                    continue
                req_idxs.append(req_idx)
                old_caps.append(current_cap)
                new_caps.append(new_cap)
                grow_sizes.append(grow_size)
                total_grow += grow_size

            if total_grow > 0:
                all_new_indices = (
                    self.token_to_kv_pool_allocator.hisparse_attn_allocator.alloc(
                        total_grow
                    )
                )
                if all_new_indices is None:
                    logger.error(
                        "HiSparse: _grow_device_buffers bulk alloc failed "
                        "(total_grow=%d)",
                        total_grow,
                    )
                    raise RuntimeError(
                        f"HiSparse _grow_device_buffers failed (total_grow={total_grow})"
                    )

                offset = 0
                for req_idx, current_cap, new_cap, grow_size in zip(
                    req_idxs, old_caps, new_caps, grow_sizes
                ):
                    chunk = all_new_indices[offset : offset + grow_size]
                    offset += grow_size
                    self.req_to_device_buffer[req_idx, current_cap:new_cap] = chunk
                    self.req_device_buffer_token_locs[
                        :, req_idx, current_cap:new_cap
                    ] = chunk
                    self.req_device_buffer_size[req_idx] = new_cap

        reserved_positions = (seq_lens - 1).clamp(max=self.device_buffer_size)
        return self.req_to_device_buffer[req_pool_indices, reserved_positions]

    def has_ongoing_staging(self) -> bool:
        return len(self.ack_staging_queue) > 0

    def collect_ready_reqs(self) -> List[Req]:
        ready_reqs: List[Req] = []
        if len(self.ack_staging_queue) == 0:
            return ready_reqs

        finish_count = 0
        for _, finish_event, _ in self.ack_staging_queue:
            if not finish_event.query():
                break
            finish_count += 1
        queue_size = torch.tensor(finish_count, dtype=torch.int, device="cpu")
        if self.tp_world_size > 1:
            # synchronize TP workers to make sure the same update to scheduler
            torch.distributed.all_reduce(
                queue_size,
                op=torch.distributed.ReduceOp.MIN,
                group=self.tp_group,
            )
        finish_count = int(queue_size.item())
        while finish_count > 0:
            _, _, req = self.ack_staging_queue.pop(0)
            # prepare device buffer and update req
            self.alloc_device_buffer(req)
            self._skip_first_backup[req.req_pool_idx] = True
            req.hisparse_staging = False
            finish_count -= 1
            ready_reqs.append(req)
            if isinstance(self.mem_pool_device, HiSparseMHATokenToKVPool):
                logger.error(
                    "MHA HiSparse staging ready: req=%s device_buffer_slots=%d",
                    req.rid,
                    int(self.req_device_buffer_size[req.req_pool_idx]),
                )
        return ready_reqs

    def map_last_loc_to_buffer(
        self,
        seq_lens: torch.Tensor,
        out_cache_loc: torch.Tensor,
        req_pool_indices: torch.Tensor,
        seq_lens_cpu: torch.Tensor,
    ) -> None:
        req_pool_indices_cpu = req_pool_indices.cpu()

        self._eager_backup_previous_token(
            seq_lens, req_pool_indices, seq_lens_cpu, req_pool_indices_cpu
        )

        if not self.is_dsv4_hisparse:
            # Grow device buffers if needed and resolve the latest-token slot.
            reserved_buffer_loc = self._grow_device_buffers(
                seq_lens, req_pool_indices, seq_lens_cpu, req_pool_indices_cpu
            )
            self.req_device_buffer_token_locs[
                :, req_pool_indices, self.device_buffer_size
            ] = reserved_buffer_loc.to(torch.int32)

            # No need to clear prior mappings: the only consumer of the mapping
            # for past tokens is the swap-in kernel, and it goes through
            # top_k_device_locs returned by swap_in_selected_pages -- not via
            # mapping[old_out_cache_loc] -- so stale entries are harmless.
            compressed_locs = self.token_to_kv_pool_allocator.get_last_loc_compressed(
                out_cache_loc
            )
            self.mem_pool_device.full_to_hisparse_device_index_mapping[
                compressed_locs
            ] = reserved_buffer_loc
            return

        active_reqs = seq_lens % self.compress_ratio == 0
        if not torch.any(active_reqs):
            return

        active_seq_lens = seq_lens[active_reqs]
        active_out_cache_loc = out_cache_loc[active_reqs]
        active_req_pool_indices = req_pool_indices[active_reqs]

        compressed_seq_lens = active_seq_lens // self.compress_ratio
        reserved_positions = (compressed_seq_lens - 1).clamp(
            max=self.device_buffer_size
        )
        reserved_buffer_loc = self.req_to_device_buffer[
            active_req_pool_indices, reserved_positions
        ]

        self.req_device_buffer_token_locs[
            :, active_req_pool_indices, self.device_buffer_size
        ] = reserved_buffer_loc.to(torch.int32)

        compressed_locs = self.token_to_kv_pool_allocator.get_last_loc_compressed(
            active_out_cache_loc
        )
        self.mem_pool_device.full_to_hisparse_device_index_mapping[compressed_locs] = (
            reserved_buffer_loc
        )

    def _eager_backup_previous_token(
        self,
        seq_lens: torch.Tensor,
        req_pool_indices: torch.Tensor,
        seq_lens_cpu: torch.Tensor,
        req_pool_indices_cpu: torch.Tensor,
    ) -> None:
        """Back up the previous compressed token to host memory.

        Each newly produced compressed token (one per `compress_ratio` decode
        steps) must be backed up to host so the swap-in kernel can later
        recover it.

        Two cases are skipped:
        - The first decode step right after staging: all prefill tokens were
          already backed up during staging, so there is nothing new to save.
        - Steps where `(seq_len - 1) % compress_ratio != 0`: no new compressed
          token was produced this step.
        """
        # Build the list of batch positions that need a host backup.
        # Skip the first decode step after staging (prefill already backed up),
        # and skip non-aligned steps that did not produce a new compressed token.
        backup_indices = []
        for i in range(len(seq_lens_cpu)):
            req_idx = int(req_pool_indices_cpu[i])
            if self._skip_first_backup[req_idx]:
                self._skip_first_backup[req_idx] = False
                continue
            if (int(seq_lens_cpu[i]) - 1) % self.compress_ratio == 0:
                backup_indices.append(i)

        if not backup_indices:
            return

        backup_indices_gpu = torch.tensor(
            backup_indices, dtype=torch.int64, device=self.device
        )
        backup_req_indices = req_pool_indices[backup_indices_gpu]

        # The previous compressed token's position and its device buffer slot:
        #  compressed_pos = (seq_len - 1) // compress_ratio - 1
        #  - short: slot = compressed_pos          (within the regular buffer)
        #  - long:  slot = device_buffer_size      (the reserved slot)
        prev_seq_lens = seq_lens[backup_indices_gpu] - 1
        compressed_prev_seq_lens = prev_seq_lens // self.compress_ratio
        actual_compressed_pos = compressed_prev_seq_lens - 1

        buffer_slot = actual_compressed_pos.clamp(max=self.device_buffer_size)

        device_locs = self.req_to_device_buffer[backup_req_indices, buffer_slot]

        host_locs = self.mem_pool_host.alloc(len(device_locs))
        if host_locs is None:
            logger.error(
                "HiSparse: host mem pool alloc failed for %d decode backup tokens",
                len(device_locs),
            )
            raise RuntimeError(
                f"HiSparse host mem pool alloc failed for {len(device_locs)} decode backup tokens"
            )
        host_locs = host_locs.to(device=self.device)
        self.req_to_host_pool[backup_req_indices, actual_compressed_pos] = host_locs

        if isinstance(self.mem_pool_device, HiSparseMHATokenToKVPool):
            logger.error(
                "MHA HiSparse decode backup start: req_pool_indices=%s "
                "token_positions=%s device_locs=%s host_locs=%s",
                backup_req_indices.tolist(),
                actual_compressed_pos.tolist(),
                device_locs.tolist(),
                host_locs.tolist(),
            )

        self.wait_for_pending_backup()
        schedule_stream = device_module.current_stream()
        with device_module.stream(self.decode_backup_stream):
            self.decode_backup_stream.wait_stream(schedule_stream)
            if self.decode_producer_stream is not None:
                self.decode_backup_stream.wait_stream(self.decode_producer_stream)
            self.mem_pool_host.backup_from_device_all_layer(
                self.mem_pool_device,
                host_locs,
                device_locs,
                io_backend="kernel",
            )
            self._backup_done_event.record()
            if host_locs.is_cuda:
                host_locs.record_stream(self.decode_backup_stream)
            if backup_req_indices.is_cuda:
                backup_req_indices.record_stream(self.decode_backup_stream)
            if actual_compressed_pos.is_cuda:
                actual_compressed_pos.record_stream(self.decode_backup_stream)
            if device_locs.is_cuda:
                device_locs.record_stream(self.decode_backup_stream)
        self._has_pending_backup = True
        if isinstance(self.mem_pool_device, HiSparseMHATokenToKVPool):
            logger.error(
                "MHA HiSparse decode backup submitted: tokens=%d",
                len(device_locs),
            )

    def wait_for_pending_backup(self) -> None:
        if not self._has_pending_backup:
            return
        self._backup_done_event.wait(device_module.current_stream())
        self._has_pending_backup = False

    def naive_load_topk(
        self,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        top_k_tokens: torch.Tensor,
        layer_id: int,
    ) -> torch.Tensor:
        """Load top-k selected tokens into device memory and return their device indices.

        This is a naive per-request loop implementation for debugging/validation.
        Production code uses swap_in_selected_pages (JIT CUDA kernel) instead.

        Note: dsv4 hisparse is not supported — DeepSeekV4SingleKVPoolHost has no
        load_to_device_per_layer and indices live in compressed space. Currently
        only used as a kernel oracle in test_hisparse_unit.py (non-dsv4 path).

        Args:
            req_pool_indices: Pool indices for each request.  Shape: (num_reqs,)
            seq_lens: Sequence lengths for each request.  Shape: (num_reqs,)
            top_k_tokens: Selected token positions per request.  Shape: (num_reqs, top_k)
            layer_id: The layer to load KV cache for.

        Returns:
            Device KV cache indices for the selected tokens.  Shape: (num_reqs, top_k)
        """
        assert (
            not self.is_dsv4_hisparse
        ), "naive_load_topk is not implemented for dsv4 hisparse"
        num_reqs = req_pool_indices.size(0)
        top_k_indices = torch.full(
            (num_reqs, self.top_k), -1, dtype=torch.int32, device=self.device
        )

        for i in range(num_reqs):
            seq_len = int(seq_lens[i].item())
            top_n = min(seq_len, self.top_k)
            if top_n == 0:
                continue

            req_idx = int(req_pool_indices[i].item())
            selected_tokens = top_k_tokens[i, :top_n].to(dtype=torch.int64)

            assert torch.all(
                selected_tokens >= 0
            ), f"Req {req_idx}: selected tokens contain negative positions"
            assert torch.all(selected_tokens < seq_len), (
                f"Req {req_idx}: selected tokens {selected_tokens.tolist()} "
                f"out of range for seq_len={seq_len}"
            )

            if seq_len <= self.device_buffer_size:
                device_indices = self.req_to_device_buffer[req_idx, selected_tokens]
            else:
                device_indices = torch.empty(
                    top_n, dtype=torch.int64, device=self.device
                )

                is_latest_token = selected_tokens == (seq_len - 1)
                needs_host_load = ~is_latest_token

                device_indices[is_latest_token] = self.req_to_device_buffer[
                    req_idx, self.device_buffer_size
                ]

                num_to_load = int(needs_host_load.sum().item())
                if num_to_load > 0:
                    tokens_to_load = selected_tokens[needs_host_load]
                    host_locs = self.req_to_host_pool[req_idx, tokens_to_load]

                    invalid_mask = host_locs < 0
                    if torch.any(invalid_mask):
                        bad_positions = tokens_to_load[invalid_mask].tolist()
                        raise AssertionError(
                            f"Req {req_idx} (seq_len={seq_len}, layer={layer_id}): "
                            f"missing host backup at token positions {bad_positions}"
                        )

                    buffer_locs = self.req_to_device_buffer[req_idx, :num_to_load]
                    device_indices[needs_host_load] = buffer_locs

                    self.mem_pool_host.load_to_device_per_layer(
                        self.mem_pool_device,
                        host_locs,
                        buffer_locs,
                        layer_id,
                        io_backend="kernel",
                    )

            top_k_indices[i, :top_n] = device_indices.to(torch.int32)

        return top_k_indices

    def abort_staging_request(self, req: Req) -> None:
        """Remove a request from the staging queue and free its host + device resources.

        Must be called when aborting a request that has been admitted into staging
        but has not yet completed (i.e. req.hisparse_staging is True).
        """
        # Remove from staging queue
        self.ack_staging_queue = [
            act for act in self.ack_staging_queue if act.req is not req
        ]
        # Wait for any in-flight staging DMA to complete before freeing
        self.write_staging_stream.synchronize()

        prefill_len = len(req.fill_ids)
        allocated_locs = self.req_to_token_pool.req_to_token[
            req.req_pool_idx, :prefill_len
        ]
        self.token_to_kv_pool_allocator.free_hisparse(allocated_locs)

        # Free host memory that was allocated during admit_request_into_staging
        compressed_len = prefill_len // self.compress_ratio
        host_indices = self.req_to_host_pool[req.req_pool_idx, :compressed_len]
        host_indices = host_indices[host_indices >= 0]
        if host_indices.numel() > 0:
            self.mem_pool_host.free(host_indices)
        self.req_to_host_pool[req.req_pool_idx, :] = -1
        self._skip_first_backup[req.req_pool_idx] = False
        req.hisparse_staging = False

    def retract_req(self, req: Req) -> None:
        if req.hisparse_staging:
            self.abort_staging_request(req)
        else:
            self.request_finished(req)

    def request_finished(self, req: Req):
        # release resources only after the execution of a potential overlapped batch
        if self.decode_producer_stream is not None:
            device_module.current_stream().wait_stream(self.decode_producer_stream)
        self.wait_for_pending_backup()

        # Use kv_allocated_len (not seqlen): under speculative decoding the
        # allocator can over-allocate beyond the committed seqlen, and those
        # extra slots may carry stale mapping entries pointing at buffer slots
        # we just freed via free_hisparse_indices(all_hi). If left set, the
        # subsequent release_kv_cache -> allocator.free -> free_hisparse path
        # re-frees them (double-free into the page allocator's free list).
        allocated_len = req.kv_allocated_len
        compressed_len = allocated_len // self.compress_ratio

        # release memory -- only free actually-allocated buffer indices
        current_cap = int(self.req_device_buffer_size[req.req_pool_idx])
        if current_cap > 0:
            side_buf_hi = self.req_to_device_buffer[req.req_pool_idx, :current_cap]
            all_hi = torch.unique(side_buf_hi[side_buf_hi > 0])
            if all_hi.numel() > 0:
                self.token_to_kv_pool_allocator.free_hisparse_indices(all_hi)

        allocated_locs = self.req_to_token_pool.req_to_token[
            req.req_pool_idx, :allocated_len
        ]
        compressed_locs = self.mem_pool_device.translate_loc_from_full_to_compressed(
            allocated_locs
        )
        self.mem_pool_device.full_to_hisparse_device_index_mapping[compressed_locs] = 0

        host_indices = self.req_to_host_pool[req.req_pool_idx, :compressed_len]
        host_indices = host_indices[host_indices >= 0]
        if host_indices.numel() > 0:
            self.mem_pool_host.free(host_indices)

        # clear req info
        self.req_device_buffer_tokens[:, req.req_pool_idx, :] = -1
        self.req_device_buffer_token_locs[:, req.req_pool_idx, :] = -1
        self.req_to_device_buffer[req.req_pool_idx, :] = 0
        self.req_device_buffer_size[req.req_pool_idx] = 0
        self.req_to_host_pool[req.req_pool_idx, :] = -1
        self.lru_slots[:, req.req_pool_idx, :].copy_(self._lru_init)
        self._skip_first_backup[req.req_pool_idx] = False

    def swap_in_selected_pages(
        self,
        req_pool_indices: torch.Tensor,
        compressed_seq_lens: torch.Tensor,
        top_k_result: torch.Tensor,
        layer_id: int,
    ) -> torch.Tensor:
        """Swap selected top-k tokens into device memory and return their indices."""
        num_reqs = req_pool_indices.size(0)

        top_k_indices = self.top_k_device_locs_buffer[:num_reqs]
        top_k_indices.fill_(-1)

        # todo, adjustable for performance
        block_size = 1024
        swap_in_fn = (
            load_cache_to_device_buffer_dsv4_mla
            if self.is_dsv4_hisparse
            else load_cache_to_device_buffer_mla
        )
        swap_in_fn(
            top_k_tokens=top_k_result,
            device_buffer_tokens=self.req_device_buffer_tokens[layer_id],
            host_cache_locs=self.req_to_host_pool,
            device_buffer_locs=self.req_device_buffer_token_locs[layer_id],
            host_cache=self.mem_pool_host.kv_buffer[layer_id],
            device_buffer=self.mem_pool_device.kv_buffer[layer_id],
            top_k_device_locs=top_k_indices,
            req_pool_indices=req_pool_indices,
            seq_lens=compressed_seq_lens,
            lru_slots=self.lru_slots[layer_id],
            item_size_bytes=self.item_size_bytes,
            num_top_k=self.top_k,
            hot_buffer_size=self.device_buffer_size,
            page_size=1,
            block_size=block_size,
            num_real_reqs=self.num_real_reqs,
        )
        return top_k_indices


class MHAHiSparseCoordinator(HiSparseCoordinator):
    """HiSparse coordinator skeleton for MHA KV layout.

    This class reuses the token-wise lifecycle from HiSparseCoordinator by forcing
    compress_ratio to 1. Sparse MHA specific swap-in and attention metadata still
    need a dedicated implementation.
    """

    def __init__(
        self,
        req_to_token_pool: ReqToTokenPool,
        token_to_kv_pool_allocator: HiSparseTokenToKVPoolAllocator,
        top_k: int,
        device_buffer_size: int,
        device: str,
        tp_group,
        host_to_device_ratio: int = 2,
        sink_page_num: int = 0,
    ):
        # top_k = 1024
        super().__init__(
            req_to_token_pool=req_to_token_pool,
            token_to_kv_pool_allocator=token_to_kv_pool_allocator,
            top_k=top_k,
            device_buffer_size=device_buffer_size,
            device=device,
            tp_group=tp_group,
            host_to_device_ratio=host_to_device_ratio,
            sink_page_num=sink_page_num,
        )
        logger.error("MHA HiSparse coordinator initialized with top_k=%d", self.top_k)
        if not isinstance(self.mem_pool_device, HiSparseMHATokenToKVPool):
            raise TypeError(
                "MHAHiSparseCoordinator requires HiSparseMHATokenToKVPool, got "
                f"{type(self.mem_pool_device).__name__}"
            )
        if self.compress_ratio != 1:
            raise NotImplementedError(
                "MHAHiSparseCoordinator currently assumes token-wise KV "
                "without NSA-style compression."
            )
        max_num_req_slots = self.req_to_token_pool.req_to_token.shape[0]
        self.sink_page_num = sink_page_num
        self.max_sink_tokens = sink_page_num * self.mem_pool_device.page_size
        self.req_prefill_len = torch.zeros(
            max_num_req_slots, dtype=torch.int64, device="cpu"
        )
        self.req_sink_len = torch.zeros(
            max_num_req_slots, dtype=torch.int64, device="cpu"
        )
        self.req_to_sink_slots = torch.zeros(
            (max_num_req_slots, self.max_sink_tokens),
            dtype=torch.int64,
            device=self.device,
        )

        # Residency tracking for the fixed Top-K buffer. For each
        # (layer, req_pool_idx, kv_head, fixed_slot) this records the
        # request-local token position currently held in that slot's kv_head
        # slice, or -1 when the slot is empty. Because this MHA path uses
        # page_size == 1, the "page start token" is the token position itself.
        # Ownership is keyed by req_pool_idx (never by batch position) and is
        # invalidated on request finish/abort and on device-buffer (re)alloc, so
        # a reused pool slot can never inherit a previous request's residency.
        self.req_fixed_topk_resident_token_positions = torch.full(
            (
                self.mem_pool_device.layer_num,
                max_num_req_slots,
                self.mem_pool_device.head_num,
                self.top_k,
            ),
            -1,
            dtype=torch.int32,
            device=self.device,
        )
        # Page-level residency tracking for page_size > 1. For each
        # (layer, req_pool_idx, kv_head, fixed_page_slot) this records the
        # request-local logical page id currently held in that page slot's kv_head
        # slice, or -1 when empty. The physical fixed buffer stays token-slot based
        # (top_k = topk_page_num * page_size token slots); this tracks page
        # identity so the page-granularity set diff can skip whole resident pages.
        # Same req_pool_idx ownership + invalidation discipline as the token
        # tracking above. topk_page_num = top_k / page_size (>= 1).
        topk_page_num = self.top_k // self.mem_pool_device.page_size
        self.req_fixed_topk_resident_pages = torch.full(
            (
                self.mem_pool_device.layer_num,
                max_num_req_slots,
                self.mem_pool_device.head_num,
                max(topk_page_num, 1),
            ),
            -1,
            dtype=torch.int32,
            device=self.device,
        )
        # Runtime toggle (DEC-2): when True, verify-time swap-in reuses already
        # resident Top-K KV and only copies missing tokens; when False, the
        # unconditional copy path runs unchanged (the equivalence oracle). When
        # residency_counters is a device int64[4] tensor the stats kernel variant
        # accumulates [hit, miss, skipped_copy, loaded_copy]; None selects the
        # zero-overhead no-stats variant (production default).
        self.residency_skip_enabled = True
        self.residency_counters: Optional[torch.Tensor] = None

    def _clear_resident_tracking(self, req_pool_idx: int) -> None:
        """Invalidate all fixed Top-K residency for a request pool slot.

        Called on request finish/abort and on device-buffer (re)allocation /
        resize / reinitialization so a reused pool slot starts from clean
        ownership and no stale token or page is ever matched as resident.
        Clears BOTH the token-level and page-level tracking so either residency
        path is safe after a lifecycle event.
        """
        self.req_fixed_topk_resident_token_positions[:, req_pool_idx, :, :] = -1
        self.req_fixed_topk_resident_pages[:, req_pool_idx, :, :] = -1

    def abort_staging_request(self, req: Req) -> None:
        super().abort_staging_request(req)
        self._clear_resident_tracking(req.req_pool_idx)

    def alloc_device_buffer(self, req: Req) -> None:
        """Separate persistent Sink slots from coordinator-owned Top-K slots."""
        req_idx = req.req_pool_idx
        # A (re)allocated device buffer starts with no resident Top-K tokens.
        self._clear_resident_tracking(req_idx)
        allocated_len = req.kv_allocated_len
        page_size = self.mem_pool_device.page_size
        sink_len = min(allocated_len, self.max_sink_tokens)

        logical_indices = self.req_to_token_pool.req_to_token[
            req_idx, :allocated_len
        ]
        if allocated_len > 0 and hasattr(
            self.token_to_kv_pool_allocator, "mark_prefill_boundary"
        ):
            self.token_to_kv_pool_allocator.mark_prefill_boundary(
                logical_indices[-1]
            )
        sink_logical_indices = logical_indices[:sink_len]
        if sink_len > 0:
            sink_slots = (
                self.mem_pool_device.translate_loc_from_full_to_hisparse_device(
                    sink_logical_indices
                )
            )
            if torch.any(sink_slots <= 0):
                raise RuntimeError(
                    "MHA HiSparse Sink KV contains an invalid physical slot."
                )
            self.req_to_sink_slots[req_idx, :sink_len] = sink_slots

        history_logical_indices = logical_indices[sink_len:]
        history_len = allocated_len - sink_len
        alloc_size = min(
            ((history_len + page_size - 1) // page_size) * page_size,
            self.device_buffer_size,
        )
        if alloc_size > 0:
            buffer_indices = self.token_to_kv_pool_allocator.alloc_device_buffer(
                history_logical_indices, alloc_size
            )
            if buffer_indices is None:
                raise RuntimeError("MHA HiSparse Top-K buffer allocation failed")
            buffer_indices = buffer_indices.to(torch.int32)
            self.req_to_device_buffer[req_idx, :alloc_size] = buffer_indices
            self.req_device_buffer_token_locs[:, req_idx, :alloc_size] = (
                buffer_indices
            )
            self.req_device_buffer_tokens[:, req_idx, :alloc_size] = (
                self._device_buffer_arange_i32[:alloc_size]
            )

        self.req_device_buffer_size[req_idx] = alloc_size
        self.req_sink_len[req_idx] = sink_len
        logger.error(
            "MHA HiSparse buffers allocated: req=%s sink_slots=%d topk_slots=%d",
            req.rid,
            sink_len,
            alloc_size,
        )

    def admit_request_direct(self, req: Req) -> None:
        if self.max_sink_tokens > 0:
            raise NotImplementedError(
                "MHA HiSparse Sink requires local Prefill staging and is not "
                "supported by direct-to-host admission."
            )
        super().admit_request_direct(req)

    def collect_ready_reqs(self) -> List[Req]:
        ready_reqs = super().collect_ready_reqs()
        for req in ready_reqs:
            self.req_prefill_len[req.req_pool_idx] = req.kv_allocated_len
        return ready_reqs

    def _eager_backup_previous_token(
        self,
        seq_lens: torch.Tensor,
        req_pool_indices: torch.Tensor,
        seq_lens_cpu: torch.Tensor,
        req_pool_indices_cpu: torch.Tensor,
    ) -> None:
        """Keep decode-generated KV resident on GPU until request release."""
        return

    def map_last_loc_to_buffer(
        self,
        seq_lens: torch.Tensor,
        out_cache_loc: torch.Tensor,
        req_pool_indices: torch.Tensor,
        seq_lens_cpu: torch.Tensor,
    ) -> None:
        """Expose allocator-owned decode physical slots without remapping them."""
        del seq_lens, seq_lens_cpu
        physical_locs = (
            self.mem_pool_device.translate_loc_from_full_to_hisparse_device(
                out_cache_loc
            )
        )
        if torch.any(physical_locs <= 0):
            raise RuntimeError(
                "MHA HiSparse decode slots must have allocator-owned physical mappings."
            )

        self.req_device_buffer_token_locs[
            :, req_pool_indices, self.device_buffer_size
        ] = physical_locs.to(torch.int32)

    def request_finished(self, req: Req):
        """Release coordinator-owned resources and preserve decode mappings."""
        if self.decode_producer_stream is not None:
            device_module.current_stream().wait_stream(self.decode_producer_stream)
        self.wait_for_pending_backup()

        req_idx = req.req_pool_idx
        current_cap = int(self.req_device_buffer_size[req_idx])
        if current_cap > 0:
            fixed_buffer_locs = self.req_to_device_buffer[req_idx, :current_cap]
            fixed_buffer_locs = torch.unique(
                fixed_buffer_locs[fixed_buffer_locs > 0]
            )
            if fixed_buffer_locs.numel() > 0:
                self.token_to_kv_pool_allocator.free_hisparse_indices(
                    fixed_buffer_locs
                )

        host_indices = self.req_to_host_pool[req_idx]
        host_indices = host_indices[host_indices >= 0]
        if host_indices.numel() > 0:
            self.mem_pool_host.free(host_indices)

        # Decode logical-to-physical mappings remain intact here. The subsequent
        # release_kv_cache() call frees them through allocator.free().
        self.req_device_buffer_tokens[:, req_idx, :] = -1
        self.req_device_buffer_token_locs[:, req_idx, :] = -1
        self.req_to_device_buffer[req_idx, :] = 0
        self.req_device_buffer_size[req_idx] = 0
        self.req_to_host_pool[req_idx, :] = -1
        if self.max_sink_tokens > 0:
            self.req_to_sink_slots[req_idx, :] = 0
        self.lru_slots[:, req_idx, :].copy_(self._lru_init)
        self._skip_first_backup[req_idx] = False
        self.req_prefill_len[req_idx] = 0
        self.req_sink_len[req_idx] = 0
        self._clear_resident_tracking(req_idx)

    def swap_in_selected_pages(
        self,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        top_k_result: torch.Tensor,
        layer_id: int,
    ) -> torch.Tensor:
        """PyTorch reference implementation of MHA KV swap-in."""
        num_reqs = req_pool_indices.size(0)
        top_k_device_locs = self.top_k_device_locs_buffer[:num_reqs]
        top_k_device_locs.fill_(-1)

        host_k = self.mem_pool_host.k_buffer[layer_id]
        host_v = self.mem_pool_host.v_buffer[layer_id]
        device_k = self.mem_pool_device.k_buffer[layer_id]
        device_v = self.mem_pool_device.v_buffer[layer_id]

        for batch_idx in range(num_reqs):
            req_idx = int(req_pool_indices[batch_idx].item())
            seq_len = int(seq_lens[batch_idx].item())
            selected_tokens = top_k_result[batch_idx]
            valid_mask = (selected_tokens >= 0) & (selected_tokens < seq_len)
            valid_positions = torch.nonzero(valid_mask, as_tuple=False).flatten()

            buffer_locs = self.req_device_buffer_token_locs[layer_id, req_idx]
            if seq_len <= self.device_buffer_size:
                token_positions = selected_tokens[valid_positions].to(torch.long)
                top_k_device_locs[batch_idx, valid_positions] = buffer_locs[
                    token_positions
                ]
                logger.error(
                    "MHA HiSparse swap-in fast path: layer=%d req_pool_idx=%d "
                    "seq_len=%d selected=%d",
                    layer_id,
                    req_idx,
                    seq_len,
                    valid_positions.numel(),
                )
                continue

            buffer_tokens = self.req_device_buffer_tokens[layer_id, req_idx]
            lru = self.lru_slots[layer_id, req_idx]
            newest_token = seq_len - 1
            newest_slot = self.device_buffer_size

            selected_to_slot = {}
            for output_pos in valid_positions.tolist():
                token = int(selected_tokens[output_pos].item())
                if token == newest_token:
                    top_k_device_locs[batch_idx, output_pos] = buffer_locs[
                        newest_slot
                    ]
                else:
                    selected_to_slot.setdefault(token, []).append(output_pos)

            hit_slots = []
            hit_tokens = set()
            lru_order = lru.tolist()
            for slot in lru_order:
                token = int(buffer_tokens[slot].item())
                output_positions = selected_to_slot.get(token)
                if output_positions is None:
                    continue
                hit_slots.append(slot)
                hit_tokens.add(token)
                for output_pos in output_positions:
                    top_k_device_locs[batch_idx, output_pos] = buffer_locs[slot]

            miss_tokens = [
                token for token in selected_to_slot if token not in hit_tokens
            ]
            logger.error(
                "MHA HiSparse swap-in: layer=%d req_pool_idx=%d seq_len=%d "
                "selected=%d hits=%d misses=%d",
                layer_id,
                req_idx,
                seq_len,
                valid_positions.numel(),
                len(hit_tokens),
                len(miss_tokens),
            )
            hit_slot_set = set(hit_slots)
            evictable_slots = [slot for slot in lru_order if slot not in hit_slot_set]
            if len(miss_tokens) > len(evictable_slots):
                raise RuntimeError(
                    "MHA HiSparse device buffer is too small for selected tokens: "
                    f"{len(miss_tokens)} misses, {len(evictable_slots)} slots"
                )

            loaded_slots = []
            for token, slot in zip(miss_tokens, evictable_slots):
                host_loc = int(self.req_to_host_pool[req_idx, token].item())
                device_loc = int(buffer_locs[slot].item())
                if host_loc < 0:
                    raise RuntimeError(
                        f"MHA HiSparse token {token} has no host KV slot"
                    )

                device_k[device_loc].copy_(host_k[host_loc], non_blocking=True)
                device_v[device_loc].copy_(host_v[host_loc], non_blocking=True)
                buffer_tokens[slot] = token
                loaded_slots.append(slot)
                for output_pos in selected_to_slot[token]:
                    top_k_device_locs[batch_idx, output_pos] = device_loc

            loaded_slot_set = set(loaded_slots)
            stale_slots = [
                slot for slot in evictable_slots if slot not in loaded_slot_set
            ]
            new_lru = stale_slots + loaded_slots + hit_slots
            lru.copy_(torch.tensor(new_lru, dtype=lru.dtype, device=lru.device))

        return top_k_device_locs
