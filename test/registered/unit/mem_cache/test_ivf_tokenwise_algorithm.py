"""Unit tests for IVFTokenWiseAlgorithm (token-level IVF sparse attention).

Covers the current-loop acceptance criteria AC-1..AC-10 from the plan
(humanize_docs/ivf_plan.md). All tests are CPU-only and use synthetic
req_to_token / KV buffers / centroid artifacts with strictly-ordered
distances so outcomes are deterministic.

Usage:
    python -m pytest test/registered/unit/mem_cache/test_ivf_tokenwise_algorithm.py -v
"""

import os
import tempfile
import unittest
from types import SimpleNamespace

import torch

from sglang.srt.mem_cache.sparsity.algorithms.ivf_tokenwise_algorithm import (
    IVFTokenWiseAlgorithm,
)
from sglang.srt.mem_cache.sparsity.core.sparse_coordinator import (
    RequestTrackers,
    SparseConfig,
)
from sglang.srt.mem_cache.sparsity.factory import create_sparse_algorithm
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, stage="stage-b")

DEVICE = torch.device("cpu")
KV_HEADS = 2
HEAD_DIM = 4
NLIST = 4
N_PROBE = 2
TOP_K = 3
NUM_SLOTS = 64
MAX_REQS = 4
MAX_CTX = 32
START_LAYER = 0
END_LAYER = 2


# ---------------------------------------------------------------------------
# Synthetic framework stubs
# ---------------------------------------------------------------------------
class FakeReqToTokenPool:
    def __init__(self, req_to_token, max_context_len):
        self.req_to_token = req_to_token
        self.max_context_len = max_context_len


class FakeKVPool:
    """Identity slot mapping (no full->hisparse translation)."""

    def __init__(self, k_buffers, num_slots):
        self._k = k_buffers  # dict layer_id -> [num_slots, kv_heads, head_dim]
        self.sparse_representation_num_tokens = num_slots

    def get_key_buffer(self, layer_id):
        return self._k[layer_id]


class FM:
    def __init__(self, extend):
        self._extend = extend

    def is_extend(self):
        return self._extend

    def is_decode_or_idle(self):
        return not self._extend


def make_centroids():
    """centroid[h][c] = 10 * onehot(c) (requires NLIST <= HEAD_DIM)."""
    cent = torch.zeros(KV_HEADS, NLIST, HEAD_DIM)
    for h in range(KV_HEADS):
        for c in range(NLIST):
            cent[h, c, c] = 10.0
    return cent


def cluster_vec(cluster):
    v = torch.zeros(HEAD_DIM)
    v[cluster] = 10.0
    return v


def write_artifact(path, metric="l2"):
    cent = make_centroids()
    torch.save(
        {"metric": metric, "centroids": {0: cent.clone(), 1: cent.clone()}}, path
    )


def make_config(centroid_path, **overrides):
    extra = {
        "nlist": NLIST,
        "n_probe": N_PROBE,
        "centroid_path": centroid_path,
        "metric": "l2",
    }
    extra.update(overrides.pop("sparse_extra_config", {}))
    cfg = SparseConfig(
        top_k=overrides.pop("top_k", TOP_K),
        algorithm="ivf_tokenwise",
        page_size=overrides.pop("page_size", 1),
        min_sparse_prompt_len=1,
        sparse_extra_config=extra,
    )
    return cfg


def build_pools(token_clusters):
    """token_clusters: dict slot -> [cluster_per_head]. Returns kv pool + buffers."""
    k_buffers = {}
    for layer in range(START_LAYER, END_LAYER):
        kbuf = torch.zeros(NUM_SLOTS, KV_HEADS, HEAD_DIM)
        for slot, clusters in token_clusters.items():
            for h, c in enumerate(clusters):
                kbuf[slot, h] = cluster_vec(c)
        k_buffers[layer] = kbuf
    return FakeKVPool(k_buffers, NUM_SLOTS)


def init_algo(cfg, kv_pool, req_to_token):
    algo = create_sparse_algorithm(cfg, DEVICE)
    rtp = FakeReqToTokenPool(req_to_token, MAX_CTX)
    states = RequestTrackers(
        max_pool_size=MAX_REQS,
        device=DEVICE,
        num_layers=END_LAYER - START_LAYER,
        min_sparse_prompt_len=1,
        max_context_len=MAX_CTX,
    )
    algo.initialize_representation_pool(
        start_layer=START_LAYER,
        end_layer=END_LAYER,
        token_to_kv_pool=kv_pool,
        req_to_token_pool=rtp,
        states=states,
    )
    return algo, states


def run_extend(algo, states, kv_pool, req_pool_indices, seq_lens):
    for r, sl in zip(req_pool_indices.tolist(), seq_lens.tolist()):
        states.register(r, sl)
    fb = SimpleNamespace(forward_mode=FM(True))
    for layer in range(START_LAYER, END_LAYER):
        algo.construct_representations(
            layer, req_pool_indices, seq_lens, kv_pool.get_key_buffer(layer), fb
        )


def run_decode(algo, states, kv_pool, req_pool_indices, seq_lens):
    fb = SimpleNamespace(forward_mode=FM(False))
    for layer in range(START_LAYER, END_LAYER):
        algo.update_representations(
            layer, req_pool_indices, seq_lens, kv_pool.get_key_buffer(layer), fb
        )


class TestIVFTokenWiseAlgorithm(unittest.TestCase):
    # ------------------------------------------------------------------ AC-1
    def test_ac1_registration_and_no_faiss_import(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "cent.pt")
            write_artifact(path)
            algo = create_sparse_algorithm(make_config(path), DEVICE)
            self.assertIsInstance(algo, IVFTokenWiseAlgorithm)
        with self.assertRaises(ValueError):
            bad = SparseConfig(algorithm="does_not_exist", page_size=1)
            create_sparse_algorithm(bad, DEVICE)
        # Negative: module source must not unconditionally import faiss.
        src = __import__(
            "sglang.srt.mem_cache.sparsity.algorithms.ivf_tokenwise_algorithm",
            fromlist=["x"],
        ).__file__
        with open(src) as f:
            text = f.read()
        self.assertNotIn("import faiss", text)
        self.assertNotIn("faiss.read_index", text)

    # ------------------------------------------------------------------ AC-2
    def test_ac2_config_validation(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "cent.pt")
            write_artifact(path)
            # Positive
            create_sparse_algorithm(make_config(path), DEVICE)
            # page_size != 1
            with self.assertRaises(ValueError):
                create_sparse_algorithm(make_config(path, page_size=2), DEVICE)
            # nlist <= 0
            with self.assertRaises(ValueError):
                create_sparse_algorithm(
                    make_config(path, sparse_extra_config={"nlist": 0}), DEVICE
                )
            # n_probe > nlist
            with self.assertRaises(ValueError):
                create_sparse_algorithm(
                    make_config(path, sparse_extra_config={"n_probe": NLIST + 1}),
                    DEVICE,
                )
            # n_probe < 1
            with self.assertRaises(ValueError):
                create_sparse_algorithm(
                    make_config(path, sparse_extra_config={"n_probe": 0}), DEVICE
                )
            # top_k < 1
            with self.assertRaises(ValueError):
                create_sparse_algorithm(make_config(path, top_k=0), DEVICE)

    # ------------------------------------------------------------------ AC-3
    def test_ac3_centroid_artifact_loading(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "cent.pt")
            write_artifact(path)
            kv = build_pools({})
            rt = torch.zeros(MAX_REQS, MAX_CTX, dtype=torch.int64)
            algo, _ = init_algo(make_config(path), kv, rt)
            for layer in range(START_LAYER, END_LAYER):
                self.assertEqual(
                    tuple(algo.l1_cent[layer].shape), (KV_HEADS, NLIST, HEAD_DIM)
                )
                self.assertTrue(torch.is_floating_point(algo.l1_cent[layer]))

            # Missing layer
            bad = os.path.join(d, "missing.pt")
            cent = make_centroids()
            torch.save({"metric": "l2", "centroids": {0: cent}}, bad)
            with self.assertRaises(ValueError):
                init_algo(make_config(bad), build_pools({}), rt.clone())

            # Wrong shape
            badshape = os.path.join(d, "badshape.pt")
            wrong = torch.zeros(KV_HEADS, NLIST + 1, HEAD_DIM)
            torch.save({"centroids": {0: wrong, 1: wrong}}, badshape)
            with self.assertRaises(ValueError):
                init_algo(make_config(badshape), build_pools({}), rt.clone())

            # NaN values
            nanp = os.path.join(d, "nan.pt")
            ncent = make_centroids()
            ncent[0, 0, 0] = float("nan")
            torch.save({"centroids": {0: ncent.clone(), 1: ncent.clone()}}, nanp)
            with self.assertRaises(ValueError):
                init_algo(make_config(nanp), build_pools({}), rt.clone())

        # No hard-coded path in source
        src = IVFTokenWiseAlgorithm.__module__
        path = __import__(src, fromlist=["x"]).__file__
        with open(path) as f:
            text = f.read()
        self.assertNotIn("/home/", text)
        self.assertNotIn("import faiss", text)
        self.assertNotIn("faiss.read_index", text)

    # ------------------------------------------------------------------ AC-5 (metric)
    def test_ac5_unsupported_metric_raises(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "cent.pt")
            cent = make_centroids()
            torch.save(
                {"metric": "cosine", "centroids": {0: cent.clone(), 1: cent.clone()}},
                path,
            )
            with self.assertRaises(ValueError):
                init_algo(
                    make_config(path), build_pools({}),
                    torch.zeros(MAX_REQS, MAX_CTX, dtype=torch.int64),
                )

    # ------------------------------------------------------------------ AC-4 + AC-5
    def test_ac4_construction_assignment_and_epoch(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "cent.pt")
            write_artifact(path)
            # req 0 -> slots 0..3, each token in a distinct cluster on both heads.
            token_clusters = {0: [0, 0], 1: [1, 1], 2: [2, 2], 3: [3, 3]}
            kv = build_pools(token_clusters)
            rt = torch.zeros(MAX_REQS, MAX_CTX, dtype=torch.int64)
            rt[0, 0:4] = torch.tensor([0, 1, 2, 3])
            algo, states = init_algo(make_config(path), kv, rt)

            run_extend(algo, states, kv, torch.tensor([0]), torch.tensor([4]))

            for layer in range(START_LAYER, END_LAYER):
                ki = algo.key_ids[layer]
                self.assertEqual(int(ki[0, 0]), 0)
                self.assertEqual(int(ki[1, 0]), 1)
                self.assertEqual(int(ki[2, 0]), 2)
                self.assertEqual(int(ki[3, 0]), 3)
                self.assertTrue(bool(algo.token_valid[layer][0]))
                # Untouched slot stays invalid.
                self.assertFalse(bool(algo.token_valid[layer][10]))
                # slot_epoch matches the request's epoch.
                ep = int(algo.req_epoch[0])
                self.assertEqual(int(algo.slot_epoch[layer][0]), ep)
                self.assertEqual(int(algo.slot_epoch[layer][10]), 0)

            # Decode one new token (pos 4 -> slot 4, cluster 1); incremental update
            # must not flip an unrelated previously-valid slot.
            kv._k[0][4, 0] = cluster_vec(1)
            kv._k[1][4, 0] = cluster_vec(1)
            rt[0, 4] = 4
            prev_valid_slot3 = bool(algo.token_valid[0][3])
            run_decode(algo, states, kv, torch.tensor([0]), torch.tensor([5]))
            self.assertEqual(int(algo.key_ids[0][4, 0]), 1)
            self.assertTrue(bool(algo.token_valid[0][4]))
            self.assertEqual(bool(algo.token_valid[0][3]), prev_valid_slot3)
            # A slot never owned by this request remains invalid after decode.
            self.assertFalse(bool(algo.token_valid[0][20]))

    # ------------------------------------------------------------------ AC-6 + AC-9 + AC-8
    def test_ac6_ac9_retrieve_gqa_bounded(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "cent.pt")
            write_artifact(path)
            # head0 clusters: 0,0,1,1,2,2,3,3 ; head1 clusters: all 0
            token_clusters = {}
            head0 = [0, 0, 1, 1, 2, 2, 3, 3]
            for slot in range(8):
                token_clusters[slot] = [head0[slot], 0]
            kv = build_pools(token_clusters)
            rt = torch.zeros(MAX_REQS, MAX_CTX, dtype=torch.int64)
            rt[0, 0:8] = torch.arange(8)
            algo, states = init_algo(make_config(path), kv, rt)
            run_extend(algo, states, kv, torch.tensor([0]), torch.tensor([8]))

            # q_heads=4, kv_heads=2 -> group=2. q0,q1 -> kv0 ; q2,q3 -> kv1
            q = torch.zeros(1, 4, HEAD_DIM)
            q[0, 0] = torch.tensor([10.0, 7.0, 4.0, 1.0])  # c0>c1>c2>c3
            q[0, 1] = torch.tensor([1.0, 4.0, 7.0, 10.0])  # c3>c2>c1>c0
            q[0, 2] = torch.tensor([10.0, 1.0, 1.0, 1.0])  # kv1: only c0 occupied
            q[0, 3] = torch.tensor([1.0, 1.0, 1.0, 10.0])
            fb = SimpleNamespace(
                seq_lens=torch.tensor([8]),
                sparse_start_lens=torch.tensor([0]),
            )
            sel, vlen = algo.retrieve_topk(
                q, 0, torch.tensor([0]), torch.tensor([True]), forward_batch=fb
            )
            self.assertEqual(sel.dtype, torch.int32)
            self.assertEqual(vlen.dtype, torch.int32)
            self.assertEqual(sel.shape[0], 1)
            self.assertEqual(sel.shape[1], 4)

            def sset(h):
                n = int(vlen[0, h])
                return sorted(int(x) for x in sel[0, h, :n].tolist())

            # head0: probe {c0,c1} -> members {0,1,2,3}, top3 by (c0 then c1) = {0,1,2}
            self.assertEqual(sset(0), [0, 1, 2])
            # head1: probe {c3,c2} -> members {6,7,4,5}, top3 = c3{6,7}+c2{4} = {4,6,7}
            self.assertEqual(sset(1), [4, 6, 7])
            # kv1 heads: only cluster c0 occupied (AC-8 effective probe=1), all 8 tokens
            self.assertEqual(sset(2), [0, 1, 2])  # top_k=3 lowest positions of c0
            self.assertEqual(sset(3), [0, 1, 2])
            # AC-9: never exceed top_k
            self.assertTrue(int(vlen.max()) <= TOP_K)

    def test_ac6_gqa_divisibility_raises(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "cent.pt")
            write_artifact(path)
            kv = build_pools({0: [0, 0]})
            rt = torch.zeros(MAX_REQS, MAX_CTX, dtype=torch.int64)
            rt[0, 0:1] = torch.tensor([0])
            algo, states = init_algo(make_config(path), kv, rt)
            run_extend(algo, states, kv, torch.tensor([0]), torch.tensor([1]))
            q = torch.zeros(1, 3, HEAD_DIM)  # 3 not divisible by kv_heads=2
            fb = SimpleNamespace(
                seq_lens=torch.tensor([1]), sparse_start_lens=torch.tensor([0])
            )
            with self.assertRaises(ValueError):
                algo.retrieve_topk(
                    q, 0, torch.tensor([0]), torch.tensor([True]), forward_batch=fb
                )

    def test_ac9_disabled_and_short_return_empty(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "cent.pt")
            write_artifact(path)
            token_clusters = {s: [0, 0] for s in range(4)}
            kv = build_pools(token_clusters)
            rt = torch.zeros(MAX_REQS, MAX_CTX, dtype=torch.int64)
            rt[0, 0:4] = torch.arange(4)
            algo, states = init_algo(make_config(path), kv, rt)
            run_extend(algo, states, kv, torch.tensor([0]), torch.tensor([4]))
            q = torch.zeros(1, 2, HEAD_DIM)
            q[0, 0] = cluster_vec(0)
            q[0, 1] = cluster_vec(0)
            # sparse disabled
            fb = SimpleNamespace(
                seq_lens=torch.tensor([4]), sparse_start_lens=torch.tensor([0])
            )
            sel, vlen = algo.retrieve_topk(
                q, 0, torch.tensor([0]), torch.tensor([False]), forward_batch=fb
            )
            self.assertEqual(int(vlen.sum()), 0)
            # candidate region empty (start_len == seq_len)
            fb2 = SimpleNamespace(
                seq_lens=torch.tensor([4]), sparse_start_lens=torch.tensor([4])
            )
            sel2, vlen2 = algo.retrieve_topk(
                q, 0, torch.tensor([0]), torch.tensor([True]), forward_batch=fb2
            )
            self.assertEqual(int(vlen2.sum()), 0)

    # ------------------------------------------------------------------ AC-7
    def test_ac7_no_cross_request_leakage(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "cent.pt")
            write_artifact(path)
            # req0 -> slots 0..3, req1 -> slots 8..11, all cluster 0
            token_clusters = {}
            for s in list(range(0, 4)) + list(range(8, 12)):
                token_clusters[s] = [0, 0]
            kv = build_pools(token_clusters)
            rt = torch.zeros(MAX_REQS, MAX_CTX, dtype=torch.int64)
            rt[0, 0:4] = torch.tensor([0, 1, 2, 3])
            rt[1, 0:4] = torch.tensor([8, 9, 10, 11])
            algo, states = init_algo(make_config(path), kv, rt)
            run_extend(
                algo, states, kv, torch.tensor([0, 1]), torch.tensor([4, 4])
            )
            q = torch.zeros(2, 2, HEAD_DIM)
            q[:, 0] = cluster_vec(0)
            q[:, 1] = cluster_vec(0)
            fb = SimpleNamespace(
                seq_lens=torch.tensor([4, 4]),
                sparse_start_lens=torch.tensor([0, 0]),
            )
            sel, vlen = algo.retrieve_topk(
                q, 0, torch.tensor([0, 1]), torch.tensor([True, True]),
                forward_batch=fb,
            )
            for i, req in enumerate([0, 1]):
                for h in range(2):
                    n = int(vlen[i, h])
                    for p in sel[i, h, :n].tolist():
                        self.assertTrue(0 <= p < 4)  # request-local in own range
                        slot = int(rt[req, p])
                        if req == 0:
                            self.assertIn(slot, range(0, 4))
                        else:
                            self.assertIn(slot, range(8, 12))

    def test_ac7_stale_slot_excluded(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "cent.pt")
            write_artifact(path)
            token_clusters = {s: [0, 0] for s in range(20, 24)}
            kv = build_pools(token_clusters)
            rt = torch.zeros(MAX_REQS, MAX_CTX, dtype=torch.int64)
            rt[2, 0:4] = torch.tensor([20, 21, 22, 23])
            algo, states = init_algo(make_config(path), kv, rt)
            run_extend(algo, states, kv, torch.tensor([2]), torch.tensor([4]))
            # Corrupt slot 20 (request-local pos 0) with a stale epoch.
            for layer in range(START_LAYER, END_LAYER):
                algo.slot_epoch[layer][20] = int(algo.req_epoch[2]) - 1
            q = torch.zeros(1, 2, HEAD_DIM)
            q[0, 0] = cluster_vec(0)
            q[0, 1] = cluster_vec(0)
            fb = SimpleNamespace(
                seq_lens=torch.tensor([4]), sparse_start_lens=torch.tensor([0])
            )
            sel, vlen = algo.retrieve_topk(
                q, 0, torch.tensor([2]), torch.tensor([True]), forward_batch=fb
            )
            for h in range(2):
                n = int(vlen[0, h])
                self.assertNotIn(0, sel[0, h, :n].tolist())  # pos 0 excluded

    def test_ac7_invalid_slot_not_aliased(self):
        # An unallocated (-1) req_to_token entry in the candidate region must be
        # masked out, not clamped onto a real boundary slot (slot 0).
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "cent.pt")
            write_artifact(path)
            # slot 0 belongs to a *different* request and is in cluster 0.
            token_clusters = {0: [0, 0], 21: [0, 0], 22: [0, 0], 23: [0, 0]}
            kv = build_pools(token_clusters)
            rt = torch.zeros(MAX_REQS, MAX_CTX, dtype=torch.int64)
            # req 3 owns slots 21..23 but pos 0 is unallocated (-1).
            rt[3, 0] = -1
            rt[3, 1] = 21
            rt[3, 2] = 22
            rt[3, 3] = 23
            algo, states = init_algo(make_config(path), kv, rt)
            run_extend(algo, states, kv, torch.tensor([3]), torch.tensor([4]))
            # Construction must not have written slot 0 (it is req-other's).
            self.assertEqual(int(algo.slot_epoch[0][0]), 0)
            q = torch.zeros(1, 2, HEAD_DIM)
            q[0, 0] = cluster_vec(0)
            q[0, 1] = cluster_vec(0)
            fb = SimpleNamespace(
                seq_lens=torch.tensor([4]), sparse_start_lens=torch.tensor([0])
            )
            sel, vlen = algo.retrieve_topk(
                q, 0, torch.tensor([3]), torch.tensor([True]), forward_batch=fb
            )
            # pos 0 (the -1 slot) must never be selected.
            for h in range(2):
                n = int(vlen[0, h])
                self.assertNotIn(0, sel[0, h, :n].tolist())

    # ------------------------------------------------------------------ AC-10
    def test_ac10_runtime_headwise_integration(self):
        from sglang.srt.mem_cache.sparsity.core.algorithm_runtime import (
            SparseAlgorithmRuntime,
        )

        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "cent.pt")
            write_artifact(path)
            token_clusters = {s: [0, 0] for s in range(8)}
            for s in range(8):
                token_clusters[s] = [s % NLIST, 0]
            kv = build_pools(token_clusters)
            rt = torch.zeros(MAX_REQS, MAX_CTX, dtype=torch.int64)
            rt[0, 0:8] = torch.arange(8)
            algo, states = init_algo(make_config(path), kv, rt)
            run_extend(algo, states, kv, torch.tensor([0]), torch.tensor([8]))
            q = torch.zeros(1, 4, HEAD_DIM)
            for h in range(4):
                q[0, h] = cluster_vec(0)
            fb = SimpleNamespace(
                seq_lens=torch.tensor([8]), sparse_start_lens=torch.tensor([0])
            )
            sel, vlen = algo.retrieve_topk(
                q, 0, torch.tensor([0]), torch.tensor([True]), forward_batch=fb
            )

            rt_obj = object.__new__(SparseAlgorithmRuntime)
            rt_obj.config = SimpleNamespace(page_size=1)
            target_lens = torch.tensor([4])
            out = rt_obj._headwise_pages_to_fixed_token_positions(
                sel,
                vlen,
                torch.tensor([8]),
                target_lens,
                torch.tensor([True]),
                torch.tensor([0]),
            )
            self.assertEqual(tuple(out.shape), (1, 4, 4))
            # Positions are valid request-local tokens (fallback may fill).
            for h in range(4):
                for p in out[0, h].tolist():
                    self.assertTrue(0 <= p < 8)

            # Negative: out-of-range positions are dropped by the runtime filter.
            bad = sel.clone()
            bad[0, 0, 0] = 999  # out of [start_len, seq_len)
            out2 = rt_obj._headwise_pages_to_fixed_token_positions(
                bad,
                vlen,
                torch.tensor([8]),
                target_lens,
                torch.tensor([True]),
                torch.tensor([0]),
            )
            self.assertNotIn(999, out2[0, 0].tolist())


if __name__ == "__main__":
    unittest.main()
