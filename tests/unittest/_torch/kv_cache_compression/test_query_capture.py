# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Query-window capture for KV-cache compression methods."""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.kv_cache_compression.query_capture import (
    QueryCaptureBuffer,
    QueryCaptureSpec,
)

H, D = 4, 8
QD = H * D


def _packed(lengths, extra_cols=16):
    """Packed context queries; column 0 = request index, column 1 = position, so copies are checkable."""
    g = torch.Generator().manual_seed(0)
    rows = []
    for r, n in enumerate(lengths):
        x = torch.randn(n, QD + extra_cols, generator=g)
        x[:, 0] = r
        x[:, 1] = torch.arange(n, dtype=torch.float)
        rows.append(x)
    return torch.cat(rows)


def _buffer(window=6, layers=(2,), slots=4):
    return QueryCaptureBuffer(QueryCaptureSpec(layers=layers, window=window), max_slots=slots)


def _record(buf, layer, q, rids, lens):
    buf.record(layer, q, rids, lens, H, D)


# --------------------------------------------------------------------- buffer


def test_spec_validation():
    with pytest.raises(ValueError):
        QueryCaptureSpec(layers=(1,), window=0)
    with pytest.raises(ValueError):
        QueryCaptureSpec(layers=(1, 1), window=4)
    with pytest.raises(ValueError):
        QueryCaptureSpec(layers=(), window=4)


def test_full_prefill_keeps_last_window_rows():
    buf = _buffer(window=6)
    q = _packed([20])
    buf.plan([(7, 1, 0, 20)])
    _record(buf, 2, q, [7], [20])
    assert torch.equal(buf.get(1, 2).reshape(6, QD), q[14:20, :QD])


def test_packed_requests_and_uncaptured_layer():
    buf = _buffer(window=4, layers=(0, 3))
    q = _packed([10, 7, 12])
    buf.plan([(10, 2, 0, 10), (11, 0, 0, 7), (12, 3, 0, 12)])
    _record(buf, 3, q, [10, 11, 12], [10, 7, 12])
    _record(buf, 5, q, [10, 11, 12], [10, 7, 12])  # not a captured layer: no-op
    assert torch.equal(buf.get(2, 3).reshape(4, QD), q[6:10, :QD])
    assert torch.equal(buf.get(0, 3).reshape(4, QD), q[13:17, :QD])
    assert torch.equal(buf.get(3, 3).reshape(4, QD), q[25:29, :QD])
    assert torch.count_nonzero(buf.get(2, 0)) == 0
    assert buf.captures(0) and not buf.captures(5)


def test_unplanned_request_is_skipped_but_offsets_advance():
    buf = _buffer(window=3)
    q = _packed([5, 9])
    buf.plan([(21, 0, 0, 9)])  # request 20 is not planned (e.g. a warm-up dummy)
    _record(buf, 2, q, [20, 21], [5, 9])
    assert torch.equal(buf.get(0, 2).reshape(3, QD), q[5 + 6 : 5 + 9, :QD])


def test_prompt_shorter_than_window():
    buf = _buffer(window=8)
    q = _packed([5])
    buf.plan([(1, 0, 0, 5)])
    _record(buf, 2, q, [1], [5])
    assert buf.get(0, 2).shape == (5, H, D)
    assert torch.equal(buf.get(0, 2).reshape(5, QD), q[:, :QD])


def test_window_spanning_two_prefill_chunks():
    buf = _buffer(window=6)
    full = _packed([16])
    buf.plan([(1, 0, 0, 16)])
    _record(buf, 2, full[:12], [1], [12])  # chunk 1: positions 0..11
    buf.plan([(1, 0, 12, 16)])
    _record(buf, 2, full[12:], [1], [4])  # chunk 2: positions 12..15
    assert torch.equal(buf.get(0, 2).reshape(6, QD), full[10:16, :QD])


def test_recompute_replay_window_ends_at_original_prompt():
    # A replay folds 9 generated tokens into a 20-token prompt; the manager ends the window at orig_prompt_len.
    buf = _buffer(window=6)
    q = _packed([29])
    buf.plan([(1, 0, 0, 20)])
    _record(buf, 2, q, [1], [29])
    assert torch.equal(buf.get(0, 2).reshape(6, QD), q[14:20, :QD])


def test_fused_qkv_columns_are_ignored():
    buf = _buffer(window=3)
    q = _packed([9], extra_cols=40)
    buf.plan([(1, 0, 0, 9)])
    _record(buf, 2, q, [1], [9])
    assert torch.equal(buf.get(0, 2).reshape(3, QD), q[6:9, :QD])


def test_storage_grows_for_a_larger_slot():
    buf = _buffer(window=2, slots=2)
    q = _packed([4, 4])
    buf.plan([(1, 0, 0, 4)])
    _record(buf, 2, q[:4], [1], [4])
    buf.plan([(2, 5, 0, 4)])
    _record(buf, 2, q[4:], [2], [4])
    assert buf.buffer.shape[0] == 6
    assert torch.equal(buf.get(0, 2).reshape(2, QD), q[2:4, :QD])
    assert torch.equal(buf.get(5, 2).reshape(2, QD), q[6:8, :QD])


# ------------------------------------------------------- framework integration


class _CaptureConfig:
    """Stand-in compression config that asks for queries at the middle layer."""

    changes_physical_kv_length = True

    def query_capture(self, num_layers):
        return QueryCaptureSpec(layers=(num_layers // 2,), window=4)


def test_default_config_requests_no_capture():
    from tensorrt_llm.llmapi.llm_args import KvCacheCompressionConfig

    assert KvCacheCompressionConfig(algorithm="test").query_capture(28) is None


def test_manager_creates_buffer_and_plans_context_requests():
    from tensorrt_llm._torch.pyexecutor.resource_manager import KVCacheCompressionManager

    mgr = KVCacheCompressionManager(
        _CaptureConfig(), pretrained_config=SimpleNamespace(num_hidden_layers=8)
    )
    kvcm = SimpleNamespace(max_batch_size=4, query_capture=None)
    mgr._init_query_capture(kvcm)
    assert kvcm.query_capture is mgr.query_capture and mgr.query_capture.captures(4)

    req = SimpleNamespace(
        py_request_id=3,
        py_seq_slot=1,
        context_current_position=0,
        prompt_len=12,
        is_first_context_chunk=True,
    )
    mgr.prepare_resources(SimpleNamespace(context_requests=[req], generation_requests=[]))
    q = _packed([12])
    mgr.query_capture.record(4, q, [3], [12], H, D)
    assert torch.equal(mgr.query_capture.get(1, 4).reshape(4, QD), q[8:12, :QD])


def test_manager_without_capture_leaves_kv_manager_untouched():
    from tensorrt_llm._torch.pyexecutor.resource_manager import KVCacheCompressionManager

    cfg = SimpleNamespace(changes_physical_kv_length=True, query_capture=lambda n: None)
    mgr = KVCacheCompressionManager(cfg, pretrained_config=SimpleNamespace(num_hidden_layers=8))
    kvcm = SimpleNamespace(max_batch_size=4, query_capture=None)
    mgr._init_query_capture(kvcm)
    assert mgr.query_capture is None and kvcm.query_capture is None
