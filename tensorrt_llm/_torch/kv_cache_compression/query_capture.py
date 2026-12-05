# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Query-window capture for KV-cache compression methods.

Observation-window methods (SnapKV-style, DIGM-Q) score the prompt with the attention of its last few
queries. A compression manager only sees K and V in the cache, so a compression config can declare, through
``KvCacheCompressionConfig.query_capture()``, which layers' queries it needs. The bound manager owns a
:class:`QueryCaptureBuffer`; during context steps the attention layer copies just the in-window query rows
of each context request into it, and the manager reads them in ``on_context_step_end``.

* Opt-in: without a spec there is no buffer and attention does nothing beyond one ``None`` check.
* Rows are the queries ``Attention._attn_impl`` passes to the backend. They must be post-RoPE to match the
  cached keys, so capture requires the unfused-RoPE path (``rope_fusion=False``), which the framework already
  selects for every config with ``changes_physical_kv_length``.
* ``_attn_impl`` runs eagerly (it is the attention boundary of piecewise prefill graphs; generation-only CUDA
  graphs never contain context requests), so ``record`` never executes inside a captured graph.
* The manager plans each step in ``prepare_resources``: for every scheduled context request, its sequence
  slot, the absolute position of the chunk's first token, and where the window ends (``query_window_end``;
  by default the end of the prefill, e.g. ``orig_prompt_len`` for a method that scores only the original
  prompt on a recompute replay). Each chunk writes the part of the window it contains at its absolute
  position, so a window that spans prefill chunks is assembled across steps.
"""

from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import torch


@dataclass(frozen=True)
class QueryCaptureSpec:
    """The last ``window`` query positions of each context request, at ``layers``."""

    layers: Tuple[int, ...]
    window: int

    def __post_init__(self):
        if self.window <= 0:
            raise ValueError(f"window must be positive, got {self.window}")
        if not self.layers:
            raise ValueError("layers must not be empty")
        if len(set(self.layers)) != len(self.layers) or min(self.layers) < 0:
            raise ValueError(f"layers must be unique and non-negative, got {self.layers}")


class QueryCaptureBuffer:
    """Per-sequence-slot storage for captured query windows.

    Storage is ``[slots, len(spec.layers), window, num_heads * head_dim]`` in the query dtype, allocated on the
    first ``record`` (the attention layer knows the per-rank head count and dtype) and grown if a larger slot
    index appears. Row ``r`` of a window holds the query at absolute position ``window_end - window + r``.
    """

    def __init__(self, spec: QueryCaptureSpec, max_slots: int):
        self.spec = spec
        self.max_slots = max(int(max_slots), 1)
        self._layer_index = {layer: i for i, layer in enumerate(spec.layers)}
        self.buffer: Optional[torch.Tensor] = None
        self.num_heads = self.head_dim = None
        # request id -> (slot, chunk start, window end) for the context requests of the current step
        self._plan: Dict[int, Tuple[int, int, int]] = {}
        self._window_end: Dict[int, int] = {}  # slot -> window end of its current window

    def captures(self, layer_idx: int) -> bool:
        return layer_idx in self._layer_index

    def plan(self, entries: Sequence[Tuple[int, int, int, int]]) -> None:
        """Set this step's context requests: ``(request_id, slot, chunk_start, window_end)`` each."""
        self._plan = {}
        for rid, slot, start, end in entries:
            if end <= 0:
                raise ValueError(f"window end must be positive, got {end} for request {rid}")
            self._plan[rid] = (int(slot), int(start), int(end))
            self._window_end[int(slot)] = int(end)

    def _ensure_storage(self, q: torch.Tensor, num_heads: int, head_dim: int, slot: int) -> None:
        need = max(self.max_slots, slot + 1)
        if self.buffer is None or self.buffer.shape[0] < need:
            shape = (need, len(self.spec.layers), self.spec.window, num_heads * head_dim)
            new = torch.zeros(shape, dtype=q.dtype, device=q.device)
            if self.buffer is not None:
                new[: self.buffer.shape[0]].copy_(self.buffer)
            self.buffer, self.max_slots = new, need
            self.num_heads, self.head_dim = num_heads, head_dim

    def record(
        self,
        layer_idx: int,
        q: torch.Tensor,
        request_ids: Sequence[int],
        context_lens: Sequence[int],
        num_heads: int,
        head_dim: int,
    ) -> None:
        """Copy this step's in-window query rows of every planned context request at ``layer_idx``.

        ``q`` is ``[num_tokens, >= num_heads * head_dim]`` with context tokens first in ``request_ids`` order
        (fused QKV is fine: only the leading ``num_heads * head_dim`` columns are read). ``context_lens`` are
        the token counts of the context requests in this step.
        """
        li = self._layer_index.get(layer_idx)
        if li is None or not self._plan:
            return
        W, qd = self.spec.window, num_heads * head_dim
        src, dst_slot, dst_row = [], [], []
        off = 0
        for rid, n in zip(request_ids, context_lens):
            entry = self._plan.get(rid)
            if entry is not None:
                slot, start, end = entry
                lo, hi = max(end - W, start), min(end, start + n)  # window ∩ this chunk (absolute)
                if hi > lo:
                    self._ensure_storage(q, num_heads, head_dim, slot)
                    src.append(torch.arange(off + lo - start, off + hi - start))
                    dst_row.append(torch.arange(lo - (end - W), hi - (end - W)))
                    dst_slot.append(torch.full((hi - lo,), slot, dtype=torch.long))
            off += n
        if not src:
            return
        dev = self.buffer.device
        rows = q.index_select(0, torch.cat(src).to(dev))[:, :qd]
        self.buffer[torch.cat(dst_slot).to(dev), li, torch.cat(dst_row).to(dev)] = rows.to(
            self.buffer.dtype
        )

    def get(self, slot: int, layer_idx: int) -> torch.Tensor:
        """The window for ``slot`` at ``layer_idx``: ``[w, num_heads, head_dim]`` with ``w <= window`` (shorter
        when the prompt is shorter than the window)."""
        if self.buffer is None:
            raise RuntimeError("no queries have been captured yet")
        end = self._window_end.get(slot)
        if end is None:
            raise KeyError(f"slot {slot} has no planned window")
        rows = self.buffer[slot, self._layer_index[layer_idx], max(self.spec.window - end, 0) :]
        return rows.view(rows.shape[0], self.num_heads, self.head_dim)
