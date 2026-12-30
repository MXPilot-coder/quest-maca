import torch
from typing import Optional

from quest.utils.utils import TensorLayout

try:
    import quest._kernels as _kernels
except ModuleNotFoundError as exc:
    if exc.name != 'quest._kernels':
        raise
    _kernels = None


class _TorchPagedDecode:
    """Single-sequence GPU decode using the selected physical KV pages."""

    def __init__(self, layout):
        if layout != TensorLayout.NHD:
            raise NotImplementedError('Torch paged decode requires NHD')
        self.plan = None

    def begin_forward(self, indptr, num_qo_heads, num_kv_heads, head_dim,
                      page_size, empty_data):
        if not indptr.is_cuda or indptr.numel() != 2:
            raise ValueError('Expected a single GPU sequence')
        if num_qo_heads != num_kv_heads:
            raise NotImplementedError('Torch paged decode requires equal head counts')
        self.plan = (num_qo_heads, head_dim, page_size, empty_data.dtype,
                     indptr.device)

    def end_forward(self):
        self.plan = None

    def forward(self, q, o, paged_kv_data, paged_kv_indices,
                paged_kv_indptr, paged_kv_last_page_len,
                paged_kv_last_page_idx, rope_scale, rope_theta):
        if self.plan is None:
            raise RuntimeError('begin_forward must precede decode')
        heads, dim, page_size, dtype, device = self.plan
        if any(t.device != device for t in (q, o, paged_kv_data,
                                            paged_kv_indices, paged_kv_indptr)):
            raise ValueError('All decode tensors must share a GPU')
        if (q.shape != (1, heads, dim) or q.dtype != dtype or
                paged_kv_data.shape[1:] != (2, page_size, heads, dim) or
                paged_kv_indices.ndim != 2 or paged_kv_indices.size(0) != heads or
                not 1 <= paged_kv_last_page_len <= page_size):
            raise ValueError('Invalid paged decode inputs')

        # Gather only the requested physical pages for each head.
        head_ids = torch.arange(heads, device=device)[:, None]
        by_head = paged_kv_data.permute(3, 0, 1, 2, 4)
        selected = by_head[head_ids, paged_kv_indices.long()]
        selected = selected.transpose(1, 2).flatten(2, 3)
        tail = paged_kv_data[paged_kv_last_page_idx, :, :paged_kv_last_page_len]
        tail = tail.permute(2, 0, 1, 3)
        keys, values = torch.cat((selected, tail), dim=2).float().unbind(1)
        query = q.transpose(0, 1).float()
        logits = torch.bmm(query, keys.transpose(1, 2)) * (dim ** -0.5)
        weights = torch.softmax(logits, dim=-1)
        result = torch.bmm(weights, values).transpose(0, 1)
        o.copy_(result)

def _check_kv_layout(kv_layout: str):
    if not hasattr(TensorLayout, kv_layout):
        raise KeyError("Invalide kv_layout {}".format(kv_layout))

class BatchDecodeWithPagedKVCacheWrapper:
    r"""Wrapper class for batch_decode_with_paged_kv_cache kernel.

    To accelerate computation, FlashInfer's batch decode operators creates some
    auxiliary data structures, these data structures can be reused across multiple
    batch decode calls (e.g. different Transformer layers). This wrapper class manages
    the lifecycle of these data structures.
    """

    def __init__(self, kv_layout: str = "NHD"):
        _check_kv_layout(kv_layout)
        self.kv_layout = kv_layout
        wrapper_type = (_TorchPagedDecode if _kernels is None else
                        _kernels.BatchDecodeWithPagedKVCachePyTorchWrapper)
        self._wrapper = wrapper_type(getattr(TensorLayout, kv_layout))

    def begin_forward(
        self,
        indptr: torch.Tensor, # [0, Page_budget - 1], once per forward for all layers
        num_qo_heads: int,
        num_kv_heads: int,
        head_dim: int,
        page_size: int,
        data_type,
    ):
        r"""The begin_forward method should be called before any batch decode calls,
        auxiliary data structures will be created during this call and cached for
        multiple forward calls.
        """

        # NOTE(Zihao): the following tensor acts as placeholder to pass dtype info
        empty_data = torch.empty(0, dtype=data_type)
        self._wrapper.begin_forward(
            indptr,
            num_qo_heads,
            num_kv_heads,
            head_dim,
            page_size,
            empty_data,
        )

    def end_forward(self):
        r"""The end_forward method can clear the cached data structures."""
        self._wrapper.end_forward()

    def forward(
        self,
        q: torch.Tensor,
        o: torch.Tensor,
        paged_kv_data: torch.Tensor,
        paged_kv_indices: torch.Tensor,
        paged_kv_indptr: torch.Tensor,
        paged_kv_last_page_len: int,
        paged_kv_last_page_idx: int,
        rope_scale: Optional[float] = None,
        rope_theta: Optional[float] = None,
    ):
        if rope_scale is None:
            rope_scale = 1.0
        if rope_theta is None:
            rope_theta = 1e4
        self._wrapper.forward(
            q,
            o,
            paged_kv_data,
            paged_kv_indices,
            paged_kv_indptr,
            paged_kv_last_page_len,
            paged_kv_last_page_idx,
            rope_scale,
            rope_theta,
        )