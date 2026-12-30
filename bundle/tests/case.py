import math
from pathlib import Path

import torch


_HEADS = 32
_DIM = 128
_PAGE = 16
_GROUPS = 16
_BUDGET = 4
_PREFILL = 253
_STEPS = 8
_TOTAL = _PREFILL + _STEPS


def _inputs(seed):
    g = torch.Generator(device='cpu')
    g.manual_seed(int(seed))
    opts = dict(generator=g, device='cpu')
    shape = (_GROUPS + 1, _PAGE, _HEADS, _DIM)
    k = torch.randint(-4, 5, shape, **opts).float() / 8.0
    v = torch.rand((_TOTAL, _HEADS, _DIM), **opts) - 0.5

    # 每个完整页都有分散在不同 token 上的正负极值。
    pos = torch.randint(0, _PAGE - 3, (_GROUPS, 1, _HEADS, _DIM), **opts)
    k[:_GROUPS].scatter_(1, pos, -0.5)
    k[:_GROUPS].scatter_(1, (pos + 1) % (_PAGE - 3), 0.5)

    # 各页在不同特征组上具有方向性极值，最后一组在解码追加时形成。
    direction = torch.randint(0, 2, (_HEADS, _DIM), **opts).float() * 2 - 1
    feature = torch.arange(_DIM, device='cpu')
    head = torch.arange(_HEADS, device='cpu')[:, None]
    page = feature // (_DIM // _GROUPS)
    offset = torch.randint(_PAGE - 3, _PAGE, (_HEADS, _DIM), **opts)
    k[page, offset, head, feature] = 2.5 * direction

    # 每步、每头独立改变查询方向和幅度，保留明确的 Top-K 分界。
    rank = torch.rand((_STEPS, _HEADS, _GROUPS), **opts).argsort(dim=-1)
    rank = rank.repeat_interleave(_DIM // _GROUPS, dim=-1)
    jitter = torch.randint(0, 2, (_STEPS, _HEADS, _DIM), **opts)
    q = (2 * rank - 15 + jitter).float() * direction / 8.0
    k = k.flatten(0, 1)[:_TOTAL]
    return q.half().contiguous(), k.half().contiguous(), v.half().contiguous()


@torch.inference_mode()
def reference(seed):
    q, k, v = (x.double() for x in _inputs(seed))
    rows = []
    heads = torch.arange(_HEADS, device='cpu')[:, None]
    offsets = torch.arange(_PAGE, device='cpu')
    for step in range(_STEPS):
        length = _PREFILL + step + 1
        historical = (length - 1) // _PAGE
        boundary = historical * _PAGE
        query = q[step]
        pages = k[:boundary].reshape(historical, _PAGE, _HEADS, _DIM)

        # 直接求每个特征在页内的最大乘积，独立于上游元数据缓存。
        scores = (pages * query[None, None]).amax(dim=1).sum(dim=-1)
        scores = scores.transpose(0, 1).contiguous()
        order = torch.argsort(scores, dim=1, descending=True)
        selected = order[:, :_BUDGET - 1].sort(dim=1).values
        previous = (selected[:, :, None] * _PAGE + offsets).flatten(1)
        tail = torch.arange(boundary, length, device='cpu').expand(_HEADS, -1)
        tokens = torch.cat((previous, tail), dim=1)
        keys = k[tokens, heads]
        values = v[tokens, heads]
        logits = (keys * query[:, None, :]).sum(dim=-1) / math.sqrt(_DIM)
        weights = torch.softmax(logits, dim=-1)
        output = (weights[:, :, None] * values).sum(dim=1)
        rows.append(torch.cat((scores, selected.double(), output), dim=1))
    result = torch.cat(rows, dim=1).contiguous()
    if not torch.isfinite(result).all().item():
        raise RuntimeError('CPU reference contains non-finite values')
    return result


@torch.inference_mode()
def candidate(seed):
    import quest.utils as upstream

    root = Path('src').resolve()
    if not Path(upstream.__file__).resolve().is_relative_to(root):
        raise RuntimeError('quest.utils must come from the pinned src tree')
    device = torch.device('cuda', torch.cuda.current_device())
    q, k, v = (x.to(device=device) for x in _inputs(seed))
    ctrl = upstream.InferenceController(
        num_layers=1,
        num_heads=_HEADS,
        head_dim=_DIM,
        page_size=_PAGE,
        page_budget=_BUDGET,
        max_seq_len=_TOTAL,
        dtype=torch.float16,
        device=device,
    )
    rows = []
    try:
        ctrl.prepare_metadata(_PREFILL)
        ctrl.begin_forward(_PREFILL)
        try:
            upstream.append_kv(k[:_PREFILL], v[:_PREFILL], ctrl, 0)
        finally:
            ctrl.end_forward()

        for step in range(_STEPS):
            index = _PREFILL + step
            length = index + 1
            historical = (length - 1) // _PAGE
            page_count = historical + 1
            query = q[step:step + 1]
            ctrl.prepare_metadata(1)
            ctrl.begin_forward(1)
            try:
                upstream.append_kv(k[index:index + 1], v[index:index + 1], ctrl, 0)
                if (ctrl.kv_cache.seqlen != length or
                        ctrl.kv_cache.last_page_len != length - historical * _PAGE or
                        len(ctrl.kv_cache.indicies) != page_count or
                        ctrl.metadata_cache.seqlen != page_count or
                        len(ctrl.metadata_cache.indicies) != (page_count + _PAGE - 1) // _PAGE or
                        ctrl.metadata_cache.last_page_len != (page_count - 1) % _PAGE + 1):
                    raise RuntimeError('Invalid KV or metadata growth')
                if not ctrl.need_estimate() or ctrl.inference_page_budget != _BUDGET:
                    raise RuntimeError('Sparse page selection was not activated')

                scores = upstream.decode_estimate(query, ctrl, 0)
                if scores.shape != (_HEADS, historical) or not scores.is_cuda:
                    raise RuntimeError('Invalid upstream page scores')
                score_snapshot = scores.double().clone()
                upstream.decode_topk(scores, ctrl)
                physical = ctrl.topk_dindices_buffer
                if physical.shape != (_HEADS, _BUDGET - 1) or not physical.is_cuda:
                    raise RuntimeError('Invalid upstream selected pages')

                # 只将实际选中的物理页转换为逻辑页编号，用于跨实现比较。
                table = ctrl.kv_indices_with_last
                if table.numel() != page_count or table[-1].item() != ctrl.kv_last_page_idx:
                    raise RuntimeError('Invalid current page mapping')
                matches = physical[:, :, None] == table[None, None, :-1]
                if not (matches.sum(dim=-1) == 1).all().item():
                    raise RuntimeError('Selected page outside historical cache')
                logical = matches.long().argmax(dim=-1).sort(dim=1).values
                if (logical[:, 1:] == logical[:, :-1]).any().item():
                    raise RuntimeError('Duplicate selected pages')

                # 稀疏读取直接使用上游 Top-K 的物理页，当前页由控制器处理。
                output = upstream.decode_sparse_attn(query, ctrl, 0, physical)
                if output.shape != (1, _HEADS, _DIM) or not output.is_cuda:
                    raise RuntimeError('Invalid upstream sparse attention output')
                rows.append(torch.cat((score_snapshot, logical.double(), output[0].double()), dim=1))
            finally:
                ctrl.end_forward()

        result = torch.cat(rows, dim=1).contiguous()
        if not result.is_cuda or not torch.isfinite(result).all().item():
            raise RuntimeError('Invalid GPU baseline result')
        return result
    finally:
        ctrl.clean_states()
