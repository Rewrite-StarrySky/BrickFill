"""Pure-PyTorch stand-in for the three `flash_attn` varlen functions TRELLIS calls (sparse full / windowed attention), built on
`torch.nn.functional.scaled_dot_product_attention`: the real package has no prebuilt kernels for this GPU (sm_120). Same maths
(softmax scale 1/sqrt(head_dim), no mask, no dropout); numerics differ slightly. Segments are padded into one batch."""
import torch
import torch.nn.functional as F


def _varlen(q, k, v, cu_q, cu_k):
    """q [Tq, H, C], k [Tk, H, C], v [Tk, H, Co]; cu_* are cumulative segment offsets (int, length B + 1) -> [Tq, H, Co]."""
    batch = len(cu_q) - 1
    if batch == 1:
        out = F.scaled_dot_product_attention(q.transpose(0, 1)[None], k.transpose(0, 1)[None], v.transpose(0, 1)[None])
        return out[0].transpose(0, 1)
    len_q, len_k = cu_q[1:] - cu_q[:-1], cu_k[1:] - cu_k[:-1]
    max_q, max_k = int(len_q.max()), int(len_k.max())
    bq = torch.repeat_interleave(torch.arange(batch, device=q.device), len_q)
    bk = torch.repeat_interleave(torch.arange(batch, device=q.device), len_k)
    pq = torch.arange(q.shape[0], device=q.device) - cu_q[:-1][bq]
    pk = torch.arange(k.shape[0], device=q.device) - cu_k[:-1][bk]
    qp = q.new_zeros(batch, max_q, *q.shape[1:])
    kp = k.new_zeros(batch, max_k, *k.shape[1:])
    vp = v.new_zeros(batch, max_k, *v.shape[1:])
    qp[bq, pq], kp[bk, pk], vp[bk, pk] = q, k, v
    keep = (torch.arange(max_k, device=q.device)[None, :] < len_k[:, None])[:, None, None, :]
    out = F.scaled_dot_product_attention(qp.transpose(1, 2), kp.transpose(1, 2), vp.transpose(1, 2), attn_mask=keep)
    return out.transpose(1, 2)[bq, pq]


def flash_attn_varlen_qkvpacked_func(qkv, cu_seqlens, max_seqlen):
    q, k, v = qkv.unbind(dim=1)
    return _varlen(q, k, v, cu_seqlens, cu_seqlens)


def flash_attn_varlen_kvpacked_func(q, kv, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k):
    k, v = kv.unbind(dim=1)
    return _varlen(q, k, v, cu_seqlens_q, cu_seqlens_k)


def flash_attn_varlen_func(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k):
    return _varlen(q, k, v, cu_seqlens_q, cu_seqlens_k)
