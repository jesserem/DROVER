"""Mask-free causal attention for Gemma-4 training forwards, and its registration with transformers.

FlashAttention-2 serves the 28 sliding-window layers (head dim 256); the 7 global layers (head dim 512, beyond
FA2, cuDNN and FlexAttention) use the blockwise attention custom ops below. Training (train_sft.py) and
evaluation (evaluate.py) both import this module. It is never run as __main__, so there is exactly one copy of
the custom ops and of the attention function per process: train_sft.py runs as __main__, and evaluation once
imported it a second time during validation, which re-registered both and made the compiled layers recompile
inside gradient checkpointing (MIS run, 2026-10-26: "different number of tensors saved").
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

HYBRID = "llmcos_hybrid"
_BACKENDS = {"efficient": SDPBackend.EFFICIENT_ATTENTION, "cudnn": SDPBackend.CUDNN_ATTENTION,
             "flash": SDPBackend.FLASH_ATTENTION, "math": SDPBackend.MATH}
SDPA_BACKENDS = [SDPBackend.EFFICIENT_ATTENTION, SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION]
# Global (head dim 512) layers: "blockwise" (below) or "sdpa" (only the generic efficient/math kernels
# accept d=512; the efficient one is ~5x slower at MIS lengths, as measured).
GLOBAL_ATTN = {"impl": "blockwise", "block": 1024, "sliding": "fa2"}   # sliding "blockwise": fp32 gate only


# ---------------------------------------------------------------------------
# Attention for mask-free training forwards
# ---------------------------------------------------------------------------

# Fallback when bf16 matmuls cannot write fp32 (torch.bmm(..., out_dtype=)): bf16 values are exact in TF32,
# so fp32 matmuls of upcast bf16 tensors keep exact products on tensor cores, at half the bf16 rate.
torch.backends.cuda.matmul.allow_tf32 = True
_BMM_OUT_DTYPE = None


def _bmm32(a, b):
    """a @ b with fp32 output: bf16 tensor-core GEMM writing fp32 when available (cuBLAS accumulates in fp32)."""
    global _BMM_OUT_DTYPE
    if a.is_cuda and a.dtype == torch.bfloat16:
        if _BMM_OUT_DTYPE is None:
            try:
                torch.bmm(a[:1, :8], b[:1, :, :8], out_dtype=torch.float32)
                _BMM_OUT_DTYPE = True
            except (RuntimeError, TypeError):
                _BMM_OUT_DTYPE = False
        if _BMM_OUT_DTYPE:
            return torch.bmm(a, b, out_dtype=torch.float32)
    return torch.bmm(a.float(), b.float()) if a.dtype != torch.float64 else torch.bmm(a, b)


def _scores(q, k, q0, g, scale, window=None):
    """Masked fp32 scores (N, G*Bq, e) of the query block at positions q0.. (G heads folded into the rows).

    window: keep only the last `window` keys of each query (sliding layers; used by the fp32 gate).
    """
    s = _bmm32(q, k.transpose(1, 2))
    if scale != 1.0:
        s.mul_(scale)
    bq = q.shape[1] // g
    sv = s.view(s.shape[0], g, bq, -1)
    sv[..., q0:q0 + bq].masked_fill_(torch.ones(bq, bq, dtype=torch.bool, device=s.device).triu_(1), float("-inf"))
    if window:
        qpos = torch.arange(q0, q0 + bq, device=s.device)[:, None]
        sv.masked_fill_(torch.arange(s.shape[-1], device=s.device)[None] <= qpos - window, float("-inf"))
    return s


def _probs_eager(s, out_dtype):
    """(exp(s - lse) as out_dtype, lse) for masked fp32 scores s (N, R, e)."""
    lse = torch.logsumexp(s, dim=-1, keepdim=True)
    return torch.exp(s - lse).to(out_dtype), lse


def _probs_grad_eager(s, lse, dp, delta, scale, out_dtype):
    """P = exp(s - lse) and dS = P * (dP - delta) * scale, both as out_dtype, from fp32 s and dP."""
    p = torch.exp(s - lse)
    return p.to(out_dtype), (p * (dp - delta) * scale).to(out_dtype)


# The elementwise work on the fp32 scores dominates blockwise attention (the matmuls are ~1/4 of its time at
# MIS lengths): fused by torch.compile into one reduction + one pointwise pass forward, one pass backward,
# instead of ~5 and ~7 passes. Dynamic shapes: one compile for all key lengths. Eager on CPU (tests).
_FUSED = {"probs": torch.compile(_probs_eager, dynamic=True), "grad": torch.compile(_probs_grad_eager, dynamic=True),
          "ok": True}


def _fused(name, eager, *args):
    if args[0].is_cuda and _FUSED["ok"]:
        try:
            return _FUSED[name](*args)
        except Exception as e:  # noqa: BLE001 - fall back to the identical eager math
            print(f"blockwise attention: fused {name} failed ({type(e).__name__}: {e}); using eager", flush=True)
            _FUSED["ok"] = False
    return eager(*args)


# Blockwise causal attention as torch.library custom ops (as FlashAttention-2 registers its kernels): to
# torch.compile it is one opaque node with a shape-only fake, so compiled layers have no graph break and no
# per-length recompilation, and activation checkpointing sees one consistent set of saved tensors.
# FlashAttention's algorithm at block granularity: fp32 scores and softmax, P in bf16 for P @ V; forward saves
# only the log-sum-exp, backward recomputes P from it; dK/dV accumulate over query blocks in fp32.
# Layout: q (N, G, L, D) with the G query heads of one KV head; k, v (N, L, D); window 0 = full causal.

@torch.library.custom_op("llmcos::blockwise_attn_fwd", mutates_args=())
def _blockwise_fwd(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float, block: int,
                   window: int) -> tuple[torch.Tensor, torch.Tensor]:
    n, g, length, d = q.shape
    o = torch.empty_like(q)
    lse = torch.empty(n, g, length, dtype=torch.promote_types(q.dtype, torch.float32), device=q.device)
    for a in range(0, length, block):
        e = min(length, a + block)
        s = _scores(q[:, :, a:e].reshape(n, g * (e - a), d), k[:, :e], a, g, scale, window)
        p, m = _fused("probs", _probs_eager, s, v.dtype)
        o[:, :, a:e] = torch.bmm(p, v[:, :e]).view(n, g, e - a, d)
        lse[:, :, a:e] = m.view(n, g, e - a)
    return o, lse


@_blockwise_fwd.register_fake
def _(q, k, v, scale, block, window):
    return torch.empty_like(q), q.new_empty(q.shape[:-1], dtype=torch.promote_types(q.dtype, torch.float32))


@torch.library.custom_op("llmcos::blockwise_attn_bwd", mutates_args=())
def _blockwise_bwd(do: torch.Tensor, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, o: torch.Tensor,
                   lse: torch.Tensor, scale: float, block: int,
                   window: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n, g, length, d = q.shape
    acc = lse.dtype
    dq = torch.empty_like(q)
    dk = torch.zeros(k.shape, dtype=acc, device=k.device)
    dv = torch.zeros(v.shape, dtype=acc, device=v.device)
    delta = (do.to(acc) * o.to(acc)).sum(-1)                        # (N, G, L)
    for a in range(0, length, block):
        e = min(length, a + block)
        qb = q[:, :, a:e].reshape(n, g * (e - a), d)
        dob = do[:, :, a:e].reshape(n, g * (e - a), d)
        s = _scores(qb, k[:, :e], a, g, scale, window)
        dp = _bmm32(dob, v[:, :e].transpose(1, 2))
        p, ds = _fused("grad", _probs_grad_eager, s, lse[:, :, a:e].reshape(n, -1, 1), dp,
                       delta[:, :, a:e].reshape(n, -1, 1), scale, q.dtype)
        del s, dp
        dv[:, :e] += _bmm32(p.transpose(1, 2), dob)
        dq[:, :, a:e] = torch.bmm(ds, k[:, :e]).view(n, g, e - a, d)
        dk[:, :e] += _bmm32(ds.transpose(1, 2), qb)
    return dq, dk.to(k.dtype), dv.to(v.dtype)


@_blockwise_bwd.register_fake
def _(do, q, k, v, o, lse, scale, block, window):
    return torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)


def _blockwise_setup(ctx, inputs, output):
    q, k, v, scale, block, window = inputs
    ctx.save_for_backward(q, k, v, output[0], output[1])
    ctx.args = (scale, block, window)


def _blockwise_backward(ctx, do, dlse):
    q, k, v, o, lse = ctx.saved_tensors
    dq, dk, dv = _blockwise_bwd(do.contiguous(), q, k, v, o, lse, *ctx.args)
    return dq, dk, dv, None, None, None


_blockwise_fwd.register_autograd(_blockwise_backward, setup_context=_blockwise_setup)


def blockwise_causal_attention(q, k, v, scale=1.0, block=1024, window=None):
    """softmax(q k^T * scale + causal mask) v; q: (B, Hq, L, D), k, v: (B, Hkv, L, D) with Hkv | Hq.

    Query blocks only meet the keys up to their own end, so about half of the
    L x L scores are computed, all in tensor-core matmuls; at most one block's
    scores exist at a time, in forward and in backward.
    """
    b, hq, length, d = q.shape
    hkv = k.shape[1]
    with torch.autocast("cuda", enabled=False):
        o, _ = _blockwise_fwd(q.reshape(b * hkv, hq // hkv, length, d).contiguous(),   # head h = kv_head * g + i
                              k.reshape(b * hkv, length, d).contiguous(), v.reshape(b * hkv, length, d).contiguous(),
                              float(scale), int(block), int(window or 0))
    return o.reshape(b, hq, length, d)


def hybrid_attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, sliding_window=None,
                     **kwargs):
    """Causal attention without a mask; exact for the real tokens of right-padded batches.

    q: (B, Hq, L, D); k, v: (B, Hkv, L, D). Returns (B, L, Hq, D). Sliding-window
    layers (D=256) use FlashAttention-2; the global layers (D=512) use
    blockwise_causal_attention or SDPA.
    """
    if attention_mask is not None or query.shape[2] != key.shape[2]:
        raise RuntimeError(f"{HYBRID} serves mask-free training forwards only (no cache, no padding mask)")
    if GLOBAL_ATTN["sliding"] == "blockwise" and sliding_window:
        out = blockwise_causal_attention(query, key, value, 1.0 if scaling is None else scaling,
                                         GLOBAL_ATTN["block"], window=sliding_window)
        return out.transpose(1, 2), None
    if query.shape[-1] <= 256:
        from flash_attn import flash_attn_func
        window = (sliding_window - 1, 0) if sliding_window else (-1, -1)
        out = flash_attn_func(query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2),
                              softmax_scale=scaling, causal=True, window_size=window)
        return out, None
    scale = 1.0 if scaling is None else scaling
    if GLOBAL_ATTN["impl"] == "blockwise":
        out = blockwise_causal_attention(query, key, value, scale, GLOBAL_ATTN["block"])
        return out.transpose(1, 2), None
    rep = query.shape[1] // key.shape[1]
    if rep > 1:
        key, value = key.repeat_interleave(rep, 1), value.repeat_interleave(rep, 1)
    with sdpa_kernel(SDPA_BACKENDS):
        out = F.scaled_dot_product_attention(query, key, value, is_causal=True, scale=scale)
    return out.transpose(1, 2), None


def register_attention():
    from transformers import AttentionInterface
    AttentionInterface.register(HYBRID, hybrid_attention)


def set_attn(lm, name):
    # Read at every forward by the attention modules and the mask builders. A
    # name without a registered mask function gets no mask at all.
    lm.config._attn_implementation = name
