"""MLX text encoder for the packed Qwen3-VL-32B tap (layer 49 output, before the final norm).

Same math as the torch path in engine.py (bf16 activations, fp32 RMSNorm, causal SDPA, text-only
M-RoPE == plain RoPE because all three position axes are equal), but the whole forward runs in MLX:
packed layer files are read on worker threads (two layers ahead) while the GPU unpacks the current
layer through the compiled _decoder binary and runs it. No unpack algorithm source lives here.
The read-ahead / async-eval pipelining idea follows Anionex/h3-image-mlx (Apache-2.0); no code copied.
"""
import os, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import mlx.core as mx
import torch

from . import _decoder as D

N_LAYERS = 50
HEADS, KV_HEADS, HEAD_DIM = 64, 8, 128
EPS = 1e-6
ROPE_BASE = 5_000_000.0
GROUP = 64
NORMS = {"input_layernorm.weight": "n_in", "post_attention_layernorm.weight": "n_post",
         "self_attn.q_norm.weight": "qn", "self_attn.k_norm.weight": "kn"}
LIN = {"self_attn.q_proj.weight": "q", "self_attn.k_proj.weight": "k", "self_attn.v_proj.weight": "v",
       "self_attn.o_proj.weight": "o", "mlp.gate_proj.weight": "g", "mlp.up_proj.weight": "u",
       "mlp.down_proj.weight": "d"}


def _cb(t, n):
    a = t.float().numpy().reshape(-1).astype(np.float32)
    if a.size < n:
        a = np.concatenate([a, np.full(n - a.size, np.nan, np.float32)])
    return mx.array(a[:n].copy())


def _bf16(t):
    return mx.array(t.to(torch.bfloat16).contiguous().view(torch.uint16).numpy()).view(mx.bfloat16)


def _host_layer(path):
    """Worker thread: file -> host mx arrays (no GPU work)."""
    p = torch.load(path, map_location="cpu", weights_only=True)
    lin = {}
    for name, st in p["streams"].items():
        shape = tuple(st["s1"]["shape"]); total = int(np.prod(shape)); ng = -(-total // GROUP); padded = ng * GROUP
        lin[LIN[name]] = (mx.array(st["s1"]["packed_indices"].numpy().reshape(-1)[: padded // 2]),
                          mx.array(st["s2"]["packed_indices"].numpy().reshape(-1)[: padded * 3 // 8]),
                          mx.array(st["s1"]["scales"].numpy().reshape(-1)[:ng].astype(np.float32)),
                          mx.array(st["s2"]["scales"].numpy().reshape(-1)[:ng].astype(np.float32)),
                          shape, total, padded)
    norms = {NORMS[k]: mx.array(v.to(torch.bfloat16).contiguous().view(torch.uint16).numpy())
             for k, v in p["bf16"].items()}   # viewed as bf16 on the main thread (lazy ops are per-thread)
    return lin, norms


def _unpack(e, cb1, cb2):
    p4, p3, s4, s3, shape, total, padded = e
    o = D.unpack_bf16(p4, p3, s4, s3, cb1, cb2, mx.array([total], dtype=mx.int64),
                      mx.array([0], dtype=mx.int64), total, padded, True)
    return o.reshape(shape).view(mx.bfloat16)


def _layer(x, lin, norms, cb1, cb2):
    T = x.shape[0]
    W = {k: _unpack(e, cb1, cb2) for k, e in lin.items()}
    if x.dtype == mx.float32:   # diagnostic fp32-activation reference (PHI_TE_F32=1), not the default
        W = {k: v.astype(mx.float32) for k, v in W.items()}
        norms = {k: v.astype(mx.float32) for k, v in norms.items()}
    h = mx.fast.rms_norm(x, norms["n_in"], EPS)
    q = (h @ W["q"].T).reshape(T, HEADS, HEAD_DIM)
    k = (h @ W["k"].T).reshape(T, KV_HEADS, HEAD_DIM)
    v = (h @ W["v"].T).reshape(T, KV_HEADS, HEAD_DIM)
    q = mx.fast.rms_norm(q, norms["qn"], EPS).transpose(1, 0, 2)[None]
    k = mx.fast.rms_norm(k, norms["kn"], EPS).transpose(1, 0, 2)[None]
    v = v.transpose(1, 0, 2)[None]
    q = mx.fast.rope(q, HEAD_DIM, traditional=False, base=ROPE_BASE, scale=1.0, offset=0)
    k = mx.fast.rope(k, HEAD_DIM, traditional=False, base=ROPE_BASE, scale=1.0, offset=0)
    o = mx.fast.scaled_dot_product_attention(q, k, v, scale=HEAD_DIM ** -0.5, mask="causal")
    o = o[0].transpose(1, 0, 2).reshape(T, HEADS * HEAD_DIM)
    x = x + o @ W["o"].T
    h = mx.fast.rms_norm(x, norms["n_post"], EPS)
    g = h @ W["g"].T
    x = x + ((g * mx.sigmoid(g)) * (h @ W["u"].T)) @ W["d"].T
    return x


def encode_ids(te_pack, ids, log=print, ahead=int(os.environ.get("PHI_TE_AHEAD", "3"))):
    """ids -> (T, 5120) bf16 mx array: output of decoder layer 49 (before the final norm)."""
    te_pack = Path(te_pack)
    t0 = time.perf_counter()
    cbs = torch.load(te_pack / "codebooks.pt", map_location="cpu", weights_only=True)
    cb1, cb2 = _cb(cbs["stream1_codebook"], 16), _cb(cbs["stream2_codebook"], 8)
    pool = ThreadPoolExecutor(ahead)
    futs = {i: pool.submit(_host_layer, te_pack / f"layer_{i:03d}.pt") for i in range(min(ahead, N_LAYERS))}
    emb = torch.load(te_pack / "embed_tokens.pt", map_location="cpu", weights_only=True, mmap=True)["weight"]
    x = _bf16(emb[torch.tensor(ids, dtype=torch.long)]); del emb
    if os.environ.get("PHI_TE_F32") == "1":
        x = x.astype(mx.float32)
    wait = 0.0; prev = None
    for i in range(N_LAYERS):
        tw = time.perf_counter(); lin, norms = futs.pop(i).result(); wait += time.perf_counter() - tw
        if i + ahead < N_LAYERS:
            futs[i + ahead] = pool.submit(_host_layer, te_pack / f"layer_{i + ahead:03d}.pt")
        norms = {k: v.view(mx.bfloat16) for k, v in norms.items()}
        x = _layer(x, lin, norms, cb1, cb2)
        mx.async_eval(x)
        if prev is not None:
            mx.eval(prev)          # keep at most ~2 layers of GPU work in flight
        prev = x
        del lin, norms
    mx.eval(x); pool.shutdown()
    log(f"text encoder (MLX): {len(ids)} tokens, {N_LAYERS} layers in {time.perf_counter() - t0:.2f}s "
        f"(waited on reads {wait:.2f}s)")
    return x
