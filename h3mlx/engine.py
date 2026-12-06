"""Text-encoder and VAE runtime helpers used by the MiniMax-H3 MLX pipeline.

Vendored and adapted from bio-neural-architectures/examples/h3_mac_generate.py so this
package does not import that repository at runtime.

Copyright (c) 2025 Bio-Neural AI Research Team
SPDX-License-Identifier: MIT

Packed text-encoder layer weights are unpacked through the precompiled h3mlx._decoder
binary (no unpack algorithm source lives here). The un-packed / shard-streamed TE path
and any Hugging Face download helpers are not vendored; a packed TE (`pack_te/`) is required.
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
import threading
import time
from pathlib import Path

import numpy as np
import mlx.core as mx
import torch
import torch.nn as nn

from . import _decoder as D

TEXT_ENCODER_LAYER = 50  # tap is the output of decoder layer 49, before the final norm
MAX_SEQUENCE_LENGTH = 4096
GROUP = 64
PIXEL_MEAN = (0.485, 0.456, 0.406)
PIXEL_STD = (0.229, 0.224, 0.225)
CACHE_LIMIT = float(os.environ.get("PHI_CACHE_GIB", "5.0")) * (1 << 30)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def free_device(device):
    if getattr(device, "type", None) == "mps":
        torch.mps.synchronize()
        torch.mps.empty_cache()


def maybe_free(device):
    if getattr(device, "type", None) != "mps":
        return
    if torch.mps.driver_allocated_memory() > CACHE_LIMIT:
        torch.mps.synchronize()
        torch.mps.empty_cache()


def _set_param(module, pname, value):
    owner, _, leaf = pname.rpartition(".")
    setattr(module.get_submodule(owner) if owner else module, leaf, nn.Parameter(value, requires_grad=False))


def _geom(shape):
    total = int(np.prod(shape))
    ng = -(-total // GROUP)
    return total, ng, ng * GROUP


def _pad_cb(t, n):
    a = np.asarray(t.float().cpu().contiguous().numpy(), dtype=np.float32).reshape(-1)
    if a.size < n:
        a = np.concatenate([a, np.full(n - a.size, np.nan, np.float32)])
    return mx.array(a[:n].copy())


def unpack_linear(e1, e2, cb1, cb2, device):
    """Unpack one two-stream packed linear to a torch bf16 weight via the compiled decoder."""
    shape = tuple(e1["shape"])
    total, ng, padded = _geom(shape)
    p4 = mx.array(e1["packed_indices"].numpy()).reshape(-1)[: padded // 2]
    p3 = mx.array(e2["packed_indices"].numpy()).reshape(-1)[: padded * 3 // 8]
    s4 = mx.array(e1["scales"].numpy()).reshape(-1)[:ng].astype(mx.float32)
    s3 = mx.array(e2["scales"].numpy()).reshape(-1)[:ng].astype(mx.float32)
    o = D.unpack_bf16(p4, p3, s4, s3, cb1, cb2,
                      mx.array([total], dtype=mx.int64), mx.array([0], dtype=mx.int64),
                      total, padded, True)
    bits = np.array(o.reshape(shape).view(mx.uint16), copy=True)
    return torch.from_numpy(bits).view(torch.bfloat16).to(device)


class _Prefetch:
    """Load the next packed TE layer on a worker thread while the current layer runs."""

    def __init__(self):
        self.th = self.path = self.res = None

    def start(self, path):
        self.path = Path(path)
        self.res = None

        def run():
            self.res = torch.load(self.path, map_location="cpu", weights_only=True)

        self.th = threading.Thread(target=run, daemon=True)
        self.th.start()

    def get(self, path):
        path = Path(path)
        if self.th is not None and self.path == path:
            self.th.join()
            res, self.th, self.res = self.res, None, None
            if res is not None:
                return res
        return torch.load(path, map_location="cpu", weights_only=True)


class Passthrough(nn.Module):
    """Stands in for a module that must not run: returns its first argument, ignores the rest."""

    def forward(self, x, *args, **kwargs):
        return x


def build_meta_te(local, device):
    """Meta-device Qwen3-VL whose decoder layers get streamed; visual tower and lm_head never load.
    Layers 50-63 and the final norm are Passthrough: the tap is decoder layer 49's output."""
    from accelerate import init_empty_weights
    from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration
    cfg = Qwen3VLConfig.from_pretrained(str(Path(local) / "text_encoder"))
    with init_empty_weights(include_buffers=False):
        te = Qwen3VLForConditionalGeneration(cfg)
    te.eval()
    text = te.model.language_model
    n_layers = text.config.num_hidden_layers
    for i in range(TEXT_ENCODER_LAYER, n_layers):
        text.layers[i] = Passthrough()
    text.norm = Passthrough()
    for name, buf in list(text.named_buffers()):
        if not buf.is_meta:
            owner, _, leaf = name.rpartition(".")
            setattr(text.get_submodule(owner) if owner else text, leaf, buf.to(device))
    return te


def run_text_encoder_packed(te, te_pack, tokenizer, prompt, n_tokens, device):
    """Packed-TE forward: layer weights from pack_te/layer_XXX.pt, unpacked by the compiled decoder."""
    te_pack = Path(te_pack)
    text = te.model.language_model
    ids = tokenizer(prompt, add_special_tokens=False)["input_ids"][:MAX_SEQUENCE_LENGTH]
    n_tokens = min(n_tokens, len(ids))
    ids = ids[:n_tokens]
    input_ids = torch.tensor([ids], dtype=torch.long, device=device)
    mm = torch.zeros_like(input_ids)
    cbs = torch.load(te_pack / "codebooks.pt", map_location="cpu", weights_only=True)
    cb1 = _pad_cb(cbs["stream1_codebook"], 16)
    cb2 = _pad_cb(cbs["stream2_codebook"], 8)
    pf = _Prefetch()
    tap, handles = {}, []

    def make_hooks(i):
        def pre(module, args):
            payload = pf.get(te_pack / f"layer_{i:03d}.pt")
            if i + 1 < TEXT_ENCODER_LAYER:
                pf.start(te_pack / f"layer_{i + 1:03d}.pt")
            for pname, st in payload["streams"].items():
                _set_param(module, pname, unpack_linear(st["s1"], st["s2"], cb1, cb2, device))
            for pname, t in payload["bf16"].items():
                _set_param(module, pname, t.to(device))

        def post(module, args, output):
            for pname, _p in list(module.named_parameters()):
                owner, _, leaf = pname.rpartition(".")
                setattr(module.get_submodule(owner) if owner else module, leaf, None)
            maybe_free(device)

        handles.append(text.layers[i].register_forward_pre_hook(pre))
        handles.append(text.layers[i].register_forward_hook(post))

    pf.start(te_pack / "layer_000.pt")
    for i in range(TEXT_ENCODER_LAYER):
        make_hooks(i)
    handles.append(text.layers[TEXT_ENCODER_LAYER - 1].register_forward_hook(
        lambda m, a, o: tap.__setitem__("h", o)))
    emb = torch.load(te_pack / "embed_tokens.pt", map_location="cpu", weights_only=True, mmap=True)
    _set_param(text.embed_tokens, "weight", emb["weight"].to(device))
    del emb
    log(f"text encoder (packed): {len(ids)} tokens, {TEXT_ENCODER_LAYER} layers from {te_pack}")
    with torch.no_grad():
        te.model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids), mm_token_type_ids=mm,
                 use_cache=False)
    for h in handles:
        h.remove()
    assert "h" in tap, "the tap hook never fired"
    return tap["h"][0].detach()


def encode_prompt(local, tokenizer, prompt, n_text, device, token=None, te_pack=None, cache_dir=None):
    """(1, T, D) prompt embedding from the packed TE; optional disk cache by hash.

    `token` is accepted for call-compatibility and ignored (the shard-streamed BF16 TE path
    is not vendored). `te_pack` is required on a cache miss.
    """
    if not te_pack:
        raise ValueError("Philattice H3: a packed text encoder (pack_te/) is required.")
    backend = os.environ.get("PHI_TE", "mlx")
    tag = "pack:" + hashlib.sha256((Path(te_pack) / "manifest.json").read_bytes()).hexdigest()[:16]
    if backend == "mlx":
        tag += ":mlx"   # MLX forward differs from torch in the last bits (cos 0.99997); keep caches apart
    key = hashlib.sha256(f"{prompt}\x00{n_text}\x00{tag}".encode()).hexdigest()
    path = Path(cache_dir) / f"{key}.pt" if cache_dir else None
    t0 = time.perf_counter()
    if path is not None and path.exists():
        enc = torch.load(path, map_location="cpu", weights_only=True)["enc"].to(device)
        log(f"prompt embedding: cache hit {path.name[:12]} ({tag}) in {time.perf_counter() - t0:.2f}s")
        return enc, "cache"
    if backend == "mlx":
        from . import te_mlx
        ids = tokenizer(prompt, add_special_tokens=False)["input_ids"][:MAX_SEQUENCE_LENGTH][:n_text]
        x = te_mlx.encode_ids(te_pack, ids, log=log)
        bits = np.array(x.view(mx.uint16), copy=True)
        del x
        mx.clear_cache()
        enc = torch.from_numpy(bits).view(torch.bfloat16)[None]
    else:
        te = build_meta_te(local, device)
        enc = run_text_encoder_packed(te, te_pack, tokenizer, prompt, n_text, device)[None]
        del te
        gc.collect()
        free_device(device)
    log(f"TE stage ({tag}): {time.perf_counter() - t0:.1f}s")
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"enc": enc.cpu(), "prompt": prompt, "n_text": n_text, "te": tag}, path)
    return enc, tag


def remap_vae_state(sd):
    """Remap a legacy 0.37-era `vae/` state dict to current AutoencoderKLMiniMaxH3Image names.

    Transform details follow diffusers' own convert script: fused qkv is interleaved per head,
    ff gate/up halves are swapped, to_out -> to_out.0, old encoder tree -> down_blocks,
    x_embedder -> proj_in, mask_token dropped. Prefer `vae_diffusers/` when it is present.
    """
    import re
    out = {}
    for key, val in sd.items():
        if key == "decoder.mask_token":
            continue
        m = re.match(r"(.*)\.attn\.to_qkv\.(weight|bias)$", key)
        if m:
            heads = val.shape[0] // 192
            qkv = val.reshape(heads, 3, 64, *val.shape[1:])
            for j, name in enumerate("qkv"):
                out[f"{m.group(1)}.attn.to_{name}.{m.group(2)}"] = qkv[:, j].reshape(heads * 64, *val.shape[1:])
            continue
        m = re.match(r"(.*)\.attn\.to_out\.(weight|bias)$", key)
        if m:
            out[f"{m.group(1)}.attn.to_out.0.{m.group(2)}"] = val
            continue
        m = re.match(r"(.*)\.ff\.w1\.(weight|bias)$", key)
        if m:
            half = val.shape[0] // 2
            out[f"{m.group(1)}.ff.net.0.proj.{m.group(2)}"] = torch.cat([val[half:], val[:half]], dim=0)
            continue
        m = re.match(r"(.*)\.ff\.w2\.(weight|bias)$", key)
        if m:
            out[f"{m.group(1)}.ff.net.2.{m.group(2)}"] = val
            continue
        m = re.match(r"encoder\.down\.(\d+)\.block\.(\d+)\.(conv1|conv2|norm1|norm2|nin_shortcut)\.(weight|bias)$", key)
        if m:
            sub = m.group(3) if m.group(3) != "nin_shortcut" else "conv_shortcut"
            out[f"encoder.down_blocks.{m.group(1)}.resnets.{m.group(2)}.{sub}.{m.group(4)}"] = val
            continue
        m = re.match(r"encoder\.down\.(\d+)\.downsample\.conv\.(weight|bias)$", key)
        if m:
            out[f"encoder.down_blocks.{m.group(1)}.downsamplers.0.conv.{m.group(2)}"] = val
            continue
        m = re.match(r"decoder\.x_embedder\.(weight|bias)$", key)
        if m:
            out[f"decoder.proj_in.{m.group(1)}"] = val
            continue
        out[key] = val
    return out


def load_vae(local, device):
    """Load the MiniMax-H3 image VAE. Prefers the official `vae_diffusers/` folder (no remap)."""
    from safetensors.torch import load_file
    from diffusers import AutoencoderKLMiniMaxH3Image
    local = Path(local)
    official, folder = local / "vae_diffusers", local / "vae"
    half = local / "vae_fp16"
    if os.environ.get("PHI_VAE_DTYPE", "fp16") == "fp16":
        # fp16 decode: PSNR ~75 dB vs fp32 at 1024^2 (LPIPS 0.0000), 2x faster, half the memory.
        src = half if (half / "config.json").exists() else official
        if (src / "config.json").exists():
            return AutoencoderKLMiniMaxH3Image.from_pretrained(str(src), torch_dtype=torch.float16).eval().to(device)
    if (official / "config.json").exists():
        return AutoencoderKLMiniMaxH3Image.from_pretrained(str(official), torch_dtype=torch.float32).eval().to(device)
    if not folder.exists():
        raise FileNotFoundError(f"Philattice H3: no VAE found under {local} (expected vae_diffusers/ or vae/).")
    cls_name = json.loads((folder / "config.json").read_text()).get("_class_name")
    if cls_name == "AutoencoderKL":
        from diffusers import AutoencoderKL
        return AutoencoderKL.from_pretrained(str(folder), torch_dtype=torch.float32).eval().to(device)
    vae = AutoencoderKLMiniMaxH3Image.from_config(AutoencoderKLMiniMaxH3Image.load_config(str(folder)))
    state = remap_vae_state(load_file(str(folder / "diffusion_pytorch_model.safetensors")))
    missing, unexpected = vae.load_state_dict(state, strict=False, assign=True)
    assert not missing and not unexpected, (len(missing), len(unexpected))
    assert not any(p.is_meta for p in vae.parameters()), "the remap left meta parameters"
    return vae.eval().to(device)
