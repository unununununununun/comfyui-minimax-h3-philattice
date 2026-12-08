"""ComfyUI node wrapper for the MiniMax-H3 MLX image pipeline (open). The decoder (unpack + fused
int8 quantizer) is the precompiled _decoder binary; this wrapper only exposes runtime knobs."""
import os
from pathlib import Path

from . import hub

MODELS = hub.default_models_dir()      # H3_MODELS_DIR, else an existing ~/phi-h3, else ~/.cache/philattice-h3
HISTORY = MODELS / "comfy_prompt_history.jsonl"

# ~1 MP canvases, all sides multiples of 16. "custom" leaves the width/height widgets untouched.
ASPECT_PRESETS = {
    "custom": None,
    "1:1  1024x1024": (1024, 1024),
    "2:3  832x1248": (832, 1248),
    "3:2  1248x832": (1248, 832),
    "3:4  896x1184": (896, 1184),
    "4:3  1184x896": (1184, 896),
    "9:16  768x1344": (768, 1344),
    "16:9  1344x768": (1344, 768),
}
ASPECT_CHOICES = list(ASPECT_PRESETS.keys())


# DiT weight variants (same model, different residual width). Standard is the shipped default.
WEIGHTS = {
    "Standard (7.5 bpw, 4+3)": "pack",
    "Light (6.5 bpw, 4+2)": "pack_6b",
    "Compact (5.5 bpw, 4+1)": "pack_5b",
}
WEIGHTS_DEFAULT = "Standard (7.5 bpw, 4+3)"

# Kernel set, chosen per run. "standard" = exactly the shipped code path.
KERNELS = ["standard", "msl"]
PIN_CHOICES = ["auto", "off", "4", "8", "12", "16"]   # pin_blocks: auto = sized from free memory; off; or a fixed count


def _pack_ok(d):
    return d.is_dir() and (d / "block_000.pt").exists() and (d / "codebooks.pt").exists()


def _weight_choices():
    """All variants when downloading is enabled (a missing one is fetched on first use); otherwise the installed
    ones only (Standard is always listed so the default never changes)."""
    if hub.autodownload_enabled():
        return list(WEIGHTS.keys())
    return [k for k, v in WEIGHTS.items() if k == WEIGHTS_DEFAULT or _pack_ok(MODELS / v)]


def _resolve_pack(weights):
    """weights label (or a legacy pack dir name from old workflows) -> pack dir, with a clear error if missing."""
    name = WEIGHTS.get(weights, weights or "pack")
    d = MODELS / name
    if not _pack_ok(d) or (name != "pack" and not (MODELS / f"{name}_w8scales" / "block_000.npz").exists()) \
            or (name == "pack" and not (MODELS / "pack_w8scales" / "block_000.npz").exists()):
        hub.ensure_variant(MODELS, name)      # no-op for local installs; downloads from Hugging Face otherwise
    if not _pack_ok(d):
        raise ValueError(f"Philattice H3: weights '{weights}' are not installed (expected {d} with block_000.pt and "
                         f"codebooks.pt). Choose '{WEIGHTS_DEFAULT}' or install that pack.")
    if name != "pack" and not (MODELS / f"{name}_w8scales" / "block_000.npz").exists():
        raise ValueError(f"Philattice H3: weights '{weights}' are missing their int8 scales ({MODELS / (name + '_w8scales')}).")
    return d


def _find_packs():
    packs = []
    for d in sorted(MODELS.glob("pack*")):
        if d.is_dir() and (d / "block_000.pt").exists() and (d / "codebooks.pt").exists():
            packs.append(d.name)
    return packs or ["pack"]


class MiniMaxH3MLXSampler:
    """Generate an image with the MiniMax-H3 MLX path (W8A8 int8 / bf16), Apple-silicon only."""

    @classmethod
    def INPUT_TYPES(cls):
        weights = _weight_choices()
        return {
            "required": {
                "prompt": ("STRING", {"multiline": True,
                           "default": "a red fox sitting in a snowy pine forest at sunrise, photorealistic"}),
                "seed": ("INT", {"default": 77, "min": 0, "max": 2**31 - 1}),
                "aspect": (ASPECT_CHOICES, {"default": "1:1  1024x1024",
                           "tooltip": "Presets override width and height. Choose custom to set size manually."}),
                "width": ("INT", {"default": 1024, "min": 256, "max": 2048, "step": 16,
                           "tooltip": "Multiple of 16. Ignored when an aspect preset is selected."}),
                "height": ("INT", {"default": 1024, "min": 256, "max": 2048, "step": 16,
                           "tooltip": "Multiple of 16. Ignored when an aspect preset is selected."}),
                "steps": ("INT", {"default": 6, "min": 6, "max": 6}),  # H3 ships a fixed 6-sigma schedule
                "mode": (["int8", "bf16"], {"default": "int8"}),
                "cashback": ("BOOLEAN", {"default": True}),      # full decode vs primary-stream-only
                "weights": (weights, {"default": WEIGHTS_DEFAULT,
                            "tooltip": "DiT weights. Standard 7.5 bpw is the default. Light (6.5 bpw) and Compact "
                                       "(5.5 bpw) are smaller and read less from disk, at a measurable fidelity cost. "
                                       "A variant that is not on disk is downloaded from Hugging Face on first use."}),
                "qkv_shared": ("BOOLEAN", {"default": True}),    # share q/k/v activation quant (int8 only)
                "batch_count": ("INT", {"default": 1, "min": 1, "max": 8,
                                "tooltip": "Generate N images with consecutive seeds (seed, seed+1, …) in one run."}),
                "kernels": (KERNELS, {"default": "standard",
                            "tooltip": "standard = shipped kernels. msl = adaLN select + fused Hadamard/int8 activation-quant "
                                       "Metal kernel (int8 mode only). Same image bit-for-bit. Gain depends on resolution: ~17-21% faster DiT at 1024²/2048² on an M5 Air, none below ~900 px (SSD-bound)."}),
            },
            "optional": {
                "pin_blocks": (PIN_CHOICES, {"default": "auto",
                               "tooltip": "Keep some evenly spaced packed DiT blocks in RAM between steps and runs, so each step reads "
                                          "less from the SSD (most useful below ~900 px). auto = sized from free memory with a safety "
                                          "margin and released if swap grows; off = shipped behaviour; or a fixed number of blocks "
                                          "(~0.35 GB each). Same image bit-for-bit."}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "generate"
    CATEGORY = "Philattice"
    OUTPUT_NODE = True

    def generate(self, prompt, seed, width, height, steps, mode, cashback, qkv_shared,
                 weights=WEIGHTS_DEFAULT, aspect="custom", batch_count=1, pack=None, kernels="standard",
                 pin_blocks="auto"):
        from .safety import check as _safety_check
        _safety_check(prompt)
        import numpy as np, torch
        from . import pipeline as P
        preset = ASPECT_PRESETS.get(aspect)
        if preset is not None:
            width, height = preset
        if width % 16 or height % 16 or not (256 <= width <= 2048) or not (256 <= height <= 2048):
            raise ValueError(f"Philattice H3: width and height must be multiples of 16 between 256 and 2048 "
                             f"(got {width}x{height}). Examples: 1024x1024, 832x1248 (2:3), 1248x832 (3:2).")
        pack_dir = _resolve_pack(pack if (pack and weights == WEIGHTS_DEFAULT) else weights)
        hub.ensure_runtime(MODELS)            # text encoder, statics, tokenizer, VAE (only what is missing)
        n = max(1, min(int(batch_count), 8))
        try:
            import comfy.utils
            pbar = comfy.utils.ProgressBar(8 * n)
        except Exception:
            pbar = None
        done = {"k": 0}
        def _log(m):
            print("[h3mlx]", m, flush=True)
            if pbar is not None and (m.startswith("pre-DiT") or m.startswith("step ")):
                pbar.update(1); done["k"] += 1
        from . import kernels_open as K
        msl = kernels == "msl"
        if msl and mode != "int8":
            print("[h3mlx] kernels=msl needs mode=int8; using standard kernels for this run", flush=True)
            msl = False
        prev = (P.ADALN_SEL, K.ACTQ)
        P.ADALN_SEL, K.ACTQ = msl, msl
        print(f"[h3mlx] kernels: {'msl' if msl else 'standard'}", flush=True)
        try:
            return self._run(prompt, seed, width, height, mode, cashback, qkv_shared, pack_dir, n, pbar, done, _log,
                             "msl" if msl else "standard", pin_blocks)
        finally:
            P.ADALN_SEL, K.ACTQ = prev

    def _run(self, prompt, seed, width, height, mode, cashback, qkv_shared, pack_dir, n, pbar, done, _log, kern, pin_blocks="auto"):
        import numpy as np, torch
        from . import pipeline as P
        frames, times = [], []
        for i in range(n):
            s = int(seed) + i
            out = P.generate(prompt, seed=s, hw=width // 16, hh=height // 16, mode=mode,
                             cashback=bool(cashback), pack=str(pack_dir),
                             qkv_shared=bool(qkv_shared), decode=True, log=_log, pin_blocks=pin_blocks)
            frames.append(torch.from_numpy(np.asarray(out["image"], dtype=np.float32)))
            times.append(out["total_s"])
            print(f"[h3mlx] image {i+1}/{n} seed {s} kernels={kern}: {out['total_s']:.1f}s "
                  f"(DiT {out['dit_s']:.1f}s, decode {out.get('decode_s',0):.1f}s)")
            try:
                import json as _j, time as _t
                with open(HISTORY, "a") as _f:
                    rec = {"t": _t.strftime("%Y-%m-%d %H:%M:%S"), "prompt": prompt, "seed": s,
                           "w": width, "h": height, "mode": mode, "weights": pack_dir.name, "time_s": round(out["total_s"], 1),
                           "kernels": kern, "pin_blocks": str(pin_blocks)}
                    if n > 1:
                        rec["batch"] = f"{i+1}/{n}"
                    _f.write(_j.dumps(rec, ensure_ascii=False) + "\n")
            except Exception as _e:
                print("[h3mlx] history write failed", _e)
        if pbar is not None:
            remain = 8 * n - done["k"]
            if remain > 0:
                pbar.update(remain)
        img = torch.stack(frames, dim=0)  # (N,H,W,3)
        total = sum(times)
        if n == 1:
            phi_time = f"{times[0]:.1f}"
        else:
            phi_time = " + ".join(f"{x:.1f}" for x in times) + f" = {total:.1f}"
            print(f"[h3mlx] batch of {n} done: {phi_time}s")
        return {"ui": {"phi_time": [phi_time]}, "result": (img,)}


def _hook_comfy_unload():
    """When ComfyUI frees models (the 'Unload Models' / 'Free model and node cache' buttons) also release the pinned DiT blocks."""
    try:
        import comfy.model_management as mm
    except Exception:
        return
    if getattr(mm, "_h3_pin_hooked", False) or not hasattr(mm, "unload_all_models"):
        return
    orig = mm.unload_all_models
    def unload_all_models(*a, **k):
        try:
            import sys
            P = sys.modules.get(__package__ + ".pipeline")
            if P is not None:
                P.release_pinned("ComfyUI unload models", lambda m: print("[h3mlx]", m, flush=True))
        except Exception as e:
            print("[h3mlx] pin release failed:", e, flush=True)
        return orig(*a, **k)
    mm.unload_all_models = unload_all_models
    mm._h3_pin_hooked = True


_hook_comfy_unload()


NODE_CLASS_MAPPINGS = {"MiniMaxH3MLXSampler": MiniMaxH3MLXSampler}
NODE_DISPLAY_NAME_MAPPINGS = {"MiniMaxH3MLXSampler": "Philattice · MiniMax-H3 Sampler (MLX)"}


def _history(limit=50):
    import json as _j
    seen, res = set(), []
    try:
        lines = HISTORY.read_text().splitlines()
    except Exception:
        return []
    for ln in reversed(lines):
        try:
            r = _j.loads(ln)
        except Exception:
            continue
        if r["prompt"] in seen:
            continue
        seen.add(r["prompt"]); res.append(r)
        if len(res) >= limit:
            break
    return res

try:
    from server import PromptServer
    from aiohttp import web

    @PromptServer.instance.routes.get("/phi_h3/history")
    async def _phi_history(request):
        return web.json_response(_history())

    @PromptServer.instance.routes.post("/phi_h3/history/delete")
    async def _phi_history_delete(request):
        import json as _j
        body = await request.json(); target = body.get("prompt")
        try:
            lines = HISTORY.read_text().splitlines()
        except Exception:
            lines = []
        keep = []
        for ln in lines:
            try:
                if _j.loads(ln).get("prompt") == target:
                    continue
            except Exception:
                pass
            keep.append(ln)
        HISTORY.write_text("".join(l + "\n" for l in keep))
        return web.json_response({"removed": len(lines) - len(keep)})
except Exception as _e:
    print("[h3mlx] history route not registered:", _e)
