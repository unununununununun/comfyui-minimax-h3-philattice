"""MiniMax-H3 MLX image pipeline (open orchestration). Proprietary unpack/quantizer stays in the
compiled _decoder binary; this file only wires it to the open GEMM, the layout/RoPE math and the
vendored VAE/text-encoder helpers in engine.py. No unpack/quantizer algorithm source lives here."""
import os, threading, time
from pathlib import Path
import numpy as np, mlx.core as mx, torch

from . import layout as L
from . import kernels_open as K
from . import _decoder as D
from . import engine as E

from .hub import default_models_dir
MODELS = default_models_dir()
STATICS = Path(os.environ.get("H3_STATICS", str(MODELS / "comfy_models/model_statics.npz")))
PACK = Path(os.environ.get("H3_PACK", str(MODELS / "pack")))
# Optional low-bit DiT pack selector (default unchanged = the shipped 4+3 7.5 bpw pack/):
#   PHI_PACK=pack_6b (4+2, 6.5 bpw) or pack_5b (4+1, 5.5 bpw); a name under H3_MODELS_DIR or an absolute path.
#   Applies when generate() is called without an explicit pack= argument.
PHI_PACK = os.environ.get("PHI_PACK", "").strip()
BITS = 3     # stream-2 width of the active pack (read from its codebooks.pt)
DEC = D      # shipped decoder; the low-bit build (_decoder_lb) is loaded only for 2-/1-bit packs
SCALES = Path(os.environ.get("H3_SCALES", str(MODELS / "pack_w8scales")))
SCALES0 = SCALES   # scales of the shipped pack (restored when switching back from a low-bit pack)
GROUP = 64
KEY = {"attn.to_q": "q", "attn.to_k": "k", "attn.to_v": "v", "attn.to_out.0": "o",
       "ff.net.0.proj": "up", "ff.net.2": "down"}
Q8_TG = 224


def _mxb(a):            # uint16 bf16 bits -> mx bf16
    return mx.array(a).view(mx.bfloat16)


def _geom(shape):
    total = int(np.prod(shape)); ng = -(-total // GROUP)
    return total, ng, ng * GROUP


def unpack_bf16(p4, p3, s4, s3, cb1, cb2, shape, cashback=True):
    total, ng, padded = _geom(shape)
    kw = {} if DEC is D else {"bits": BITS}
    o = DEC.unpack_bf16(p4.reshape(-1)[:padded // 2], p3.reshape(-1)[:padded * BITS // 8],
                      s4.reshape(-1)[:ng].astype(mx.float32), s3.reshape(-1)[:ng].astype(mx.float32),
                      cb1, cb2, mx.array([total], dtype=mx.int64), mx.array([0], dtype=mx.int64),
                      total, padded, cashback, **kw)
    return o.reshape(shape).view(mx.bfloat16)


def unpack_q8(p4, p3, s4, s3, cb1, cb2, ws, shape, cashback=True):
    n, k = shape; total = n * k
    kw = {} if DEC is D else {"bits": BITS}
    return DEC.unpack_q8(p4.reshape(-1)[:total // 2].view(mx.uint32), p3.reshape(-1)[:total * BITS // 8],
                       s4.reshape(-1)[:total // 64].astype(mx.float32), s3.reshape(-1)[:total // 64].astype(mx.float32),
                       cb1, cb2, ws.astype(mx.float32), mx.array([k], dtype=mx.int32), mx.array([0], dtype=mx.int32),
                       n, k, Q8_TG, cashback, **kw)


def load_cb():
    global BITS, DEC
    cbs = torch.load(PACK / "codebooks.pt", map_location="cpu", weights_only=True)
    BITS = int(cbs.get("stream2_bits", 3))
    if BITS == 3:
        DEC = D
    else:
        from . import _decoder_lb as DL   # separate module + metallib; never replaces the shipped decoder
        DEC = DL
    def pad(t, n):
        t = t.reshape(-1).astype(np.float32)
        return (np.concatenate([t, np.full(n - t.size, np.nan, np.float32)]) if t.size < n else t)[:n].copy()
    return mx.array(pad(cbs["stream1_codebook"].float().numpy(), 16)), mx.array(pad(cbs["stream2_codebook"].float().numpy(), 8)), cbs


def load_statics():
    z = np.load(STATICS); S = {}
    for k in ("H", "HEADS", "DIM", "FFN", "n_layers", "n_ref", "in_ch"): S[k] = int(z[k])
    for k in ("eps", "eps_qk", "fn_eps"): S[k] = float(z[k])
    S["patch"] = tuple(int(x) for x in z["patch"])
    for k in ("norm_out_w", "norm_out_baked", "ce_w", "fn_w"): S[k] = _mxb(z[k])
    S["ce_b"] = _mxb(z["ce_b"]) if "ce_b" in z else None
    S["proj_in"] = mx.array(z["proj_in"]); S["proj_in_b"] = mx.array(z["proj_in_b"]) if "proj_in_b" in z else None
    S["heads"] = mx.array(z["heads"]); S["heads_b"] = mx.array(z["heads_b"]) if "heads_b" in z else None
    return S


def _lin_streams(p, cb1, cb2, cashback=True):
    """refiner/norm payload -> bf16 weights dict (unpacked via the binary decoder)."""
    w = {}
    for lin, nm in KEY.items():
        st = p["streams"][lin]
        w[nm] = unpack_bf16(mx.array(st["s1"]["packed_indices"].numpy()), mx.array(st["s2"]["packed_indices"].numpy()),
                            mx.array(st["s1"]["scales"].numpy()), mx.array(st["s2"]["scales"].numpy()),
                            cb1, cb2, tuple(st["s1"]["shape"]), cashback)
    for src, dst in (("norm1.weight", "n1"), ("norm2.weight", "n2"),
                     ("attn.norm_q.weight", "nq"), ("attn.norm_k.weight", "nk")):
        w[dst] = mx.array(p["bf16"][src].to(torch.bfloat16).cpu().contiguous().view(torch.uint16).numpy()).view(mx.bfloat16)
    return w


class _PF:
    """Prefetch a DiT block on a worker thread (torch.load + host->mx, no GPU), fused-unpack on the main thread."""
    def __init__(self, cb1, cb2, mode="int8", cashback=True):
        self.cb1, self.cb2, self.mode, self.cashback = cb1, cb2, mode, cashback
        self.th = self.path = self.res = None

    def _host(self, path):
        p = torch.load(path, map_location="cpu", weights_only=True)
        sc = np.load(SCALES / (Path(path).stem + ".npz"))
        lin = {}
        for lk, nm in KEY.items():
            st = p["streams"][lk]
            lin[nm] = (mx.array(st["s1"]["packed_indices"].numpy()), mx.array(st["s2"]["packed_indices"].numpy()),
                       mx.array(st["s1"]["scales"].numpy()), mx.array(st["s2"]["scales"].numpy()),
                       mx.array(sc[nm]), tuple(st["s1"]["shape"]))
        u16 = lambda t: mx.array(t.to(torch.bfloat16).cpu().contiguous().view(torch.uint16).numpy())
        small = {dst: u16(p["bf16"][s]) for s, dst in (("norm1.weight", "n1"), ("norm2.weight", "n2"),
                                                       ("attn.norm_q.weight", "nq"), ("attn.norm_k.weight", "nk"))}
        return lin, small, u16(p["adaln_baked"])

    resident = {}   # packed host copies kept across steps/runs when RAM allows (see _resident_ok)
    _pool = None

    def start(self, pt):
        """Queue a background read of one block file (up to PHI_PREFETCH_DEPTH reads run in parallel)."""
        pt = Path(pt)
        if pt in self.resident:
            return
        if not hasattr(self, "fut"):
            self.fut = {}
        if pt in self.fut:
            return
        if _PF._pool is None:
            from concurrent.futures import ThreadPoolExecutor
            _PF._pool = ThreadPoolExecutor(int(os.environ.get("PHI_PREFETCH_DEPTH", "2")))
        self.fut[pt] = _PF._pool.submit(self._host, pt)

    def get(self, pt):
        pt = Path(pt)
        fut = getattr(self, "fut", {})
        if pt in self.resident:
            res = self.resident[pt]
        elif pt in fut:
            res = fut.pop(pt).result()
        else:
            res = self._host(pt)
        if (RESIDENT or _block_index(pt) in _PIN) and pt not in self.resident:
            self.resident[pt] = res
        lin, small, baked = res
        w = {k: v.view(mx.bfloat16) for k, v in small.items()}
        for nm, (p4, p3, s4, s3, ws, shape) in lin.items():
            if self.mode == "int8":
                w[nm] = (unpack_q8(p4, p3, s4, s3, self.cb1, self.cb2, ws, shape, self.cashback), ws)
            else:
                w[nm] = unpack_bf16(p4, p3, s4, s3, self.cb1, self.cb2, shape, self.cashback)
        return w, baked.view(mx.bfloat16)


def _avail_gb():
    """Free + inactive + purgeable memory (GB) from vm_stat; 0 if unknown."""
    try:
        import subprocess, re
        out = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=2).stdout
        page = int(re.search(r"page size of (\d+)", out).group(1))
        pages = sum(int(re.search(rf"{k}:\s+(\d+)", out).group(1)) for k in ("Pages free", "Pages inactive", "Pages purgeable"))
        return pages * page / 1e9
    except Exception:
        return 0.0


def _resident_ok():
    """PHI_RESIDENT=1 forces, 0 disables, auto (default): keep the packed DiT blocks in RAM between
    steps only when >= PHI_RESIDENT_GB (default 40) GB are available (pack ~19 GB + headroom)."""
    mode = os.environ.get("PHI_RESIDENT", "auto")
    if mode in ("0", "1"):
        return mode == "1"
    return _avail_gb() >= float(os.environ.get("PHI_RESIDENT_GB", "40"))


RESIDENT = False

# ---- partial residency ("block pinning") --------------------------------------------------------------------
# Every DiT step streams all packed blocks (~18 GB for Standard) from the SSD. On a 16 GB Mac that read takes ~3.1 s
# per step and, below ~900 px, is longer than the GPU work, so the step time is set by the SSD. Keeping a few evenly
# spaced packed blocks in RAM between steps and runs removes that share of the reads. Output is unchanged (the same
# packed bytes are used). The number of pinned blocks is chosen from the memory that is really free, with a safety
# margin, a hard cap, and a watchdog that releases everything if swap starts to grow during a run.
_PIN = set()                       # block indices (of the current PACK) that are kept resident
PIN_RESERVE_GB = float(os.environ.get("PHI_PIN_RESERVE_GB", "2.0"))        # always left free for the rest of the system
PIN_SWAP_FACTOR = float(os.environ.get("PHI_PIN_SWAP_FACTOR", "0.15"))    # GB of budget given up per GB of swap in use
PIN_MAX = int(os.environ.get("PHI_PIN_MAX", "14"))                         # hard cap for auto (about 5 GB)
PIN_MAX_TOKENS = int(os.environ.get("PHI_PIN_MAX_TOKENS", "1400"))         # auto: no pinning for bigger canvases (GPU-bound)
PIN_SWAP_MAX_GB = float(os.environ.get("PHI_PIN_SWAP_MAX_GB", "4.0"))      # auto: no pinning (and release) while swap in use is this high
PIN_SWAP_GUARD_GB = float(os.environ.get("PHI_PIN_SWAP_GUARD_GB", "1.5"))  # release if swap grows by this much in a run


def _block_index(pt):
    try:
        stem = Path(pt).stem
        return int(stem.split("_")[1]) if stem.startswith("block_") else -1
    except Exception:
        return -1


def _swap_used_gb():
    """Swap currently in use (GB) from `sysctl vm.swapusage`; 0 if unknown."""
    try:
        import subprocess, re
        out = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True, timeout=2).stdout
        return float(re.search(r"used = ([0-9.]+)M", out).group(1)) / 1024.0
    except Exception:
        return 0.0


def _pin_order(nb):
    """Block indices ordered so that every prefix is spread evenly over the stack (bit-reversal order), so growing or
    shrinking the pin count only adds or drops blocks and never reshuffles the ones already resident."""
    bits = max(1, (nb - 1).bit_length())
    rev = lambda i: int(format(i, f"0{bits}b")[::-1], 2)
    return sorted(range(nb), key=lambda i: (rev(i), i))


def _res_gb(pack_dir, idxs):
    tot = 0
    for i in idxs:
        for f in (Path(pack_dir) / f"block_{i:03d}.pt", Path(str(SCALES)) / f"block_{i:03d}.npz"):
            try: tot += f.stat().st_size
            except OSError: pass
    return tot / 1e9


def release_pinned(reason="", log=None):
    """Drop every resident packed block (pinned or not) and hand the memory back."""
    n = len(_PF.resident)
    _PF.resident.clear(); _PIN.clear()
    try: mx.clear_cache()
    except Exception: pass
    if n and log is not None:
        log(f"pin: released {n} resident blocks{(' (' + reason + ')') if reason else ''}")
    return n


PIN_IDLE_S = float(os.environ.get("PHI_PIN_IDLE_S", "300"))   # pinned blocks are released after this many idle seconds
_pin_timer = None


def _disarm_pin_timer():
    global _pin_timer
    if _pin_timer is not None:
        _pin_timer.cancel(); _pin_timer = None


def _arm_pin_timer():
    """Release pinned blocks if no run starts within PIN_IDLE_S, so an idle ComfyUI does not hold ~5 GB."""
    global _pin_timer
    _disarm_pin_timer()
    if PIN_IDLE_S <= 0 or not _PIN:
        return
    _pin_timer = threading.Timer(PIN_IDLE_S, lambda: release_pinned(f"idle {PIN_IDLE_S:.0f} s", lambda m: print("[h3mlx]", m, flush=True)))
    _pin_timer.daemon = True
    _pin_timer.start()


def plan_pins(pin_blocks, nb, n_tokens, log=lambda *_: None):
    """pin_blocks: 'auto' | 'off' | int. Returns the set of block indices to keep resident for this run."""
    env = os.environ.get("PHI_PIN_BLOCKS", "").strip()
    if env: pin_blocks = env                      # developer override
    mode = str(pin_blocks).strip().lower()
    if RESIDENT or mode in ("off", "0", "none", ""):
        return set(), {"mode": "off" if not RESIDENT else "full-resident"}
    order = _pin_order(nb)
    cur = {i for i in _PIN if (PACK / f"block_{i:03d}.pt") in _PF.resident}
    own_gb = _res_gb(PACK, cur)
    avail, swap = _avail_gb(), _swap_used_gb()
    blk_gb = _res_gb(PACK, [0, nb // 2, nb - 1]) / 3 or 0.35
    budget = avail + own_gb - PIN_RESERVE_GB - PIN_SWAP_FACTOR * swap          # own pinned blocks count as available
    n_mem = max(0, min(PIN_MAX, int(budget / blk_gb)))
    info = {"mode": mode, "avail_gb": round(avail, 2), "own_gb": round(own_gb, 2), "swap_gb": round(swap, 2),
            "budget_gb": round(budget, 2), "block_gb": round(blk_gb, 3), "n_mem": n_mem}
    if mode == "auto":
        n = n_mem
        if swap >= PIN_SWAP_MAX_GB: n = 0          # system already swapping heavily: give the memory back
        elif n_tokens > PIN_MAX_TOKENS: n = 0       # large canvas: GPU-bound, pinning cannot help
        elif n < 2: n = 0
        elif abs(n - len(cur)) <= 1 and cur: n = len(cur)   # hysteresis: do not churn for +-1 block
    else:
        try: n = max(0, min(nb, int(mode)))
        except ValueError: raise ValueError(f"pin_blocks must be auto, off or an integer (got {pin_blocks!r})")
        if n > n_mem: log(f"pin: WARNING {n} blocks requested, memory suggests at most {n_mem}; swapping is possible")
    info["n"] = n
    return set(order[:n]), info
# 'msl' kernels (node widget kernels=msl, or PHI_ADALN_SEL=1): pick adaLN modulation per token type instead of a
# per-token gather. Bit-identical output; set per run by nodes.py.
ADALN_SEL = os.environ.get("PHI_ADALN_SEL", "0") == "1"


def refiner(enc_bits, S, cb1, cb2, cashback=True):
    text = _mxb(enc_bits) @ S["ce_w"].T
    if S["ce_b"] is not None: text = text + S["ce_b"]
    for i in range(S["n_ref"]):
        p = torch.load(PACK / f"refiner_{i:03d}.pt", map_location="cpu", weights_only=True)
        w = _lin_streams(p, cb1, cb2, cashback)
        text = K.dit_block(text, w, None, None, None, S["eps"], S["eps_qk"], S["HEADS"], S["DIM"]); mx.eval(text)
    return K.rms_norm(text, S["fn_w"], S["fn_eps"])


def generate(prompt, seed=77, hw=64, mode="int8", cashback=True, pack=None, qkv_shared=True,
             decode=True, log=lambda *_: None, hh=None, pin_blocks="auto"):
    """hw = latent width (px/16); hh = latent height (px/16), defaults to hw (square canvas)."""
    hh = hw if hh is None else hh
    t0 = time.perf_counter()
    dev = torch.device("mps")
    global PACK, SCALES, RESIDENT
    _disarm_pin_timer()
    RESIDENT = _resident_ok()
    if not pack and PHI_PACK:
        pack = PHI_PACK if os.path.isabs(PHI_PACK) else str(MODELS / PHI_PACK)
    if pack:
        PACK = Path(pack); SCALES = Path(str(pack) + "_w8scales") if not (Path(pack).name == "pack") else SCALES0
    # residency bookkeeping: never keep blocks of another pack (no double residency), then apply the pin plan
    for _k in [k for k in _PF.resident if Path(k).parent != PACK]:
        del _PF.resident[_k]
    pins, pin_info = set(), {}
    os.environ["QKV_SHARED"] = "1" if qkv_shared else "0"
    R = {}
    def vae_job(): R["vae"] = E.load_vae(MODELS / "base", "mps")
    vt = threading.Thread(target=vae_job, daemon=True)
    S = load_statics(); K._HEADS = S["HEADS"]
    cb1, cb2, _ = load_cb()
    from transformers import Qwen2TokenizerFast
    tok = Qwen2TokenizerFast.from_pretrained(str(MODELS / "base/tokenizer"))
    enc, _ = E.encode_prompt(MODELS / "base", tok, prompt, 256, dev, None,
                             te_pack=str(MODELS / "pack_te"), cache_dir=str(MODELS / "enc_cache"))
    n_text = int(enc.shape[1]); log(f"text stage {time.perf_counter()-t0:.2f}s")
    enc_bits = enc.to(torch.bfloat16).cpu().contiguous().view(torch.uint16).numpy()
    text = refiner(enc_bits, S, cb1, cb2, cashback); mx.eval(text); del enc; torch.mps.empty_cache()
    pos, tags, ti, ii = L.packed_sequence(n_text, hh, hw, S["patch"])
    cosn, sinn = L.rope(pos); cos = mx.array(cosn).astype(mx.bfloat16); sin = mx.array(sinn).astype(mx.bfloat16)
    tags_mx = mx.array(tags.astype(np.int32))
    isimg = mx.array((tags == L.TAG_IMAGE)[:, None])   # 'msl' kernels: per-token type mask
    # the 'msl' block exists only for the fused int8 path (same conditions as kernels_open.dit_block's fused branch)
    fused_ok = mode == "int8" and qkv_shared and os.environ.get("PHI_FUSED", "1") == "1"
    shape = (1, S["in_ch"], 1, hh, hw)
    noise = L.draw_noise(shape, seed); latents = L.patchify(noise, S["patch"])[None]
    sig = torch.from_numpy(L.sigmas()); H = S["H"]
    vae_mode = os.environ.get("PHI_VAE_LOAD", "cpu")   # cpu: host-load during last DiT steps; after; parallel
    vae_parallel, vae_cpu = vae_mode == "parallel", vae_mode == "cpu"
    if vae_cpu:
        def _vae_cpu():
            v = E.load_vae(MODELS / "base", "cpu")
            v.encoder = None   # decode only: skip moving the encoder weights to the GPU
            if hasattr(v, "quant_conv"): v.quant_conv = None
            R["vae"] = v
        vt = threading.Thread(target=_vae_cpu, daemon=True)
    if decode and vae_parallel: vt.start()
    log(f"pre-DiT {time.perf_counter()-t0:.2f}s (since start {time.perf_counter()-t0:.2f}s)")
    nb = S["n_layers"]
    pins, pin_info = plan_pins(pin_blocks, nb, len(tags), log)
    for _k in [k for k in _PF.resident if _block_index(k) not in pins and not RESIDENT]:
        del _PF.resident[_k]                       # dropped pins (smaller N, off) are released here
    _PIN.clear(); _PIN.update(pins)
    if pins or pin_info.get("mode") not in (None, "off", "full-resident"):
        log(f"pin: {len(pins)}/{nb} blocks resident ({_res_gb(PACK, pins):.1f} GB); " +
            ", ".join(f"{k}={v}" for k, v in pin_info.items() if k != "n"))
    swap0 = _swap_used_gb()
    pf = _PF(cb1, cb2, mode, cashback); tdit = time.perf_counter()
    # Experimental: PHI_STEPS="0,2,4,5" runs a subset of the 6 distilled steps (default: all six).
    sidx = [int(s) for s in os.environ.get("PHI_STEPS", ",".join(map(str, range(len(sig) - 1)))).split(",")]
    for k, step in enumerate(sidx):
        ts = time.perf_counter()
        s_next = sig[sidx[k + 1]] if k + 1 < len(sidx) else sig[-1]
        image = mx.array(latents.numpy()).astype(mx.float32) @ S["proj_in"].T
        if S["proj_in_b"] is not None: image = image + S["proj_in_b"]
        h = mx.concatenate([text, image.astype(mx.bfloat16)], axis=1)
        depth = int(os.environ.get("PHI_PREFETCH_DEPTH", "2")); nsteps = len(sidx)
        for j in range(depth): pf.start(PACK / f"block_{j:03d}.pt")
        if decode and vae_cpu and k == max(nsteps - 2, 0): vt.start()   # VAE weights -> host RAM during the DiT
        for i in range(nb):
            w, baked = pf.get(PACK / f"block_{i:03d}.pt")
            for j in range(1, depth + 1):   # read ahead, wrapping into the next step's first blocks
                if i + j < nb: pf.start(PACK / f"block_{i+j:03d}.pt")
                elif k + 1 < nsteps: pf.start(PACK / f"block_{i+j-nb:03d}.pt")
            if ADALN_SEL and fused_ok:
                tb = baked[step].reshape(6, 3, H)
                h = K.dit_block(h, w, ("sel", [tb[j] for j in range(6)], isimg), cos, sin, S["eps"], S["eps_qk"], S["HEADS"], S["DIM"])
            else:
                m = baked[step].reshape(6, 3, H)[:, tags_mx, :]
                h = K.dit_block(h, w, [m[j] for j in range(6)], cos, sin, S["eps"], S["eps_qk"], S["HEADS"], S["DIM"])
            mx.async_eval(h)
        normed = K.rms_norm(h, S["norm_out_w"], S["eps"]).astype(mx.float32)
        bn = S["norm_out_baked"][step].astype(mx.float32)
        normed = normed * (1.0 + bn[H:]) + bn[:H]
        pred = normed @ S["heads"][step].T
        if S["heads_b"] is not None: pred = pred + S["heads_b"][step]
        pred = pred[:, mx.array(ii.astype(np.int32))]; mx.eval(pred)
        v = torch.from_numpy(np.array(pred.astype(mx.float32), copy=True))
        latents = (latents.float() + (sig[step] - s_next) * v).to(latents.dtype)
        log(f"step {step}: {time.perf_counter()-ts:.2f}s")
        if _PIN and str(pin_blocks).strip().lower() == "auto" and _swap_used_gb() - swap0 > PIN_SWAP_GUARD_GB:
            release_pinned(f"swap grew by {_swap_used_gb() - swap0:.1f} GB during the run", log)
    dit_s = time.perf_counter() - tdit
    il = L.unpatchify(latents.reshape(-1, latents.shape[-1]), shape, S["patch"])
    out = {"latents": il, "dit_s": dit_s, "n_text": n_text}
    if decode:
        del pf, text; mx.clear_cache()
        tdec = time.perf_counter()
        if vae_parallel: vt.join()
        elif vae_cpu:
            vt.join(); R["vae"] = R["vae"].to(dev)
        else: vae_job()
        vae = R["vae"]; tload = time.perf_counter() - tdec
        try: vae.enable_tiling()
        except Exception: pass
        with torch.no_grad():
            lat = il[:, :, 0].to(dev)
            lm = getattr(vae.config, "latents_mean", None)
            if lm is not None:
                lat = lat.float() * torch.tensor(vae.config.latents_std, device=dev).view(1, -1, 1, 1) \
                      + torch.tensor(lm, device=dev).view(1, -1, 1, 1)
            px = vae.decode(lat.to(vae.dtype), return_dict=False)[0]
        px = (px.float() * torch.tensor(E.PIXEL_STD, device=dev).view(1, -1, 1, 1)
              + torch.tensor(E.PIXEL_MEAN, device=dev).view(1, -1, 1, 1)).clamp(0, 1)[0]
        out["image"] = px.permute(1, 2, 0).cpu().numpy()  # (H,W,3) float [0,1]
        vae_dtype = str(vae.dtype).replace("torch.", "")
        del vae, px, lat; R.clear(); torch.mps.empty_cache()
        out["decode_s"] = time.perf_counter() - tdec
        log(f"VAE: load {tload:.2f}s, decode {out['decode_s'] - tload:.2f}s ({vae_dtype})")
    out["total_s"] = time.perf_counter() - t0
    _arm_pin_timer()
    return out
