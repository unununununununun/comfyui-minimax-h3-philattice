# Philattice · MiniMax-H3 (MLX) for ComfyUI

<p align="center"><img src="assets/philattice_logo.png" width="340" alt="Philattice"></p>

**Powered by MiniMax-H3-Image**

A ComfyUI custom node that runs [MiniMax-H3-Image](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image) (33.1B-parameter DiT, ~20B weights after AdaLN folding) on a **16 GB
Apple-silicon Mac**. The DiT is stored in Philattice's packed format (two additive streams), streamed from disk block by block,
unpacked on the GPU and run in int8 (W8A8) with MLX. A 1024×1024 image takes about 34 s end-to-end on a MacBook Air M5.

> **License and territory.** The weights this node downloads are Model Derivatives of MiniMax-H3-Image and are under the
> [MiniMax-H3-Image Community License Agreement](LICENSE-MINIMAX-H3-IMAGE). **Use in the European Union, the United Kingdom,
> the United States and the Republic of Korea is not permitted.** The Acceptable Use Policy (Exhibit A of that license) applies
> to you, and you may not use the model or its outputs to improve another AI model. Hosted services and annualized revenue
> above USD 1 million need MiniMax's written authorization. You are responsible for what you generate.

![Philattice · Standard / Light / Compact](assets/grid_readme.jpg)

## Requirements — read before installing

The decoder is shipped as a **precompiled binary**, so the environment must match what it was built against:

| | |
|---|---|
| Hardware | Apple silicon (arm64). Developed and measured on M5, 16 GB. |
| macOS | **27.0 or newer** (the binaries are built with a macOS 27.0 deployment target) |
| Python | **3.12 exactly** (`h3decoder_*_ext.cpython-312-darwin.so`) |
| MLX | **`mlx==0.32.5` exactly** |
| Other | `torch`, `diffusers>=0.43.0`, `transformers`, `safetensors`, `huggingface_hub` (tested: torch 2.15, diffusers 0.44.0.dev0, transformers 5.25.0) |
| Disk | about **43 GiB** free for the Standard variant (DiT 17.6 + text encoder 22.7 + VAE 2.3) |

It will not work on Intel Macs, Windows or Linux.

## Install

```bash
cd <ComfyUI>/custom_nodes
git clone https://github.com/unununununununun/comfyui-minimax-h3-philattice
cd comfyui-minimax-h3-philattice
pip install -r requirements.txt        # in the same Python 3.12 environment as ComfyUI
```

Restart ComfyUI. The node is **Philattice · MiniMax-H3 Sampler (MLX)** (category *Philattice*), and a ready workflow is in `workflows/`.

On the first run the node downloads what it needs and links it into the models directory:

| From | What | Size |
|---|---|---|
| [`ununununununununununununununununununun/MiniMax-H3-Image-Philattice`](https://huggingface.co/ununununununununununununununununununun/MiniMax-H3-Image-Philattice) | chosen DiT variant (`standard/`, `light/` or `compact/`) | 17.6 / 15.2 / 12.9 GiB |
| same | text-encoder pack `text_encoder/`, `shared/model_statics.npz` | 22.8 GiB |
| [`MiniMaxAI/MiniMax-H3-Image`](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image) (pinned revision, unmodified) | `tokenizer/`, `vae_diffusers/` | 2.3 GiB |

The default models directory is `~/.cache/philattice-h3` (or an existing `~/phi-h3`). Everything already present locally is
used as is and never overwritten. Settings (environment variables):

| Variable | Meaning |
|---|---|
| `H3_MODELS_DIR` | models directory (default `~/.cache/philattice-h3`) |
| `H3_AUTODOWNLOAD=0` | never download; fail with a clear message if files are missing |
| `H3_WEIGHTS_REPO` | use another Hugging Face repo for the Philattice files (mirror or fork) |
| `PHI_PACK` | select a pack when calling the pipeline from Python (`pack_6b`, `pack_5b`) |

Manual layout (if you prefer to download yourself) under `H3_MODELS_DIR`: `pack/` (= `standard/`, with `w8scales/` as
`pack_w8scales/`), optional `pack_6b/` + `pack_6b_w8scales/` (= `light/`), `pack_5b/` + `pack_5b_w8scales/` (= `compact/`),
`pack_te/` (= `text_encoder/`), `comfy_models/model_statics.npz` (= `shared/`), `base/tokenizer/`, `base/vae_diffusers/`.

## Node inputs

`prompt`, `seed`, `aspect` (presets ≈1 MP or `custom`), `width`, `height` (multiples of 16, 256–2048), `steps` (fixed at 6, H3's distilled
schedule), `mode` (`int8` W8A8 or `bf16`), `cashback` (decode both weight streams, or the primary stream only),
`weights` (**Standard / Light / Compact**), `qkv_shared`, `batch_count` (1–8, consecutive seeds),
`kernels` (`standard` default, or `msl`; see [MSL kernels](#msl-kernels-apple-silicon-int8)). Output: `IMAGE`.

## MSL kernels (Apple Silicon, int8)

**MSL kernels** are an optional, faster kernel set for the DiT, chosen with the node's `kernels` input (`standard` | `msl`).
`standard` is the default and is exactly the code path of the previous release. `msl` makes two changes. First, the adaLN
modulation of each token is selected by token type (image or text) inside the compiled norm and residual kernels, instead of
gathering a full per-token modulation tensor. Second, a fused Metal kernel computes the Hadamard-256 transform, the absmax and
the int8 quantization of the activations in one pass (for the down projection it also fuses SwiGLU), and feeds the int8 GEMM.
Both changes only reorder or fuse existing arithmetic, so `msl` produces **the same image as `standard`, bit for bit**
(checked for all 14 images of the benchmark below).

**How to enable:** set `kernels` to `msl` in the *Philattice · MiniMax-H3 Sampler (MLX)* node. The bundled workflows keep
`standard`. If `kernels=msl` is combined with `mode=bf16`, the node prints a message and runs `standard` for that run.
The MSL block also needs `qkv_shared=True` (the default).

**Speed** (MacBook Air M5, 16 GB, laptop resting on ice, swap below 1 GB, 6 steps, seed 42, int8, Standard pack; `standard` and
`msl` runs interleaved with rest pauses between runs):

| Case | DiT, standard | DiT, msl | DiT faster | Total, standard | Total, msl | Total faster |
|---|---|---|---|---|---|---|
| 1024² teapot (3 + 3 runs) | 25.5 ± 0.4 s | 20.7 ± 1.2 s | 19 % | 27.6 s | 23.0 s | 17 % |
| 2048² teapot (2 + 2 runs) | 95.3 ± 0.2 s | 78.8 ± 0.2 s | 17 % | 102.1 s | 85.6 s | 16 % |
| 1024² portrait (1 + 1 run) | 25.3 s | 20.1 s | 21 % | 27.3 s | 22.1 s | 19 % |
| 1024² product + text (1 + 1 run) | 25.3 s | 19.9 s | 21 % | 27.3 s | 22.0 s | 19 % |

"Total" is the node-reported time of one image. In this benchmark the prompt embedding came from the cache (text stage about
0.1 s), so these totals are lower than the 33.8 s / 107.2 s in the tables below, which were measured with the text-embedding
cache off. Only compare `standard` with `msl` within this table. Scope: 1024² and 2048² on ice; see the resolution note below for 768².

**Resolution matters: `msl` helps only when the GPU is the bottleneck.** Every DiT step streams the whole ~18 GB of packed
weights from the SSD (about 3.1 s per step on the M5 Air, measured with plain file reads). `msl` cuts the GPU compute by
about 15–20 % at every size we tried (512–1280 px, weights already in RAM), but the step time is the larger of "read the
weights" and "compute", so the saving only shows once compute is longer than the read. On this Mac that is roughly
**900–950 px and above** (an estimate from those measurements, not a separate benchmark per size). Below that, `standard`
and `msl` take the same time. Measured in one same-day, interleaved session without ice (laptop on AC, power cap never
engaged, all images bit-identical):

| Size | DiT, standard | DiT, msl | Note |
|---|---|---|---|
| 768² (4 + 3 runs) | 18.72 ± 0.04 s | 18.78 ± 0.03 s | equal; one extra `msl` run (not counted) had three slow steps while the GPU was waiting |
| 1024² (2 + 2 runs, same session) | 26.17 ± 0.13 s | 20.49 ± 0.04 s | `msl` about 28 % faster |

The 17–21 % figures in the iced tables above are for **1024² and 2048² only**; they are not a general number for all sizes.

**Limitations**
- `msl` works only in `mode=int8` on Apple silicon with MLX. It is not implemented for the bf16 path.
- Measured on one machine (M5 Air, 16 GB), one seed and three prompts. Other Macs have not been measured.
- `msl` speeds up the computation; it does not change the weights or the image.

**Heat and power limits on fanless Macs.** Without ice, the MacBook Air hits a platform power cap set by the system
controller after roughly 0.5–2.5 minutes of sustained load. This lowers the GPU clock and slows both `standard` and `msl`.
`msl` stays faster, but by less (about 11 % under a hard cap in our measurements). On ice the cap did not trigger. The cap
seems to follow the temperature of the chassis rather than the die temperature shown by sensors.

**How it was measured**

This fanless MacBook Air hits an SMC power cap under sustained load, which lowers the GPU clock. In earlier runs that were
not interleaved, the speedup looked like 24–25 %, biased because the mode that ran later was already under the cap. So the
benchmark above interleaves `standard` and `msl` runs, with the laptop on ice, where the cap did not trigger. Measured result:
**~17–21 % faster DiT, ~16 % end-to-end at 1024² and 2048², bit-identical output**, int8 only, on one machine.

![DiT time, standard vs msl, interleaved iced benchmark](assets/telemetry/fig4_iced_interleaved_dit_bars.png)

*DiT time, `standard` vs `msl`, in the interleaved iced benchmark (14 runs). `msl` is 17–21 % faster in the DiT at 1024² and 2048².*

![Telemetry timeline of the iced interleaved session](assets/telemetry/fig4_iced_interleaved_timeline.png)

*Telemetry of the same session. The SMC power target (dashed line, bottom panel) stays at 65 for the whole session,
so the power cap did not trigger.*

![SMC power target, iced vs warm sessions](assets/telemetry/fig3_power_target_compare.png)

*SMC platform power target (xPPT) in iced and warm sessions. On ice it stays at 65; without ice, under sustained load,
it drops from 65 to about 20 and then to about 12.*

## Weight variants

| | Standard | Light | Compact |
|---|---|---|---|
| Bits / weight | 7.5 (4+3) | 6.5 (4+2) | 5.5 (4+1) |
| DiT size | 17.55 GiB | 15.22 GiB | 12.89 GiB |
| PSNR / LPIPS vs original bf16 (teacher-forced) | 46.5 dB / 0.0018 | 42.5 dB / 0.0042 | 38.7 dB / 0.0096 |
| 512² / 1024² / 2048² wall time | 26.4 / 33.8 / 107.2 s | 23.9 / 33.4 / 106.4 s | 21.4 / 33.3 / 105.5 s |

Light and Compact save disk. At 1024² and 2048² all three run at nearly the same speed (within 1–2 %); only at 512² is Compact about
19 % faster. Compact is about 8 dB below Standard in fidelity. Details, comparison images and the measurement method:
[model card](https://huggingface.co/ununununununununununununununununununun/MiniMax-H3-Image-Philattice).

## Compared with Anionex/h3-image-mlx

[Anionex/h3-image-mlx](https://github.com/Anionex/h3-image-mlx) is the other way to run this model on a 16 GB Mac, and it is fully open source.
Same M5 Air, prompt, seed and noise (separate sessions): Philattice Standard has a smaller DiT (17.55 vs 19.54 GiB), is on par at 1024²
(33.8 s vs 34.0–34.7 s) and faster at 2048² (107 s vs 117 s). **Anionex is more accurate** (teacher-forced PSNR 49.1 vs 46.5 dB,
LPIPS 0.0009 vs 0.0018) and uses less memory at 1024² (2.6 GB vs 5.7 GB, measured differently). Pick Philattice for the smaller footprint on
disk and speed at large sizes, Anionex for accuracy, memory and open code.

## Content filtering

**This node ships without a built-in content filter.** Before every generation it calls `check(prompt)` from
[`h3mlx/safety.py`](h3mlx/safety.py), which in this release is an empty hook that accepts every prompt. If you
need filtering, implement it there. A minimal example (raise to block the run):

```python
# h3mlx/safety.py
import re

_BLOCKED = re.compile(r"\b(term1|term2|term3)\b", re.I)   # your own list

def check(prompt: str):
    if _BLOCKED.search(prompt):
        raise ValueError("This prompt is blocked by the local content filter.")
```

You can also call a moderation model or service from `check()`; it runs before any model file is loaded or downloaded.
Users and deployers are responsible for the safeguards required by the MiniMax-H3-Image license (section V and the Acceptable
Use Policy in Exhibit A), and for the content they generate and how they use it. Providing this node to third parties
as a product or service carries those obligations with you.

## What is open and what is not

- **Open (MIT, see `LICENSE`):** the ComfyUI node, pipeline orchestration, layout/RoPE/schedule math, the model downloader (`h3mlx/hub.py`),
  the vendored text-encoder/VAE helpers (`h3mlx/engine.py`, MIT, see `THIRD_PARTY_NOTICES`) and the int8 GEMM helpers
  (`h3mlx/kernels_open.py`, derived from the Apache-2.0 `Anionex/h3-image-mlx`).
- **Closed, precompiled binaries (separate terms, see `BINARIES_LICENSE.txt`):** the weight decoder in `h3mlx/_decoder/` and
  `h3mlx/_decoder_lb/` (a nanobind module plus a compiled Metal library each). No decoder source is published.
- **Not published:** the tools that create the packs (encoder/quantizer, scale builders). The packs are distributed as data.
- **Weights:** under the MiniMax-H3-Image Community License, see above.

## Author

Kiryl Zmitrovich — Philattice · [Hugging Face](https://huggingface.co/ununununununununununununununununununun) · [GitHub](https://github.com/unununununununun) · [LinkedIn](https://www.linkedin.com/in/wormfang)

## Notices

[`NOTICE`](NOTICE) · [`LICENSE`](LICENSE) (wrapper code, MIT) · [`LICENSES/Apache-2.0.txt`](LICENSES/Apache-2.0.txt) · [`LICENSE-MINIMAX-H3-IMAGE`](LICENSE-MINIMAX-H3-IMAGE) ·
[`BINARIES_LICENSE.txt`](BINARIES_LICENSE.txt) · [`THIRD_PARTY_NOTICES`](THIRD_PARTY_NOTICES)

Verify that no decoder source ships in a checkout: `scripts/verify_no_source.sh`.
