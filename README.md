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
`weights` (**Standard / Light / Compact**), `qkv_shared`, `batch_count` (1–8, consecutive seeds). Output: `IMAGE`.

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
