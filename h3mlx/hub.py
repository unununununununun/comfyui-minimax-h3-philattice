"""Model-file management for the Philattice MiniMax-H3 node (open source).

Files are fetched from Hugging Face on first use and never overwrite anything that already exists locally:
a models directory that already contains `pack/`, `pack_te/`, `base/` ... (the layout used before this file
existed) keeps working untouched. Set H3_AUTODOWNLOAD=0 to turn downloading off.

Hugging Face layout of the weights repo  ->  local layout expected by the pipeline (symlinks, no copies)
    standard/*.pt                         ->  <models>/pack/            (+ standard/w8scales -> pack_w8scales/)
    light/*.pt                            ->  <models>/pack_6b/         (+ light/w8scales    -> pack_6b_w8scales/)
    compact/*.pt                          ->  <models>/pack_5b/         (+ compact/w8scales  -> pack_5b_w8scales/)
    text_encoder/*                        ->  <models>/pack_te/
    shared/model_statics.npz              ->  <models>/comfy_models/model_statics.npz
and from the original MiniMaxAI repo (unmodified): tokenizer/ and vae_diffusers/  ->  <models>/base/
"""
import os
from pathlib import Path

# Weights repo (override with the H3_WEIGHTS_REPO environment variable, e.g. to use a mirror or a fork).
WEIGHTS_REPO = os.environ.get("H3_WEIGHTS_REPO", "ununununununununununununununununununun/MiniMax-H3-Image-Philattice")
BASE_REPO = "MiniMaxAI/MiniMax-H3-Image"
BASE_REVISION = "8ced60068623def5b74b4d10558117cb61d6482d"      # the revision the packs were made from

# local pack dir name -> folder in the weights repo
HF_FOLDER = {"pack": "standard", "pack_6b": "light", "pack_5b": "compact"}
APPROX_GIB = {"pack": 17.6, "pack_6b": 15.2, "pack_5b": 12.9}


def default_models_dir():
    """H3_MODELS_DIR if set; else the legacy ~/phi-h3 when it already holds a pack; else ~/.cache/philattice-h3."""
    env = os.environ.get("H3_MODELS_DIR", "").strip()
    if env:
        return Path(env).expanduser()
    legacy = Path.home() / "phi-h3"
    if (legacy / "pack").is_dir():
        return legacy
    return Path.home() / ".cache" / "philattice-h3"


def autodownload_enabled():
    return os.environ.get("H3_AUTODOWNLOAD", "1").strip().lower() not in ("0", "false", "no", "off")


def _log(msg):
    print("[h3mlx]", msg, flush=True)


def _snapshot(repo, patterns, local_dir, revision=None):
    try:
        from huggingface_hub import snapshot_download
    except ImportError as e:   # pragma: no cover
        raise RuntimeError("Philattice H3: `pip install huggingface_hub` is needed to download the model files "
                           "(or place them manually, see README).") from e
    Path(local_dir).mkdir(parents=True, exist_ok=True)
    return snapshot_download(repo_id=repo, revision=revision, allow_patterns=patterns, local_dir=str(local_dir))


def _link(target, link):
    """symlink `link` -> `target` unless `link` already exists (a real local install always wins)."""
    link = Path(link)
    if link.exists() or link.is_symlink():
        return False
    link.parent.mkdir(parents=True, exist_ok=True)
    os.symlink(os.path.abspath(target), link)
    return True


def ensure_runtime(models):
    """Text-encoder pack, statics, tokenizer and VAE. Downloads only what is missing."""
    models = Path(models)
    hf = models / "_hf"
    if not (models / "pack_te" / "manifest.json").exists():
        if not autodownload_enabled():
            raise FileNotFoundError(f"Philattice H3: {models / 'pack_te'} is missing (H3_AUTODOWNLOAD=0).")
        _log(f"downloading the text-encoder pack (~22.7 GiB) from {WEIGHTS_REPO} into {hf} ...")
        _snapshot(WEIGHTS_REPO, ["text_encoder/*"], hf)
        _link(hf / "text_encoder", models / "pack_te")
    statics = models / "comfy_models" / "model_statics.npz"
    if not statics.exists() and not os.environ.get("H3_STATICS"):
        if not autodownload_enabled():
            raise FileNotFoundError(f"Philattice H3: {statics} is missing (H3_AUTODOWNLOAD=0).")
        _snapshot(WEIGHTS_REPO, ["shared/*"], hf)
        _link(hf / "shared" / "model_statics.npz", statics)
    base = models / "base"
    need = [base / "tokenizer" / "tokenizer.json", base / "vae_diffusers" / "diffusion_pytorch_model.safetensors"]
    if not all(p.exists() for p in need):
        if not autodownload_enabled():
            raise FileNotFoundError(f"Philattice H3: tokenizer/VAE missing under {base} (H3_AUTODOWNLOAD=0).")
        _log(f"downloading tokenizer + VAE (~2.3 GiB) from {BASE_REPO}@{BASE_REVISION[:8]} into {base} ...")
        _snapshot(BASE_REPO, ["tokenizer/*", "vae_diffusers/*"], base, revision=BASE_REVISION)


def ensure_variant(models, name):
    """DiT pack `name` ('pack' | 'pack_6b' | 'pack_5b') and its int8 scales. Returns True if it is present."""
    models = Path(models)
    folder = HF_FOLDER.get(name)
    d, sc = models / name, models / f"{name}_w8scales"
    present = (d / "block_000.pt").exists() and (d / "codebooks.pt").exists() and (sc / "block_000.npz").exists()
    if present or folder is None or not autodownload_enabled():
        return present
    hf = models / "_hf"
    _log(f"downloading '{folder}' weights (~{APPROX_GIB[name]} GiB) from {WEIGHTS_REPO} into {hf} ...")
    _snapshot(WEIGHTS_REPO, [f"{folder}/*"], hf)
    _link(hf / folder, d)
    _link(hf / folder / "w8scales", sc)
    return (d / "block_000.pt").exists() and (sc / "block_000.npz").exists()
