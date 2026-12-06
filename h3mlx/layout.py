"""Open, self-contained reimplementation of the MiniMax-H3-Image packed-sequence layout, 3-axis RoPE,
noise draw, patchify/unpatchify and the flow-match sigma schedule. No diffusers DiT import is needed, so
any prompt / size works without a one-time BUILD step. Each function is a verbatim port of the diffusers
reference and is covered by a bit-exact self-test in tests/test_layout.py."""
import numpy as np

ROPE_SPATIAL_SCALE = 32
TAG_IMAGE, TAG_TEXT = 0, 1
# MiniMax-H3-Image sampling schedule (modular_model_index.json "sample_sigmas"); 6 model evals.
SAMPLE_SIGMAS = (1.0, 0.9675236940383911, 0.8875485062599182, 0.75,
                 0.5327739119529724, 0.23200887441635132, 0.0)


def sigmas():
    """float32 sigma grid used by the Euler 'velocity' step: x_{t+1} = x_t + (s[i]-s[i+1]) * v."""
    return np.array(SAMPLE_SIGMAS, dtype=np.float32)


def _spatial_grid(dim, patch, sqrt_area):
    ratio = dim / sqrt_area
    left = (1.0 - ratio) / 2.0
    # np.linspace endpoint=False == start + arange*(stop-start)/num; reproduce the float64 grid exactly.
    return (np.linspace(left, left + ratio, dim // patch, endpoint=False) * ROPE_SPATIAL_SCALE).astype(np.float64)


def _frame_grid(h, w, ph, pw):
    sqrt_area = np.sqrt(h * w)
    hg, wg = _spatial_grid(h, ph, sqrt_area), _spatial_grid(w, pw, sqrt_area)
    gh, gw = np.meshgrid(hg, wg, indexing="ij")
    return np.stack([gh.reshape(-1), gw.reshape(-1)], axis=-1)  # (rows, 2)


def packed_sequence(n_text, latent_h, latent_w, patch):
    """position_ids (seq,3) f64, token_tags (seq,) int, text_indices, image_indices. text2image only."""
    _, ph, pw = patch
    n_target = (latent_h // ph) * (latent_w // pw)
    seq = n_text + n_target
    pos = np.zeros((seq, 3), dtype=np.float64)
    pos[:n_text, 0] = np.arange(n_text, dtype=np.float64)
    pos[n_text:, 0] = float(n_text)
    pos[n_text:, 1:] = _frame_grid(latent_h, latent_w, ph, pw)
    tags = np.empty(seq, dtype=np.int64)
    tags[:n_text] = TAG_TEXT
    tags[n_text:] = TAG_IMAGE
    return pos, tags, np.arange(n_text), np.arange(n_text, seq)


def rope(position_ids, rope_freq_dim=16, rope_theta=10000.0):
    """3-axis RoPE cos/sin, float32 -> (seq, 2*3*rope_freq_dim). Verbatim MiniMaxH3ImageRotaryPosEmbed."""
    inv = 1.0 / (rope_theta ** (np.arange(0, 2 * rope_freq_dim, 2, dtype=np.float32) / (2 * rope_freq_dim)))
    p = position_ids.astype(np.float32)
    freqs = p[:, :, None] * inv[None, None, :]            # (seq,3,fd)
    freqs = np.concatenate([freqs[:, 0], freqs[:, 1], freqs[:, 2]], axis=-1)  # (seq,3fd)
    freqs = np.concatenate([freqs, freqs], axis=-1)       # (seq,6fd)
    return np.cos(freqs).astype(np.float32), np.sin(freqs).astype(np.float32)


def draw_noise(shape, seed):
    import torch
    return torch.randn(shape, generator=torch.Generator("cpu").manual_seed(seed), dtype=torch.float32)


def patchify(noise, patch):
    import torch
    b, c, t, h, w = noise.shape
    pt, ph, pw = patch
    x = noise.reshape(b, c, t // pt, pt, h // ph, ph, w // pw, pw).permute(0, 2, 4, 6, 1, 3, 5, 7)
    return x.reshape(-1, c * pt * ph * pw)


def unpatchify(rows, shape, patch):
    b, c, t, h, w = shape
    pt, ph, pw = patch
    x = rows.reshape(b, t // pt, h // ph, w // pw, c, pt, ph, pw)
    return x.permute(0, 4, 1, 5, 2, 6, 3, 7).reshape(b, c, t, h, w)
