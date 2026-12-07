"""Open compute kernels for the MiniMax-H3 MLX path. Contains NO proprietary unpack/quantizer source:
the two-stream unpack and the fused Hadamard+int8 quantizer are in the compiled _decoder binary. This
module only holds the W8A8 int8 GEMM (Metal 4 TensorOps; derived from Anionex/h3-image-mlx, Apache-2.0)
and standard helpers (per-token Hadamard activation quant, rms_norm, silu, RoPE, attention, block)."""
import os
import mlx.core as mx

_GEMM_HEADER = r"""
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
"""
_GEMM_BODY = r"""
const int K = xq_shape[1];
const int M = xq_shape[0];
const int N = wq_shape[0];
const int m_lo = int(threadgroup_position_in_grid.y) * BM;
const int n_lo = int(threadgroup_position_in_grid.x) * BN;
const int m0 = min(m_lo, M - BM);
const int n0 = min(n_lo, N - BN);
constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false,
                                          matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc, execution_simdgroups<4>> op;
tensor<device int8_t, dextents<int, 2>, tensor_inline> A((device int8_t*)xq, dextents<int, 2>(K, M));
tensor<device int8_t, dextents<int, 2>, tensor_inline> B((device int8_t*)wq, dextents<int, 2>(K, N));
auto a0 = A.template slice<BK, BM>(0, m0);
auto b0 = B.template slice<BK, BN>(0, n0);
auto cT = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), int32_t>();
for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = 0;
for (int k0 = 0; k0 < K; k0 += BK) {
  auto a = A.template slice<BK, BM>(k0, m0);
  auto b = B.template slice<BK, BN>(k0, n0);
  op.run(a, b, cT);
}
auto dT = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), T>();
for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
  auto ids = cT.get_multidimensional_index(i);
  const int n = min(n0 + ids[0], N - 1), m = min(m0 + ids[1], M - 1);
  dT[i] = T(float(cT[i]) * xs[m] * ws[n]);
}
if (m0 == m_lo && n0 == n_lo) {
  tensor<device T, dextents<int, 2>, tensor_inline> D((device T*)y, dextents<int, 2>(N, M));
  auto dS = D.template slice<BN, BM>(n0, m0);
  dT.store(dS);
} else {
  for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
    auto ids = cT.get_multidimensional_index(i);
    const int n = n0 + ids[0], m = m0 + ids[1];
    if (m >= m_lo && n >= n_lo) y[(size_t)m * N + n] = dT[i];
  }
}
"""
_K = mx.fast.metal_kernel(name="w8a8_gemm", input_names=["xq", "wq", "xs", "ws"],
                          output_names=["y"], header=_GEMM_HEADER, source=_GEMM_BODY)
BK = int(os.environ.get("BK", "128"))

# "msl" kernels (node widget kernels=msl, or PHI_ACTQ=1): fused Hadamard+absmax+int8 activation quant
# (h3mlx/actq_kernel.py). Output is bit-identical to rot_quant; set per run by nodes.py.
ACTQ = os.environ.get("PHI_ACTQ", "0") == "1"


def _aq(x2):
    if ACTQ and x2.shape[1] % 256 == 0:
        from .actq_kernel import actq
        return actq(x2)
    return rot_quant(x2)


def gemm(xq, wq, xs, ws, bm=64, bn=128, bk=BK):
    M, N = xq.shape[0], wq.shape[0]
    (y,) = _K(inputs=[xq, wq, xs, ws], template=[("BM", bm), ("BN", bn), ("BK", bk), ("T", mx.bfloat16)],
              grid=((N + bn - 1) // bn * 128, (M + bm - 1) // bm, 1), threadgroup=(128, 1, 1),
              output_shapes=[(M, N)], output_dtypes=[mx.bfloat16])
    return y


@mx.compile
def rot_quant(a):
    r, k = a.shape
    h = mx.hadamard_transform(a.astype(mx.float32).reshape(r, k // 256, 256), scale=1.0 / 16.0).reshape(r, k)
    s = mx.maximum(mx.max(mx.abs(h), axis=1) / 127.0, 1e-20)
    return mx.clip(mx.round(h / s[:, None]), -127, 127).astype(mx.int8), s


def _tile(M, N, K):
    # Tuned on M5 (bit-identical output for every config): the down projection (K=14336) at >=2k tokens
    # prefers narrower N tiles; everything else keeps the original 64x128x128.
    if K >= 14336 and M >= 2048:
        return 64, 64, 256
    return 64, 128, BK


def lin(x, wt):
    shp = x.shape
    x2 = x.reshape(-1, shp[-1])
    if isinstance(wt, tuple):            # (int8 weight, per-row scale) -> W8A8 GEMM
        xq, xs = _aq(x2)
        y = gemm(xq, wt[0], xs, wt[1], *_tile(x2.shape[0], wt[0].shape[0], x2.shape[1]))
    else:
        y = x2 @ wt.T
    return y.reshape(*shp[:-1], y.shape[-1])


def rms_norm(x, w, eps):
    return mx.fast.rms_norm(x, w.astype(x.dtype), eps)


def silu(x):
    return x * mx.sigmoid(x)


def rope_bf16(t, cos, sin):
    rd = cos.shape[-1]
    c, s = cos.astype(t.dtype)[None, :, None, :], sin.astype(t.dtype)[None, :, None, :]
    tr, tp = t[..., :rd], t[..., rd:]
    x1, x2 = tr[..., : rd // 2], tr[..., rd // 2:]
    return mx.concatenate([tr * c + mx.concatenate([-x2, x1], axis=-1) * s, tp], axis=-1)


def attention(x, w, cos, sin, eps_qk, heads, dim):
    B, S, _ = x.shape
    if isinstance(w["q"], tuple) and os.environ.get("QKV_SHARED", "1") == "1":
        xq, xs = rot_quant(x.reshape(-1, x.shape[-1]))
        q, k, v = (gemm(xq, w[n][0], xs, w[n][1]).reshape(B, S, heads, dim) for n in ("q", "k", "v"))
    else:
        q = lin(x, w["q"]).reshape(B, S, heads, dim)
        k = lin(x, w["k"]).reshape(B, S, heads, dim)
        v = lin(x, w["v"]).reshape(B, S, heads, dim)
    q, k = rms_norm(q, w["nq"], eps_qk), rms_norm(k, w["nk"], eps_qk)
    if cos is not None:
        q, k = rope_bf16(q, cos, sin), rope_bf16(k, cos, sin)
    o = mx.fast.scaled_dot_product_attention(q.swapaxes(1, 2), k.swapaxes(1, 2), v.swapaxes(1, 2), scale=dim ** -0.5)
    return lin(o.swapaxes(1, 2).reshape(B, S, heads * dim), w["o"])


_EPS = {}


@mx.compile
def _modnorm(x, nw, sc, sh, eps):
    return mx.fast.rms_norm(x, nw.astype(x.dtype), eps) * (1.0 + sc) + sh


@mx.compile
def _modnorm_sel(x, nw, tab_sc, tab_sh, isimg, eps):
    sc = mx.where(isimg, tab_sc[0], tab_sc[1]); sh = mx.where(isimg, tab_sh[0], tab_sh[1])
    return mx.fast.rms_norm(x, nw.astype(x.dtype), eps) * (1.0 + sc) + sh


@mx.compile
def _resid_sel(x, tab_g, isimg, y):
    return x + mx.where(isimg, tab_g[0], tab_g[1]) * y


@mx.compile
def _qkprep(t, nw, cos, sin, eps):
    return rope_bf16(mx.fast.rms_norm(t, nw.astype(t.dtype), eps), cos, sin).swapaxes(1, 2)


@mx.compile
def _swiglu(u):
    f, g = mx.split(u, 2, axis=-1)
    return f * (g * mx.sigmoid(g))


@mx.compile
def _resid(x, g, y):
    return x + g * y


def _dit_block_fused(x, w, mod, cos, sin, eps, eps_qk, heads, dim):
    """Same ops and order as the reference block below (bit-identical output), with the elementwise
    chains (norm+modulation, q/k norm+RoPE, SwiGLU, gated residual) fused by mx.compile."""
    if isinstance(mod, tuple) and mod[0] == "sel":
        return _dit_block_sel(x, w, mod[1], mod[2], cos, sin, eps, eps_qk, heads, dim)
    sm, scm, gm, sf, scf, gf = mod
    B, S, Hd = x.shape
    nh = _modnorm(x, w["n1"], scm, sm, eps)
    xq, xs = rot_quant(nh.reshape(-1, Hd))
    q, k, v = (gemm(xq, w[n][0], xs, w[n][1]).reshape(B, S, heads, dim) for n in ("q", "k", "v"))
    q, k = _qkprep(q, w["nq"], cos, sin, eps_qk), _qkprep(k, w["nk"], cos, sin, eps_qk)
    o = mx.fast.scaled_dot_product_attention(q, k, v.swapaxes(1, 2), scale=dim ** -0.5)
    x = _resid(x, gm, lin(o.swapaxes(1, 2).reshape(B, S, heads * dim), w["o"]))
    nh = _modnorm(x, w["n2"], scf, sf, eps)
    return _resid(x, gf, lin(_swiglu(lin(nh, w["up"])), w["down"]))


def _dit_block_sel(x, w, tab, isimg, cos, sin, eps, eps_qk, heads, dim):
    """'msl' block: same math as _dit_block_fused (bit-identical output), but the 6 modulation vectors are picked
    per token type (image row 0 / text row 1 of the baked table) inside the compiled elementwise kernels instead of a
    materialised per-token gather, and (ACTQ) the activation quant + SwiGLU run as one fused Metal kernel."""
    B, S, Hd = x.shape
    nh = _modnorm_sel(x, w["n1"], tab[1], tab[0], isimg, eps)
    xq, xs = _aq(nh.reshape(-1, Hd))
    q, k, v = (gemm(xq, w[n][0], xs, w[n][1]).reshape(B, S, heads, dim) for n in ("q", "k", "v"))
    q, k = _qkprep(q, w["nq"], cos, sin, eps_qk), _qkprep(k, w["nk"], cos, sin, eps_qk)
    o = mx.fast.scaled_dot_product_attention(q, k, v.swapaxes(1, 2), scale=dim ** -0.5)
    x = _resid_sel(x, tab[2], isimg, lin(o.swapaxes(1, 2).reshape(B, S, heads * dim), w["o"]))
    nh = _modnorm_sel(x, w["n2"], tab[4], tab[3], isimg, eps)
    u = lin(nh, w["up"])
    if ACTQ and (u.shape[-1] // 2) % 256 == 0:
        from .actq_kernel import actq
        u2 = u.reshape(-1, u.shape[-1]); Kd = u2.shape[1] // 2
        dq, ds = actq(u2, swiglu=True)
        y = gemm(dq, w["down"][0], ds, w["down"][1], *_tile(u2.shape[0], w["down"][0].shape[0], Kd)).reshape(B, S, -1)
    else:
        y = lin(_swiglu(u), w["down"])
    return _resid_sel(x, tab[5], isimg, y)


def dit_block(x, w, mod, cos, sin, eps, eps_qk, heads, dim):
    if (mod is not None and cos is not None and isinstance(w["q"], tuple)
            and os.environ.get("QKV_SHARED", "1") == "1" and os.environ.get("PHI_FUSED", "1") == "1"):
        return _dit_block_fused(x, w, mod, cos, sin, eps, eps_qk, heads, dim)
    if mod is None:   # token-refiner block (no AdaLN, no RoPE)
        x = x + attention(rms_norm(x, w["n1"], eps), w, None, None, eps_qk, heads, dim)
        f, gt = mx.split(lin(rms_norm(x, w["n2"], eps), w["up"]), 2, axis=-1)
        return x + lin(f * silu(gt), w["down"])
    sm, scm, gm, sf, scf, gf = mod
    nh = rms_norm(x, w["n1"], eps) * (1.0 + scm) + sm
    x = x + gm * attention(nh, w, cos, sin, eps_qk, heads, dim)
    nh = rms_norm(x, w["n2"], eps) * (1.0 + scf) + sf
    f, gt = mx.split(lin(nh, w["up"]), 2, axis=-1)
    return x + gf * lin(f * silu(gt), w["down"])
