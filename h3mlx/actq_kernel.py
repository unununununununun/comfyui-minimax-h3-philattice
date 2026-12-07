"""msl kernels: fused Hadamard-256 + absmax + int8 activation quant (bit-identical to kernels_open.rot_quant; SWIGLU variant bit-identical to rot_quant(_swiglu(u)))."""
import mlx.core as mx
SRC = r"""
const uint row = threadgroup_position_in_grid.x;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint nsg = simdgroups_per_threadgroup;
const int Kd = KD;
const int nc = Kd / 256;
float v[CPL][8];
float amax = 0.0f;
for (int c = 0; c < CPL; ++c) {
  const int ch = int(sg) + c * int(nsg);
  if (ch >= nc) { for (int j = 0; j < 8; ++j) v[c][j] = 0.0f; continue; }
  const int base = ch * 256 + int(lane) * 8;
  for (int j = 0; j < 8; ++j) {
    float t;
    if (SWIGLU) {
      bfloat f = a[(size_t)row * (2 * Kd) + base + j];
      bfloat g = a[(size_t)row * (2 * Kd) + Kd + base + j];
      bfloat ax = metal::abs(g);
      bfloat e = bfloat(metal::precise::exp(float(ax)));
      bfloat dn = bfloat(1.0f + float(e));
      bfloat y = bfloat(1.0f / float(dn));
      bfloat sgm = (float(g) < 0.0f) ? y : bfloat(1.0f - float(y));
      bfloat gs = bfloat(float(g) * float(sgm));
      t = float(bfloat(float(f) * float(gs)));
    } else {
      t = float(a[(size_t)row * Kd + base + j]);
    }
    v[c][j] = t;
  }
  // in-lane butterflies (index bits 0..2)
  for (int h = 1; h < 8; h <<= 1)
    for (int j = 0; j < 8; ++j) if (!(j & h)) { float x0 = v[c][j], x1 = v[c][j + h]; v[c][j] = x0 + x1; v[c][j + h] = x0 - x1; }
  // cross-lane butterflies (index bits 3..7 = lane bits 0..4)
  for (ushort m = 1; m < 32; m <<= 1)
    for (int j = 0; j < 8; ++j) { float p = simd_shuffle_xor(v[c][j], m); v[c][j] = (lane & m) ? (p - v[c][j]) : (v[c][j] + p); }
  for (int j = 0; j < 8; ++j) { v[c][j] *= (1.0f / 16.0f); amax = metal::max(amax, metal::fabs(v[c][j])); }
}
amax = simd_max(amax);
threadgroup float red[32];
if (lane == 0) red[sg] = amax;
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg == 0) { float t = lane < nsg ? red[lane] : 0.0f; t = simd_max(t); if (lane == 0) red[0] = t; }
threadgroup_barrier(mem_flags::mem_threadgroup);
const float s = metal::max(red[0] / 127.0f, 1e-20f);
if (sg == 0 && lane == 0) xs[row] = s;
for (int c = 0; c < CPL; ++c) {
  const int ch = int(sg) + c * int(nsg);
  if (ch >= nc) continue;
  const int base = ch * 256 + int(lane) * 8;
  for (int j = 0; j < 8; ++j) xq[(size_t)row * Kd + base + j] = int8_t(metal::clamp(metal::rint(v[c][j] / s), -127.0f, 127.0f));
}
"""
KQ = mx.fast.metal_kernel(name="actq_fused", input_names=["a"], output_names=["xq", "xs"], source=SRC)
def actq(a, swiglu=False):
    M = a.shape[0]; Kd = a.shape[1] // (2 if swiglu else 1); nc = Kd // 256
    nsg = min(nc, 32); cpl = -(-nc // nsg)
    xq, xs = KQ(inputs=[a], template=[("KD", Kd), ("CPL", cpl), ("SWIGLU", int(swiglu))], grid=(M * nsg * 32, 1, 1),
                threadgroup=(nsg * 32, 1, 1), output_shapes=[(M, Kd), (M,)], output_dtypes=[mx.int8, mx.float32])
    return xq, xs
