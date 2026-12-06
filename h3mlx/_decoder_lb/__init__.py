"""Loader for the precompiled low-bit MiniMax-H3 decoder (stream-2 widths 3/2/1). Same kernels as _decoder for
3-bit; extra 2-bit and 1-bit residual paths. Used only when PHI_PACK selects a low-bit pack."""
from . import h3decoder_lb_ext as _ext
unpack_bf16 = _ext.unpack_bf16
unpack_q8 = _ext.unpack_q8
