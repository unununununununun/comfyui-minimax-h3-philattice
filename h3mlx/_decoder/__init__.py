"""Loader for the precompiled MiniMax-H3 decoder. Contains NO algorithm source: the shaders live
in h3decoder_ext.metallib (AIR bytecode) and are dispatched by the compiled h3decoder_ext module."""
from . import h3decoder_ext as _ext
unpack_bf16 = _ext.unpack_bf16
unpack_q8 = _ext.unpack_q8
