"""Philattice · MiniMax-H3 (MLX): ComfyUI custom node for the MiniMax-H3 MLX image path.
Open wrapper; the decoder ships as a precompiled binary (h3mlx/_decoder)."""
from .h3mlx.nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
WEB_DIRECTORY = "./web"
__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
