"""DyCP attention kernels and the MLA backend, importable on CPU-only hosts."""

from .attention import CudaDycpAttentionBackend
from .ops import (
    available_backends,
    dycp_attention_update,
    dycp_attention_update_ref,
    dycp_pack_for_gather,
    dycp_pack_for_gather_ref,
    has_cuda_ext,
    has_triton,
)

__all__ = [
    "CudaDycpAttentionBackend",
    "available_backends",
    "dycp_attention_update",
    "dycp_attention_update_ref",
    "dycp_pack_for_gather",
    "dycp_pack_for_gather_ref",
    "has_cuda_ext",
    "has_triton",
]
