"""Model-private CUDA source paths for LALIC's BiWKV4 operator.

This is intentionally not re-exported by :mod:`compressai.ops`: the operator
implements one released model's inference-only arithmetic rather than a stable
general-purpose CompressAI operation. Keeping the native sources in ``ops``
separates the implementation boundary from ``compressai.models.lalic`` while
allowing that model to lazy-build it on first CUDA use.
"""

from __future__ import annotations

from pathlib import Path

__all__ = ["source_paths"]


def source_paths() -> tuple[Path, Path]:
    """Return the packaged C++/CUDA sources without loading the extension."""
    source_dir = Path(__file__).parent
    return source_dir / "biwkv4_op.cpp", source_dir / "biwkv4_cuda.cu"
