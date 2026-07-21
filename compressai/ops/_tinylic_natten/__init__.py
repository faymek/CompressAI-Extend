"""Private source paths for TinyLIC's author-compatible NATTEN kernels.

The kernels remain isolated from :mod:`compressai.ops`: they reproduce a
released model's neighborhood-attention arithmetic, rather than providing a
general-purpose CompressAI operator. ``TinyLIC`` loads them lazily on the
first CUDA transform call, so standard artifact strict-loading has no compiler
or CUDA-toolkit side effect.

The original TinyLIC project distributes these sources under Apache-2.0; see
the adjacent ``LICENSE`` file. The only compatibility change is the public
PyTorch dispatch macro in ``natten_commons.cuh``.
"""

from __future__ import annotations

from pathlib import Path

__all__ = ["source_paths"]


def source_paths() -> tuple[Path, Path, Path, Path]:
    """Return the packaged C++/CUDA sources without loading an extension."""
    source_dir = Path(__file__).parent
    return (
        source_dir / "nattenav_cuda.cpp",
        source_dir / "nattenav_cuda_kernel.cu",
        source_dir / "nattenqkrpb_cuda.cpp",
        source_dir / "nattenqkrpb_cuda_kernel.cu",
    )
