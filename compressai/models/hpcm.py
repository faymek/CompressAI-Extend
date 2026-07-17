# Copyright (c) 2025 Yuqi Li and LIC-HPCM contributors
# Copyright (c) 2026 InterDigital Communications, Inc.
# SPDX-License-Identifier: MIT

"""HPCM Base compatibility model for the official ICCV 2025 checkpoints."""

from __future__ import annotations

from compressai.models._hpcm_legacy import HPCM
from compressai.registry import register_model

__all__ = ["HPCMBase"]


@register_model("hpcm-base")
class HPCMBase(HPCM):
    """Official HPCM Base schedule using CompressAI's byte-compatible ANS.

    The isolated implementation preserves the released parameter names,
    floating-point execution order, hierarchical 2/4/8-step schedule, and
    single-stream progressive decoder. Only the Python-3.8-specific pybind
    wrapper is replaced; its rANS algorithm is identical to CompressAI's.
    """
