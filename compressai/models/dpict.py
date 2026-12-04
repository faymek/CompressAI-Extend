"""DPICT progressive image compression with the authors' trit-plane coder.

The official DPICT evaluation publishes three separately trained checkpoints:
the progressive main codec plus two optional post-processing networks.  This
module keeps those weights intact while replacing the upstream divided-layer
wrappers with their all-shared evaluation case and the repository's current
CompressAI entropy-model interfaces.
"""

from __future__ import annotations

import math

from collections.abc import Iterator, Mapping
from typing import Any

import torch
import torch.nn as nn

from torch import Tensor

from compressai.ans import BufferedRansEncoder, RansDecoder
from compressai.entropy_models import EntropyBottleneck
from compressai.layers import GDN
from compressai.registry import register_model

from .base import CompressionModel
from .google import JointAutoregressiveHierarchicalPriors
from .waseda import Cheng2020Anchor

__all__ = ["DPICT"]


_TRIT_RADIX = 3
_TRIT_MAX_LEVELS = 20
_TRIT_PARTIAL_LEVELS = 6
_TRIT_PARTS_PER_LEVEL = 48
_DPICT_COMMON_PREFIX_COUNT = 163
# -scipy.stats.norm.ppf(1e-9 / 2), frozen so the runtime has no SciPy
# dependency.  The source code uses this only to truncate the Gaussian tail.
_TRIT_GAUSSIAN_MULTIPLIER = 6.1094102048693975


def _conv3x3(in_ch: int, out_ch: int, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1)


def _conv1x1(in_ch: int, out_ch: int, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride)


class _DPICTSubpelConv(nn.Module):
    """Sub-pixel convolution retaining the upstream ``conv`` state key."""

    def __init__(self, in_ch: int, out_ch: int, upscale_factor: int = 2):
        super().__init__()
        self.conv = nn.Conv2d(
            in_ch,
            out_ch * upscale_factor**2,
            kernel_size=3,
            padding=1,
        )
        self.shuffle = nn.PixelShuffle(upscale_factor)

    def forward(self, x: Tensor) -> Tensor:
        return self.shuffle(self.conv(x))


class _DPICTSingleGDN(nn.Module):
    """One all-shared GDN while preserving ``gdn.gdn.0`` checkpoint keys."""

    def __init__(self, channels: int, *, inverse: bool = False):
        super().__init__()
        self.gdn = nn.ModuleList([GDN(channels, inverse=inverse)])

    def forward(self, x: Tensor) -> Tensor:
        return self.gdn[0](x)


class _DPICTResidualBlockWithStride(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 2):
        super().__init__()
        self.conv1 = _conv3x3(in_ch, out_ch, stride)
        self.leaky_relu = nn.LeakyReLU(inplace=True)
        self.conv2 = _conv3x3(out_ch, out_ch)
        self.gdn = _DPICTSingleGDN(out_ch)
        self.skip = (
            _conv1x1(in_ch, out_ch, stride) if stride != 1 or in_ch != out_ch else None
        )

    def forward(self, x: Tensor) -> Tensor:
        identity = self.skip(x) if self.skip is not None else x
        out = self.conv1(x)
        out = self.leaky_relu(out)
        out = self.conv2(out)
        return self.gdn(out) + identity


class _DPICTResidualBlockUpsample(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, upscale_factor: int = 2):
        super().__init__()
        self.subpel_conv = _DPICTSubpelConv(in_ch, out_ch, upscale_factor)
        self.leaky_relu = nn.LeakyReLU(inplace=True)
        self.conv = _conv3x3(out_ch, out_ch)
        self.igdn = _DPICTSingleGDN(out_ch, inverse=True)
        self.subpel = _DPICTSubpelConv(in_ch, out_ch, upscale_factor)

    def forward(self, x: Tensor) -> Tensor:
        out = self.subpel_conv(x)
        out = self.leaky_relu(out)
        out = self.conv(out)
        return self.igdn(out) + self.subpel(x)


class _DPICTResidualBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv1 = _conv3x3(in_ch, out_ch)
        self.leaky_relu = nn.LeakyReLU(inplace=True)
        self.conv2 = _conv3x3(out_ch, out_ch)
        self.skip = _conv1x1(in_ch, out_ch) if in_ch != out_ch else None

    def forward(self, x: Tensor) -> Tensor:
        identity = self.skip(x) if self.skip is not None else x
        out = self.leaky_relu(self.conv1(x))
        out = self.leaky_relu(self.conv2(out))
        return out + identity


class _DPICTResidualUnit(nn.Module):
    def __init__(self, channels: int, mid_channels: int):
        super().__init__()
        self.conv1 = _conv1x1(channels, mid_channels)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv2 = _conv3x3(mid_channels, mid_channels)
        self.relu2 = nn.ReLU(inplace=True)
        self.conv3 = _conv1x1(mid_channels, channels)
        self.relu3 = nn.ReLU(inplace=True)

    def forward(self, x: Tensor) -> Tensor:
        out = self.relu1(self.conv1(x))
        out = self.relu2(self.conv2(out))
        out = self.conv3(out)
        return self.relu3(out + x)


class _DPICTAttentionBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        mid_channels = channels // 2
        self.res_a1 = _DPICTResidualUnit(channels, mid_channels)
        self.res_a2 = _DPICTResidualUnit(channels, mid_channels)
        self.res_a3 = _DPICTResidualUnit(channels, mid_channels)
        self.res_b1 = _DPICTResidualUnit(channels, mid_channels)
        self.res_b2 = _DPICTResidualUnit(channels, mid_channels)
        self.res_b3 = _DPICTResidualUnit(channels, mid_channels)
        self.conv_b4 = _conv1x1(channels, channels)

    def forward(self, x: Tensor) -> Tensor:
        a = self.res_a3(self.res_a2(self.res_a1(x)))
        b = self.conv_b4(self.res_b3(self.res_b2(self.res_b1(x))))
        return a * torch.sigmoid(b) + x


class _DPICTMainAnalysis(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.res1 = _DPICTResidualBlockWithStride(3, channels)
        self.res2 = _DPICTResidualBlock(channels, channels)
        self.res3 = _DPICTResidualBlockWithStride(channels, channels)
        self.att4 = _DPICTAttentionBlock(channels)
        self.res5 = _DPICTResidualBlock(channels, channels)
        self.res6 = _DPICTResidualBlockWithStride(channels, channels)
        self.res7 = _DPICTResidualBlock(channels, channels)
        self.conv8 = _conv3x3(channels, channels, stride=2)
        self.att9 = _DPICTAttentionBlock(channels)

    def forward(self, x: Tensor) -> Tensor:
        x = self.res1(x)
        x = self.res2(x)
        x = self.res3(x)
        x = self.att4(x)
        x = self.res5(x)
        x = self.res6(x)
        x = self.res7(x)
        return self.att9(self.conv8(x))


class _DPICTHyperAnalysis(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = _conv3x3(channels, channels)
        self.relu1 = nn.LeakyReLU(inplace=True)
        self.conv2 = _conv3x3(channels, channels)
        self.relu2 = nn.LeakyReLU(inplace=True)
        self.conv3 = _conv3x3(channels, channels, stride=2)
        self.relu3 = nn.LeakyReLU(inplace=True)
        self.conv4 = _conv3x3(channels, channels)
        self.relu4 = nn.LeakyReLU(inplace=True)
        self.conv5 = _conv3x3(channels, channels, stride=2)

    def forward(self, x: Tensor) -> Tensor:
        x = self.relu1(self.conv1(x))
        x = self.relu2(self.conv2(x))
        x = self.relu3(self.conv3(x))
        x = self.relu4(self.conv4(x))
        return self.conv5(x)


class _DPICTHyperSynthesis(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        channels_1_5 = int(math.floor(channels * 1.5))
        self.conv1 = _conv3x3(channels, channels)
        self.relu1 = nn.LeakyReLU(inplace=True)
        self.conv2 = _DPICTSubpelConv(channels, channels)
        self.relu2 = nn.LeakyReLU(inplace=True)
        self.conv3 = _conv3x3(channels, channels_1_5)
        self.relu3 = nn.LeakyReLU(inplace=True)
        self.conv4 = _DPICTSubpelConv(channels_1_5, channels_1_5)
        self.relu4 = nn.LeakyReLU(inplace=True)
        self.conv5 = _conv3x3(channels_1_5, channels * 2)

    def forward(self, x: Tensor) -> Tensor:
        x = self.relu1(self.conv1(x))
        x = self.relu2(self.conv2(x))
        x = self.relu3(self.conv3(x))
        x = self.relu4(self.conv4(x))
        return self.conv5(x)


class _DPICTMainSynthesis(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.att1 = _DPICTAttentionBlock(channels)
        self.res2 = _DPICTResidualBlock(channels, channels)
        self.res3 = _DPICTResidualBlockUpsample(channels, channels)
        self.res4 = _DPICTResidualBlock(channels, channels)
        self.res5 = _DPICTResidualBlockUpsample(channels, channels)
        self.att6 = _DPICTAttentionBlock(channels)
        self.res7 = _DPICTResidualBlock(channels, channels)
        self.res8 = _DPICTResidualBlockUpsample(channels, channels)
        self.res9 = _DPICTResidualBlock(channels, channels)
        self.conv10 = _DPICTSubpelConv(channels, 3)

    def forward(self, x: Tensor) -> Tensor:
        x = self.att1(x)
        x = self.res2(x)
        x = self.res3(x)
        x = self.res4(x)
        x = self.res5(x)
        x = self.att6(x)
        x = self.res7(x)
        x = self.res8(x)
        x = self.res9(x)
        return self.conv10(x)


class _DPICTEntropyParameters(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        parameter_channels = channels * 2
        self.conv1 = _conv1x1(parameter_channels, parameter_channels)
        self.relu1 = nn.LeakyReLU(inplace=True)
        self.conv2 = _conv1x1(parameter_channels, parameter_channels)
        self.relu2 = nn.LeakyReLU(inplace=True)
        self.conv3 = _conv1x1(parameter_channels, parameter_channels)

    def forward(self, x: Tensor) -> Tensor:
        x = self.relu1(self.conv1(x))
        x = self.relu2(self.conv2(x))
        return self.conv3(x)


class _DPICTPostSynthesis(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.res1 = _DPICTResidualBlockWithStride(3, channels)
        self.res2 = _DPICTResidualBlock(channels, channels)
        self.res3 = _DPICTResidualBlockWithStride(channels, channels)
        self.att4 = _DPICTAttentionBlock(channels)
        self.res5 = _DPICTResidualBlock(channels, channels)
        self.att6 = _DPICTAttentionBlock(channels)
        self.res7 = _DPICTResidualBlock(channels, channels)
        self.res8 = _DPICTResidualBlockUpsample(channels, channels)
        self.res9 = _DPICTResidualBlock(channels, channels)
        self.conv10 = _DPICTSubpelConv(channels, 3)

    def forward(self, x: Tensor) -> Tensor:
        residual = x
        x = self.res1(x)
        x = self.res2(x)
        x = self.res3(x)
        x = self.att4(x)
        x = self.res5(x)
        x = self.att6(x)
        x = self.res7(x)
        x = self.res8(x)
        x = self.res9(x)
        return residual + self.conv10(x)


class _DPICTMain(JointAutoregressiveHierarchicalPriors):
    """The main codec in the all-shared configuration used by author eval."""

    def __init__(self, N: int = 192):
        super().__init__(N=N, M=N)
        self.g_a = _DPICTMainAnalysis(N)
        self.h_a = _DPICTHyperAnalysis(N)
        self.h_s = _DPICTHyperSynthesis(N)
        self.g_s = _DPICTMainSynthesis(N)
        self.entropy_bottleneck = nn.ModuleList([EntropyBottleneck(N)])
        self.entropy_parameters = _DPICTEntropyParameters(N)

    def forward(self, x: Tensor) -> dict[str, Tensor | dict[str, Tensor]]:
        y = self.g_a(x)
        z = self.h_a(y)
        z_hat, z_likelihoods = self.entropy_bottleneck[0](z)
        scales_hat, means_hat = self.entropy_parameters(self.h_s(z_hat)).chunk(2, 1)
        y_hat, y_likelihoods = self.gaussian_conditional(y, scales_hat, means=means_hat)
        return {
            "x_hat": self.g_s(y_hat),
            "likelihoods": {"y": y_likelihoods, "z": z_likelihoods},
        }

    def progressive_parameters(
        self, x: Tensor
    ) -> tuple[list[bytes], tuple[int, int], Tensor, Tensor, Tensor, float, int]:
        if x.size(0) != 1:
            raise ValueError(
                "DPICT progressive coding currently supports batch size 1."
            )
        y = self.g_a(x)
        z = self.h_a(y)
        _, z_likelihoods = self.entropy_bottleneck[0](z)
        z_likelihood_bits = float((-torch.log2(z_likelihoods)).sum().item())
        z_rans_estimated_bytes = _entropy_bottleneck_rans_bytes(
            self.entropy_bottleneck[0], z
        )
        z_strings = self.entropy_bottleneck[0].compress(z)
        z_actual_bytes = sum(len(stream) for stream in z_strings)
        if z_actual_bytes != z_rans_estimated_bytes:
            raise RuntimeError(
                "DPICT z rANS length estimator diverged from EntropyBottleneck: "
                f"estimated={z_rans_estimated_bytes}, actual={z_actual_bytes}."
            )
        z_shape = tuple(int(value) for value in z.shape[-2:])
        z_hat = self.entropy_bottleneck[0].decompress(z_strings, z_shape)
        scales_hat, means_hat = self.entropy_parameters(self.h_s(z_hat)).chunk(2, 1)
        return (
            z_strings,
            z_shape,
            y,
            means_hat,
            scales_hat,
            z_likelihood_bits,
            z_rans_estimated_bytes,
        )

    def progressive_parameters_from_z(
        self, z_strings: list[bytes], z_shape: tuple[int, int]
    ) -> tuple[Tensor, Tensor]:
        z_hat = self.entropy_bottleneck[0].decompress(z_strings, z_shape)
        return self.entropy_parameters(self.h_s(z_hat)).chunk(2, 1)


class _DPICTPost(Cheng2020Anchor):
    """One author post-processing network with its original state layout."""

    def __init__(self, N: int = 192):
        super().__init__(N=N)
        self.g_s = _DPICTPostSynthesis(N)

    def forward(self, x: Tensor) -> dict[str, Tensor]:
        return {"x_hat": self.g_s(x)}


@register_model("dpict-mse-progressive")
class DPICT(CompressionModel):
    """DPICT's common 163-prefix MSE curve with standard codec interfaces.

    The author code first emits z and all progressive trit-plane fragments,
    then selects a reconstruction from that sequence.  A materialized card
    point represents one such reconstruction.  Its normal ``compress`` method
    therefore returns only the selected cumulative prefix as ``strings`` and
    its normal ``decompress`` consumes exactly that prefix, like other
    CompressAI models.
    """

    def __init__(self, N: int = 192):
        super().__init__()
        self.N = N
        self.M = N
        self.main = _DPICTMain(N)
        self.post2 = _DPICTPost(N)
        self.post3 = _DPICTPost(N)
        self._runtime: dict[str, Any] = {
            "prefix_index": _DPICT_COMMON_PREFIX_COUNT - 1,
            "postprocess": "main",
        }

    def configure_runtime(self, runtime: Mapping[str, Any]) -> None:
        """Validate the card-local prefix metadata without changing weights."""

        prefix_index = runtime.get("prefix_index")
        postprocess = runtime.get("postprocess", "main")
        if (
            not isinstance(prefix_index, int)
            or not 0 <= prefix_index < _DPICT_COMMON_PREFIX_COUNT
        ):
            raise ValueError(
                "DPICT runtime.prefix_index must select one common trit-plane "
                f"prefix in [0, {_DPICT_COMMON_PREFIX_COUNT})."
            )
        if postprocess not in {"main", "post2", "post3"}:
            raise ValueError(f"Unknown DPICT postprocess branch: {postprocess!r}")
        self._runtime = {
            "prefix_index": prefix_index,
            "postprocess": str(postprocess),
        }

    def _selected_source_prefix_index(self, source_prefix_count: int) -> int:
        """Map the card's common prefix index to this image's source sequence."""

        source_offset = source_prefix_count - _DPICT_COMMON_PREFIX_COUNT
        if source_offset not in {0, 1}:
            raise RuntimeError(
                "DPICT emitted an unsupported source prefix count: "
                f"encoded={source_prefix_count}, expected one of "
                f"{_DPICT_COMMON_PREFIX_COUNT} or "
                f"{_DPICT_COMMON_PREFIX_COUNT + 1}."
            )
        source_prefix_index = int(self._runtime["prefix_index"]) + source_offset
        if source_prefix_index >= source_prefix_count:
            raise RuntimeError(
                "DPICT runtime prefix is unavailable for this source sequence: "
                f"runtime={self._runtime['prefix_index']}, "
                f"source={source_prefix_count}."
            )
        return source_prefix_index

    def _encode_selected_prefix(self, x: Tensor) -> dict[str, Any]:
        """Follow the author's representation/bitstream split for one point."""

        (
            z_strings,
            z_shape,
            y,
            means_hat,
            scales_hat,
            z_likelihood_bits,
            z_rans_estimated_bytes,
        ) = self.main.progressive_parameters(x)
        (
            y_strings,
            y_likelihood_bits,
            y_rans_estimated_bytes,
        ) = _compress_tritplanes(y, means_hat, scales_hat)
        flat_y_strings = [stream for group in y_strings for stream in group]
        source_prefix_index = self._selected_source_prefix_index(len(flat_y_strings))
        selected_y_strings = flat_y_strings[: source_prefix_index + 1]
        continuous_likelihood_bits = z_likelihood_bits + sum(
            y_likelihood_bits[: source_prefix_index + 1]
        )
        coder_exact_bits = 8.0 * (
            z_rans_estimated_bytes
            + sum(y_rans_estimated_bytes[: source_prefix_index + 1])
        )
        return {
            # Match the ordinary CompressAI ``[y_strings, z_strings]`` layout.
            # The selected list contains real rANS payloads only; its grouping
            # and the z shape are out-of-band codec syntax.
            "strings": [selected_y_strings, z_strings],
            "shape": z_shape,
            # This is the independent, author-style continuous PMF estimate.
            # The finite-CDF/rANS simulation below is retained only to assert
            # coder accounting against the emitted payload, not as the rate
            # estimate used for actual-versus-estimated validation.
            "estimated_bits": continuous_likelihood_bits,
            "coder_exact_bits": coder_exact_bits,
        }

    def forward(self, x: Tensor) -> dict[str, Tensor | float]:
        encoded = self._encode_selected_prefix(x)
        return {
            "x_hat": self.decompress(encoded["strings"], encoded["shape"])["x_hat"],
            "estimated_bits": float(encoded["estimated_bits"]),
        }

    def _reconstruct_selected_prefix(self, y_hat: Tensor) -> Tensor:
        """Apply the fixed card-selected reconstruction branch."""

        x_hat = self.main.g_s(y_hat).clamp(0, 1)
        postprocess = str(self._runtime["postprocess"])
        if postprocess == "main":
            return x_hat
        post = getattr(self, postprocess)
        # The author evaluator converted these two networks to fp16 before
        # loading/evaluating them.  Keeping that boundary reproduces the public
        # protocol without changing their stored standard artifact.
        post.half()
        return post(x_hat.half())["x_hat"].float()

    def compress(self, x: Tensor) -> dict[str, Any]:
        encoded = self._encode_selected_prefix(x)
        return {
            "strings": encoded["strings"],
            "shape": encoded["shape"],
        }

    def decompress(
        self, strings: list[Any] | tuple[Any, ...], shape: list[int] | tuple[int, int]
    ) -> dict[str, Tensor]:
        if not isinstance(strings, (list, tuple)) or len(strings) != 2:
            raise TypeError("DPICT strings must be [y_prefix_strings, z_strings].")
        y_prefix_strings, z_strings = strings
        if not isinstance(y_prefix_strings, list) or not isinstance(z_strings, list):
            raise TypeError("DPICT y and z strings must both be lists.")
        z_shape = tuple(int(value) for value in shape)
        scales_hat, means_hat = self.main.progressive_parameters_from_z(
            z_strings, z_shape
        )
        _, _, max_l = _progressive_levels(scales_hat)
        source_prefix_count = _tritplane_prefix_count(max_l)
        source_prefix_index = self._selected_source_prefix_index(source_prefix_count)
        if len(y_prefix_strings) != source_prefix_index + 1:
            raise RuntimeError(
                "DPICT payload contains the wrong number of cumulative y streams: "
                f"received={len(y_prefix_strings)}, "
                f"expected={source_prefix_index + 1}."
            )
        grouped_prefix = _group_tritplane_prefix(y_prefix_strings, max_l)
        last_y_hat: Tensor | None = None
        for last_y_hat in _decompress_tritplanes(grouped_prefix, means_hat, scales_hat):
            pass
        if last_y_hat is None:
            raise RuntimeError("DPICT bitstream did not contain a progressive prefix.")
        return {"x_hat": self._reconstruct_selected_prefix(last_y_hat)}


def _pmf_to_cdf_tensor(pmf: Tensor, tail_mass: Tensor) -> Tensor:
    """DPICT's fixed 16-bit ternary CDF conversion."""

    cdf = torch.cat([pmf, tail_mass], dim=1).clamp(min=2e-5)
    cdf = torch.round((cdf / cdf.sum(dim=1, keepdim=True)).cumsum(dim=1) * 2**16)
    return torch.cat([torch.zeros_like(tail_mass), cdf], dim=1).to(torch.int32)


def _standardized_cumulative(inputs: Tensor) -> Tensor:
    return 0.5 * torch.erfc(-(2**-0.5) * inputs)


def _progressive_levels(scales_hat: Tensor) -> tuple[Tensor, Tensor, int]:
    scales_hat = scales_hat.clamp(min=0.04)
    tail = scales_hat * _TRIT_GAUSSIAN_MULTIPLIER * 2
    l_per_ele = torch.ceil(torch.log(tail) / math.log(_TRIT_RADIX)).to(torch.int32)
    largest = int(l_per_ele.max().item())
    l_per_ele = torch.clamp(l_per_ele, min=1, max=largest)
    max_l = min(largest, _TRIT_MAX_LEVELS)
    if int((l_per_ele == largest).sum().item()) < 2:
        max_l = min(largest - 1, _TRIT_MAX_LEVELS)
        if max_l < 1:
            raise RuntimeError("DPICT dynamic CDF has no valid trit-plane level.")
        l_per_ele = torch.clamp(l_per_ele, min=1, max=max_l)
    return scales_hat, l_per_ele, max_l


def _initial_trit_pmfs(
    scales_hat: Tensor, l_per_ele: Tensor, max_l: int
) -> tuple[list[Tensor], list[Tensor], list[Tensor], list[Tensor]]:
    device = scales_hat.device
    pmfs_list: list[Tensor] = []
    xpmfs_list: list[Tensor] = []
    x2pmfs_list: list[Tensor] = []
    idx_ts_list: list[Tensor] = []
    flat_levels = l_per_ele.view(-1)
    flat_scales = scales_hat.view(-1, 1)
    for level in range(1, max_l + 1):
        pmf_length = _TRIT_RADIX**level
        pmf_center = pmf_length // 2
        count = int((flat_levels == level).sum().item())
        samples = torch.abs(
            torch.arange(pmf_length, device=device).repeat(count, 1) - pmf_center
        )
        selected_scales = flat_scales[flat_levels == level]
        upper = _standardized_cumulative((0.5 - samples) / selected_scales)
        lower = _standardized_cumulative((-0.5 - samples) / selected_scales)
        pmfs = upper - lower
        pmfs = (pmfs + 1e-10) / (pmfs + 1e-10).sum(dim=-1, keepdim=True)
        indices = torch.arange(pmf_length, device=device).repeat(pmfs.size(0), 1)
        pmfs_list.insert(0, pmfs.clone())
        xpmfs_list.insert(0, (pmfs * indices).clone())
        x2pmfs_list.insert(0, (pmfs * indices.square()).clone())
        idx_ts_list.insert(0, torch.ones_like(pmfs, device=device))
    return pmfs_list, xpmfs_list, x2pmfs_list, idx_ts_list


def _conditional_ternary_pmfs(pmfs: list[Tensor], masks: list[Tensor]) -> list[Tensor]:
    return [
        (pmf * mask).view(pmf.size(0), _TRIT_RADIX, -1).sum(-1)
        / (pmf * mask).view(pmf.size(0), 1, -1).sum(-1)
        for pmf, mask in zip(pmfs, masks)
    ]


def _update_after_complete_plane(
    nary_tensor: Tensor,
    l_per_ele: Tensor,
    max_l: int,
    plane: int,
    pmfs_list: list[Tensor],
    xpmfs_list: list[Tensor],
    x2pmfs_list: list[Tensor],
    idx_ts_list: list[Tensor],
    *,
    partial: bool,
) -> None:
    device = nary_tensor.device
    flat_levels = l_per_ele.view(-1)
    for level_index in range(plane + 1):
        values = nary_tensor[flat_levels == max_l - level_index, plane : plane + 1]
        candidates = (
            torch.arange(_TRIT_RADIX ** (max_l - plane), device=device)
            .repeat(values.size(0), 1)
            .to(torch.int32)
        )
        idx_ts_list[level_index] *= (
            torch.div(
                candidates % (_TRIT_RADIX ** (max_l - plane)),
                _TRIT_RADIX ** (max_l - 1 - plane),
                rounding_mode="floor",
            )
            == values
        )
        selected = idx_ts_list[level_index].nonzero(as_tuple=True)
        if partial:
            rows = pmfs_list[level_index].size(0)
            columns = pmfs_list[level_index].size(1) // _TRIT_RADIX
        else:
            rows = pmfs_list[level_index].size(0)
            columns = -1
        pmfs_list[level_index] = pmfs_list[level_index][selected].view(rows, columns)
        xpmfs_list[level_index] = xpmfs_list[level_index][selected].view(rows, columns)
        x2pmfs_list[level_index] = x2pmfs_list[level_index][selected].view(
            rows, columns
        )
        idx_ts_list[level_index] = idx_ts_list[level_index][selected].view(
            rows, columns
        )


def _partial_points(plane: int, max_l: int) -> int:
    if plane in {max_l, max_l - 1, max_l - 2}:
        fraction = 24 / 24
    elif plane == max_l - 3:
        fraction = 16 / 24
    elif plane in {max_l - 4, max_l - 5}:
        fraction = 8 / 24
    elif plane == max_l - 6:
        fraction = 3 / 48
    else:
        fraction = 1 / 48
    return math.ceil(_TRIT_PARTS_PER_LEVEL * fraction)


def _tritplane_stream_counts(max_l: int) -> list[int]:
    """Return the authored number of independently flushed streams per plane."""

    return [
        1 if plane < max_l - _TRIT_PARTIAL_LEVELS else _partial_points(plane, max_l)
        for plane in range(max_l)
    ]


def _tritplane_prefix_count(max_l: int) -> int:
    return sum(_tritplane_stream_counts(max_l))


def _group_tritplane_prefix(
    y_prefix_strings: list[bytes], max_l: int
) -> list[list[bytes]]:
    """Recover author plane groups from one cumulative flat string prefix."""

    if not y_prefix_strings:
        raise ValueError("DPICT requires at least one y entropy string.")
    groups: list[list[bytes]] = []
    cursor = 0
    for expected_count in _tritplane_stream_counts(max_l):
        remaining = len(y_prefix_strings) - cursor
        if remaining <= 0:
            break
        count = min(expected_count, remaining)
        groups.append(y_prefix_strings[cursor : cursor + count])
        cursor += count
        if count < expected_count:
            break
    if cursor != len(y_prefix_strings):
        raise RuntimeError("DPICT could not group the selected y string prefix.")
    return groups


def _distortion_rate_priority(
    pmfs_list: list[Tensor],
    xpmfs_list: list[Tensor],
    x2pmfs_list: list[Tensor],
    max_l: int,
    plane: int,
) -> tuple[list[Tensor], Tensor, list[Tensor]]:
    pmfs = pmfs_list[: plane + 1]
    xpmfs = xpmfs_list[: plane + 1]
    x2pmfs = x2pmfs_list[: plane + 1]
    means_old = [xp.sum(-1) / p.sum(-1) for xp, p in zip(xpmfs, pmfs)]
    distortions_old = [
        (x2p.sum(-1) - 2 * mean * xp.sum(-1) + mean.square() * p.sum(-1)) / p.sum(-1)
        for x2p, xp, p, mean in zip(x2pmfs, xpmfs, pmfs, means_old)
    ]
    suffix = _TRIT_RADIX ** (max_l - 1 - plane)
    conditional = [p.view(p.size(0), _TRIT_RADIX, suffix).sum(-1) for p in pmfs]
    conditional_x = [xp.view(xp.size(0), _TRIT_RADIX, suffix).sum(-1) for xp in xpmfs]
    conditional_x2 = [
        x2p.view(x2p.size(0), _TRIT_RADIX, suffix).sum(-1) for x2p in x2pmfs
    ]
    means_new = [xp / p for xp, p in zip(conditional_x, conditional)]
    distortions_new = [
        ((x2p - 2 * mean * xp + mean.square() * p) / full.sum(-1).view(-1, 1)).sum(-1)
        for x2p, xp, p, mean, full in zip(
            conditional_x2, conditional_x, conditional, means_new, pmfs
        )
    ]
    delta_distortion = [
        (new - old).clamp(max=0) for old, new in zip(distortions_old, distortions_new)
    ]
    normalized = [p / p.sum(-1).view(-1, 1) for p in conditional]
    delta_rate = [(-p * torch.log2(p)).sum(-1).clamp(min=0) for p in normalized]
    priority = torch.cat(
        [-(distortion / rate) for distortion, rate in zip(delta_distortion, delta_rate)]
    ).clamp(min=0)
    return normalized, priority, pmfs


def _reconstruct_trit_prefix(
    means_hat: Tensor,
    l_per_ele: Tensor,
    max_l: int,
    pmfs_list: list[Tensor],
    xpmfs_list: list[Tensor],
) -> Tensor:
    centers = [(_TRIT_RADIX ** (max_l - index)) // 2 for index in range(max_l)]
    reconstructions = [
        xp.sum(-1) / pmf.sum(-1) - center
        for xp, pmf, center in zip(xpmfs_list, pmfs_list, centers)
    ]
    y_hat = means_hat.clone().view(-1)
    flat_levels = l_per_ele.view(-1)
    for level_index, reconstruction in enumerate(reconstructions):
        y_hat[flat_levels == max_l - level_index] += reconstruction
    return y_hat.view_as(means_hat)


def _rans64_stream_bytes(
    cdfs: list[list[int]],
    symbols: list[int],
    *,
    offsets: list[int] | None = None,
    cdf_lengths: list[int] | None = None,
) -> int:
    """Predict a local rANS stream length without materializing its payload.

    This mirrors ``BufferedRansEncoder`` / ``rans64.h``: a 64-bit terminal
    state costs two words and each renormalization writes one 32-bit word. It
    also mirrors the standard encoder's 4-bit bypass syntax for an entropy
    bottleneck tail symbol. DPICT trit planes use the default offset and never
    enter that branch.
    """

    if len(cdfs) != len(symbols):
        raise ValueError("DPICT rANS CDF and symbol counts must agree.")
    if offsets is None:
        offsets = [-1] * len(symbols)
    if cdf_lengths is None:
        cdf_lengths = [len(cdf) for cdf in cdfs]
    if len(offsets) != len(symbols) or len(cdf_lengths) != len(symbols):
        raise ValueError("DPICT rANS CDF metadata and symbol counts must agree.")

    operations: list[tuple[int, int, int]] = []
    for cdf, symbol, offset, cdf_length in zip(cdfs, symbols, offsets, cdf_lengths):
        if not 2 <= cdf_length <= len(cdf):
            raise ValueError("DPICT rANS received an invalid CDF length.")
        max_value = cdf_length - 2
        value = int(symbol) - int(offset)
        raw_value = 0
        if value < 0:
            raw_value = -2 * value - 1
            value = max_value
        elif value >= max_value:
            raw_value = 2 * (value - max_value)
            value = max_value
        if not 0 <= value < cdf_length - 1:
            raise ValueError(f"DPICT symbol is outside the CDF: {symbol}")
        start = int(cdf[value])
        frequency = int(cdf[value + 1]) - start
        if frequency <= 0:
            raise ValueError("DPICT rANS received a non-positive frequency.")
        operations.append((16, start, frequency))

        if value == max_value:
            bypasses = 0
            while raw_value >> (bypasses * 4):
                bypasses += 1
            bypass_count = bypasses
            while bypass_count >= 15:
                operations.append((4, 15, 1))
                bypass_count -= 15
            operations.append((4, bypass_count, 1))
            for bypass_index in range(bypasses):
                operations.append((4, (raw_value >> (bypass_index * 4)) & 15, 1))

    state = 1 << 31  # RANS64_L
    words = 2  # Rans64EncFlush writes the terminal 64-bit state.
    for precision, start, frequency in reversed(operations):
        x_max = ((1 << (31 - precision)) << 32) * frequency
        if state >= x_max:
            words += 1
            state >>= 32
        if precision == 16:
            state = ((state // frequency) << 16) + (state % frequency) + start
        else:
            state = (state << precision) | start
    return words * 4


def _entropy_bottleneck_rans_bytes(
    entropy_bottleneck: EntropyBottleneck, inputs: Tensor
) -> int:
    """Predict one batch-one entropy-bottleneck ANS string from its syntax."""

    if inputs.size(0) != 1:
        raise ValueError("DPICT entropy-bottleneck coding supports batch size 1.")
    indexes = entropy_bottleneck._build_indexes(inputs.size()).to(inputs.device)
    medians = entropy_bottleneck._get_medians().detach()
    spatial_dims = len(inputs.size()) - 2
    medians = entropy_bottleneck._extend_ndims(medians, spatial_dims)
    medians = medians.expand(inputs.size(0), *([-1] * (spatial_dims + 1)))
    symbols = entropy_bottleneck.quantize(inputs, "symbols", medians)

    cdfs = entropy_bottleneck._quantized_cdf.tolist()
    cdf_lengths = entropy_bottleneck._cdf_length.reshape(-1).int().tolist()
    offsets = entropy_bottleneck._offset.reshape(-1).int().tolist()
    flat_indexes = indexes.reshape(-1).int().tolist()
    flat_symbols = symbols.reshape(-1).int().tolist()
    return _rans64_stream_bytes(
        [cdfs[index] for index in flat_indexes],
        flat_symbols,
        offsets=[offsets[index] for index in flat_indexes],
        cdf_lengths=[cdf_lengths[index] for index in flat_indexes],
    )


def _compress_tritplanes(
    y: Tensor, means_hat: Tensor, scales_hat: Tensor
) -> tuple[list[list[bytes]], list[float], list[int]]:
    """Encode fragments with continuous-PMF and exact-rANS rate diagnostics."""

    if y.size(0) != 1:
        raise ValueError("DPICT trit-plane coding supports batch size 1.")
    scales_hat, l_per_ele, max_l = _progressive_levels(scales_hat)
    device = y.device
    y_strings: list[list[bytes]] = [[] for _ in range(max_l)]
    likelihood_bits: list[float] = []
    rans_estimated_bytes: list[int] = []

    nary_tensor = torch.zeros((*y.shape, max_l), dtype=torch.int32, device=device)
    symbols = torch.round(y - means_hat).to(torch.int32) + torch.div(
        _TRIT_RADIX**l_per_ele, 2, rounding_mode="floor"
    )
    symbols = torch.clamp(
        symbols,
        min=torch.zeros_like(symbols),
        max=_TRIT_RADIX**l_per_ele - 1,
    )
    for level in range(1, max_l + 1):
        nary_tensor[..., level - 1] = torch.div(
            symbols,
            _TRIT_RADIX ** (max_l - level),
            rounding_mode="floor",
        )
        symbols = symbols % (_TRIT_RADIX ** (max_l - level))
    nary_tensor = nary_tensor.view(-1, max_l)

    pmfs_list, xpmfs_list, x2pmfs_list, idx_ts_list = _initial_trit_pmfs(
        scales_hat, l_per_ele, max_l
    )
    flat_levels = l_per_ele.view(-1)

    for plane in range(max_l):
        encoder = BufferedRansEncoder()
        if plane < max_l - _TRIT_PARTIAL_LEVELS:
            conditional = _conditional_ternary_pmfs(
                pmfs_list[: plane + 1], idx_ts_list[: plane + 1]
            )
            tail_mass = [
                torch.zeros((len(pmf), 1), device=device) + 1e-9 for pmf in conditional
            ]
            cdf_tensor = torch.cat(
                [
                    _pmf_to_cdf_tensor(pmf, tail)
                    for pmf, tail in zip(conditional, tail_mass)
                ],
                dim=0,
            )
            cdf = cdf_tensor.tolist()
            symbols_tensor = torch.cat(
                [
                    nary_tensor[flat_levels == max_l - level_index, plane]
                    - (_TRIT_RADIX // 2)
                    for level_index in range(plane + 1)
                ]
            )
            probabilities = torch.cat(conditional, dim=0)
            likelihood_bits.append(
                float(
                    (
                        -torch.log2(
                            probabilities.gather(1, (symbols_tensor + 1).view(-1, 1))
                        )
                    )
                    .sum()
                    .item()
                )
            )
            count = len(symbols_tensor)
            symbols_list = symbols_tensor.tolist()
            estimated_bytes = _rans64_stream_bytes(cdf, symbols_list)
            encoder.encode_with_indexes(
                symbols_list,
                list(range(count)),
                cdf,
                [_TRIT_RADIX + 2] * count,
                [-(_TRIT_RADIX // 2)] * count,
            )
            stream = encoder.flush()
            if len(stream) != estimated_bytes:
                raise RuntimeError(
                    "DPICT rANS length estimator diverged from BufferedRansEncoder: "
                    f"estimated={estimated_bytes}, actual={len(stream)}."
                )
            y_strings[plane].append(stream)
            rans_estimated_bytes.append(estimated_bytes)
            _update_after_complete_plane(
                nary_tensor,
                l_per_ele,
                max_l,
                plane,
                pmfs_list,
                xpmfs_list,
                x2pmfs_list,
                idx_ts_list,
                partial=False,
            )
            continue

        normalized, priority, _ = _distortion_rate_priority(
            pmfs_list, xpmfs_list, x2pmfs_list, max_l, plane
        )
        tail_mass = [
            torch.zeros((len(pmf), 1), device=device) + 1e-9 for pmf in normalized
        ]
        cdf_tensor = torch.cat(
            [_pmf_to_cdf_tensor(pmf, tail) for pmf, tail in zip(normalized, tail_mass)],
            dim=0,
        )
        order = torch.argsort(priority, descending=True)
        cdf = cdf_tensor[order].tolist()
        symbols_tensor = torch.cat(
            [
                nary_tensor[flat_levels == max_l - level_index, plane]
                - (_TRIT_RADIX // 2)
                for level_index in range(plane + 1)
            ]
        )
        ordered_symbols = symbols_tensor[order]
        ordered_probabilities = torch.cat(normalized, dim=0)[order]
        count = len(ordered_symbols)
        points = _partial_points(plane, max_l)
        slice_length = count // points
        for point in range(points):
            start = point * slice_length
            stop = None if point == points - 1 else (point + 1) * slice_length
            part_symbols = ordered_symbols[start:stop]
            part_probabilities = ordered_probabilities[start:stop]
            likelihood_bits.append(
                float(
                    (
                        -torch.log2(
                            part_probabilities.gather(1, (part_symbols + 1).view(-1, 1))
                        )
                    )
                    .sum()
                    .item()
                )
            )
            part_count = len(part_symbols)
            part_symbols_list = part_symbols.tolist()
            part_cdf = cdf[start:stop]
            estimated_bytes = _rans64_stream_bytes(part_cdf, part_symbols_list)
            encoder.encode_with_indexes(
                part_symbols_list,
                list(range(part_count)),
                part_cdf,
                [_TRIT_RADIX + 2] * part_count,
                [-(_TRIT_RADIX // 2)] * part_count,
            )
            stream = encoder.flush()
            if len(stream) != estimated_bytes:
                raise RuntimeError(
                    "DPICT rANS length estimator diverged from BufferedRansEncoder: "
                    f"estimated={estimated_bytes}, actual={len(stream)}."
                )
            y_strings[plane].append(stream)
            rans_estimated_bytes.append(estimated_bytes)
            if point != points - 1:
                encoder = BufferedRansEncoder()
        _update_after_complete_plane(
            nary_tensor,
            l_per_ele,
            max_l,
            plane,
            pmfs_list,
            xpmfs_list,
            x2pmfs_list,
            idx_ts_list,
            partial=True,
        )

    return y_strings, likelihood_bits, rans_estimated_bytes


def _decompress_tritplanes(
    y_strings: list[list[bytes]], means_hat: Tensor, scales_hat: Tensor
) -> Iterator[Tensor]:
    """Decode a complete or cumulative DPICT stream prefix low to high."""

    scales_hat, l_per_ele, max_l = _progressive_levels(scales_hat)
    if not y_strings or len(y_strings) > max_l:
        raise RuntimeError(
            "DPICT stream-level mismatch: "
            f"encoded={len(y_strings)}, decoder={max_l}."
        )
    device = means_hat.device
    nary_tensor = torch.zeros(
        (means_hat.numel(), max_l), dtype=torch.int32, device=device
    )
    pmfs_list, xpmfs_list, x2pmfs_list, idx_ts_list = _initial_trit_pmfs(
        scales_hat, l_per_ele, max_l
    )
    flat_levels = l_per_ele.view(-1)

    for plane, plane_strings in enumerate(y_strings):
        if plane < max_l - _TRIT_PARTIAL_LEVELS:
            if len(plane_strings) != 1:
                raise RuntimeError("DPICT complete trit-plane must have one stream.")
            decoder = RansDecoder()
            decoder.set_stream(plane_strings[0])
            conditional = _conditional_ternary_pmfs(
                pmfs_list[: plane + 1], idx_ts_list[: plane + 1]
            )
            tail_mass = [
                torch.zeros((len(pmf), 1), device=device) + 1e-9 for pmf in conditional
            ]
            cdf = torch.cat(
                [
                    _pmf_to_cdf_tensor(pmf, tail)
                    for pmf, tail in zip(conditional, tail_mass)
                ],
                dim=0,
            ).tolist()
            count = int((flat_levels >= max_l - plane).sum().item())
            offsets = [-(_TRIT_RADIX // 2)] * count
            values = decoder.decode_stream(
                list(range(count)), cdf, [_TRIT_RADIX + 2] * count, offsets
            )
            values_tensor = (
                torch.tensor(values, device=device)
                - torch.tensor(offsets, device=device)
            ).to(torch.int32)
            cursor = 0
            for level_index in range(plane + 1):
                mask = flat_levels == max_l - level_index
                length = int(mask.sum().item())
                nary_tensor[mask, plane] = values_tensor[cursor : cursor + length]
                cursor += length
            _update_after_complete_plane(
                nary_tensor,
                l_per_ele,
                max_l,
                plane,
                pmfs_list,
                xpmfs_list,
                x2pmfs_list,
                idx_ts_list,
                partial=False,
            )
            yield _reconstruct_trit_prefix(
                means_hat, l_per_ele, max_l, pmfs_list, xpmfs_list
            )
            continue

        normalized, priority, _ = _distortion_rate_priority(
            pmfs_list, xpmfs_list, x2pmfs_list, max_l, plane
        )
        tail_mass = [
            torch.zeros((len(pmf), 1), device=device) + 1e-9 for pmf in normalized
        ]
        cdf_tensor = torch.cat(
            [_pmf_to_cdf_tensor(pmf, tail) for pmf, tail in zip(normalized, tail_mass)],
            dim=0,
        )
        order = torch.argsort(priority, descending=True)
        cdf = cdf_tensor[order].tolist()
        count = int((flat_levels >= max_l - plane).sum().item())
        offsets = [-(_TRIT_RADIX // 2)] * count
        points = _partial_points(plane, max_l)
        if not 1 <= len(plane_strings) <= points:
            raise RuntimeError(
                "DPICT partial stream count mismatch: "
                f"encoded={len(plane_strings)}, expected at most {points}."
            )
        slice_length = count // points
        decoded_values: list[Tensor] = []
        inverse_order = torch.argsort(torch.argsort(priority, descending=True))

        for point, stream in enumerate(plane_strings):
            decoder = RansDecoder()
            decoder.set_stream(stream)
            start = point * slice_length
            is_last = point == points - 1
            stop = None if is_last else (point + 1) * slice_length
            part_count = count - start if is_last else slice_length
            part_offsets = offsets[start:stop]
            values = decoder.decode_stream(
                list(range(part_count)),
                cdf[start:stop],
                [_TRIT_RADIX + 2] * part_count,
                part_offsets,
            )
            values_tensor = (
                torch.tensor(values, device=device)
                - torch.tensor(part_offsets, device=device)
            ).to(torch.int32)
            decoded_values.append(values_tensor)

            if is_last:
                ordered_values = torch.cat(decoded_values)
                restored = ordered_values[inverse_order].to(torch.int32)
                cursor = 0
                for level_index in range(plane + 1):
                    mask = flat_levels == max_l - level_index
                    length = int(mask.sum().item())
                    nary_tensor[mask, plane] = restored[cursor : cursor + length]
                    cursor += length
                _update_after_complete_plane(
                    nary_tensor,
                    l_per_ele,
                    max_l,
                    plane,
                    pmfs_list,
                    xpmfs_list,
                    x2pmfs_list,
                    idx_ts_list,
                    partial=True,
                )
            else:
                known_values = torch.cat(decoded_values)
                unknown = torch.full(
                    (count - len(known_values),), -1, dtype=torch.int32, device=device
                )
                restored = torch.cat([known_values, unknown])[inverse_order].to(
                    torch.int32
                )
                cursor = 0
                for level_index in range(plane + 1):
                    mask = flat_levels == max_l - level_index
                    length = int(mask.sum().item())
                    nary_tensor[mask, plane] = restored[cursor : cursor + length]
                    cursor += length
                for level_index in range(plane + 1):
                    mask = flat_levels == max_l - level_index
                    known = nary_tensor[mask, plane] != -1
                    values_known = nary_tensor[mask, plane][known]
                    candidates = (
                        torch.arange(_TRIT_RADIX ** (max_l - plane), device=device)
                        .repeat(values_known.size(0), 1)
                        .to(torch.int32)
                    )
                    idx_ts_list[level_index][known] *= torch.div(
                        candidates % (_TRIT_RADIX ** (max_l - plane)),
                        _TRIT_RADIX ** (max_l - 1 - plane),
                        rounding_mode="floor",
                    ) == values_known.view(-1, 1)
                    pmfs_list[level_index][known] *= idx_ts_list[level_index][known]
                    xpmfs_list[level_index][known] *= idx_ts_list[level_index][known]
                    x2pmfs_list[level_index][known] *= idx_ts_list[level_index][known]
                nary_tensor[nary_tensor < 0] = 0

            yield _reconstruct_trit_prefix(
                means_hat, l_per_ele, max_l, pmfs_list, xpmfs_list
            )

        if len(plane_strings) < points:
            return
