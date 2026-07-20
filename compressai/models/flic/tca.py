"""Transformer channel-autoregressive prior used by the FLIC checkpoints."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from einops import rearrange
from torch import Tensor, nn


def _grouped_conv_slice(layer: nn.Conv2d, inputs: Tensor, group: int) -> Tensor:
    """Apply one independent group of a grouped convolution.

    FLIC's autoregressive mask makes each channel group depend only on its
    predecessors. Applying a single group lets the decoder reuse predecessor
    keys and values rather than re-running the complete TCA stack per slice.
    """

    if not 0 <= group < layer.groups:
        raise ValueError(f"Invalid grouped-convolution index: {group}.")
    input_channels = layer.in_channels // layer.groups
    output_channels = layer.out_channels // layer.groups
    output_start = group * output_channels
    weight = layer.weight[output_start : output_start + output_channels]
    bias = (
        None
        if layer.bias is None
        else layer.bias[output_start : output_start + output_channels]
    )
    if inputs.size(1) != input_channels:
        raise ValueError(
            "Incremental FLIC group has incompatible channels: "
            f"expected {input_channels}, received {inputs.size(1)}."
        )
    return F.conv2d(
        inputs,
        weight,
        bias,
        stride=layer.stride,
        padding=layer.padding,
        dilation=layer.dilation,
        groups=1,
    )


def _depthwise_conv_slice(
    layer: nn.Conv2d, inputs: Tensor, group: int, slices: int
) -> Tensor:
    """Apply the channels belonging to one FLIC slice of a depthwise conv."""

    if layer.groups != layer.in_channels or layer.out_channels != layer.in_channels:
        raise ValueError("Expected a depthwise convolution with multiplier one.")
    channels = layer.in_channels // slices
    start = group * channels
    weight = layer.weight[start : start + channels]
    bias = None if layer.bias is None else layer.bias[start : start + channels]
    return F.conv2d(
        inputs,
        weight,
        bias,
        stride=layer.stride,
        padding=layer.padding,
        dilation=layer.dilation,
        groups=channels,
    )


def _group_norm_slice(layer: nn.GroupNorm, inputs: Tensor, group: int) -> Tensor:
    """Evaluate one independent GroupNorm group with the original parameters."""

    channels = layer.num_channels // layer.num_groups
    start = group * channels
    weight = None if layer.weight is None else layer.weight[start : start + channels]
    bias = None if layer.bias is None else layer.bias[start : start + channels]
    return F.group_norm(inputs, 1, weight=weight, bias=bias, eps=layer.eps)


class MaskedSliceChannelAttention(nn.Module):
    def __init__(self, dim: int, slices: int = 12, num_heads: int = 8) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        self.proj = nn.Conv2d(dim, dim, 1, 1, 0, groups=slices)

    def forward(
        self, q: Tensor, k: Tensor, v: Tensor, height: int, width: int, mask: Tensor
    ) -> Tensor:
        batch, tokens, channels = q.shape
        q = q.view(batch, tokens, channels // self.num_heads, self.num_heads)
        k = k.view(batch, tokens, channels // self.num_heads, self.num_heads)
        v = v.view(batch, tokens, channels // self.num_heads, self.num_heads)
        q = q.permute(0, 3, 2, 1).contiguous() * self.scale
        k = k.permute(0, 3, 2, 1).contiguous()
        v = v.permute(0, 3, 2, 1).contiguous()
        attention = q @ k.transpose(-2, -1)
        attention = attention.masked_fill_(mask, float("-inf")).softmax(dim=-1)
        outputs = attention @ v
        outputs = outputs.permute(0, 3, 2, 1).reshape(batch, tokens, channels)
        outputs = (
            outputs.permute(0, 2, 1).contiguous().view(batch, channels, height, width)
        )
        return self.proj(outputs)


class Mlp(nn.Module):
    def __init__(
        self,
        in_features: int,
        hidden_features: int | None = None,
        out_features: int | None = None,
        slices: int = 12,
        act_layer: type[nn.Module] = nn.GELU,
    ) -> None:
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Conv2d(in_features, hidden_features, 1, 1, 0, groups=slices)
        self.act = act_layer()
        self.fc2 = nn.Conv2d(hidden_features, out_features, 1, 1, 0, groups=slices)

    def forward(self, inputs: Tensor) -> Tensor:
        return self.fc2(self.act(self.fc1(inputs)))


class ConvPosEnc(nn.Module):
    def __init__(self, dim: int, k: int = 3, slices: int = 12) -> None:
        super().__init__()
        self.proj = nn.Conv2d(dim, dim, k, 1, k // 2, groups=dim)
        self.norm = nn.GroupNorm(slices, dim)
        self.activation = nn.GELU()

    def forward(self, inputs: Tensor) -> Tensor:
        return inputs + self.activation(self.norm(self.proj(inputs)))


class _BlockCache:
    def __init__(self) -> None:
        self.keys: list[Tensor] = []
        self.values: list[Tensor] = []


class TCAIncrementalState:
    """Ephemeral cache for one image's causal TCA decoder traversal."""

    def __init__(self, start_token: Tensor, layer_count: int) -> None:
        self.start_token = start_token
        self.block_caches = [_BlockCache() for _ in range(layer_count)]
        self.next_group = 0


class TCA_Block(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 16,
        slices: int = 12,
        mlp_ratio: float = 1.0,
        qkv_bias: bool = False,
        drop_path: float = 0.0,
        act_layer: type[nn.Module] = nn.GELU,
        norm_layer: type[nn.Module] = nn.LayerNorm,
        ffn: bool = True,
        cpe_act: bool = False,
    ) -> None:
        del drop_path, norm_layer, cpe_act
        super().__init__()
        self.q1 = nn.Conv2d(dim, dim, 1, 1, 0, groups=slices)
        self.k1 = nn.Conv2d(dim, dim, 1, 1, 0, groups=slices)
        self.v1 = nn.Conv2d(dim, dim, 1, 1, 0, groups=slices)
        self.num_heads = num_heads
        self.norm1 = nn.GroupNorm(slices, dim)
        self.norm2 = nn.GroupNorm(slices, dim)
        self.slices = slices
        self.window_size = 8
        self.cpe = nn.ModuleList([ConvPosEnc(dim=dim, slices=slices, k=3)])
        self.ffn = ffn
        self.attn = MaskedSliceChannelAttention(dim, slices=slices, num_heads=num_heads)
        self.mlp = Mlp(
            in_features=dim,
            slices=slices,
            hidden_features=int(dim * mlp_ratio),
            act_layer=act_layer,
        )
        self.mask = self.generate_mask(dim)

    def generate_mask(self, dim: int) -> Tensor:
        head_dim = dim // self.num_heads
        mask = torch.zeros(1, head_dim, head_dim, dtype=torch.bool)
        for index in range(self.slices - 1):
            mask[
                :,
                : (index + 1) * head_dim // self.slices,
                (index + 1) * head_dim // self.slices : (index + 2)
                * head_dim
                // self.slices,
            ] = True
        return mask

    def forward(self, inputs: Tensor) -> Tensor:
        target = inputs
        windows = rearrange(
            inputs,
            "b c (w1 p1) (w2 p2) -> (b w1 w2) c p1 p2",
            p1=self.window_size,
            p2=self.window_size,
        )
        batch_windows, channels, window_h, window_w = windows.shape
        del batch_windows, channels
        windows = self.norm1(windows)
        windows = self.cpe[0](windows)
        q = self.q1(windows).flatten(2).permute(0, 2, 1)
        k = self.k1(windows).flatten(2).permute(0, 2, 1)
        v = self.v1(windows).flatten(2).permute(0, 2, 1)
        attended = self.attn(q, k, v, window_h, window_w, self.mask.to(q.device))
        attended = rearrange(
            attended,
            "(b w1 w2) c p1 p2 -> b c (w1 p1) (w2 p2)",
            w1=inputs.size(-2) // self.window_size,
            w2=inputs.size(-1) // self.window_size,
        )
        target = target + attended
        return target + self.mlp(self.norm2(target))

    def _as_head_channels(self, inputs: Tensor) -> Tensor:
        batch, channels, height, width = inputs.shape
        return (
            inputs.flatten(2)
            .permute(0, 2, 1)
            .reshape(batch, height * width, channels // self.num_heads, self.num_heads)
            .permute(0, 3, 2, 1)
            .contiguous()
        )

    def _from_head_channels(self, inputs: Tensor, height: int, width: int) -> Tensor:
        batch, _, channels_per_head, tokens = inputs.shape
        channels = channels_per_head * self.num_heads
        return (
            inputs.permute(0, 3, 2, 1)
            .reshape(batch, tokens, channels)
            .permute(0, 2, 1)
            .contiguous()
            .view(batch, channels, height, width)
        )

    def _cpe_group(self, inputs: Tensor, group: int) -> Tensor:
        cpe = self.cpe[0]
        features = _depthwise_conv_slice(cpe.proj, inputs, group, self.slices)
        features = _group_norm_slice(cpe.norm, features, group)
        return inputs + cpe.activation(features)

    def _mlp_group(self, inputs: Tensor, group: int) -> Tensor:
        hidden = _grouped_conv_slice(self.mlp.fc1, inputs, group)
        hidden = self.mlp.act(hidden)
        return _grouped_conv_slice(self.mlp.fc2, hidden, group)

    def forward_group(self, inputs: Tensor, group: int, cache: _BlockCache) -> Tensor:
        """Compute one causal group while retaining only predecessor KV pairs."""

        target = inputs
        windows = rearrange(
            inputs,
            "b c (w1 p1) (w2 p2) -> (b w1 w2) c p1 p2",
            p1=self.window_size,
            p2=self.window_size,
        )
        height, width = windows.shape[-2:]
        windows = _group_norm_slice(self.norm1, windows, group)
        windows = self._cpe_group(windows, group)

        q = self._as_head_channels(_grouped_conv_slice(self.q1, windows, group))
        k = self._as_head_channels(_grouped_conv_slice(self.k1, windows, group))
        v = self._as_head_channels(_grouped_conv_slice(self.v1, windows, group))
        cache.keys.append(k)
        cache.values.append(v)
        keys = torch.cat(cache.keys, dim=2)
        values = torch.cat(cache.values, dim=2)
        attention = (q * self.attn.scale) @ keys.transpose(-2, -1)
        attended = attention.softmax(dim=-1) @ values
        attended = self._from_head_channels(attended, height, width)
        attended = _grouped_conv_slice(self.attn.proj, attended, group)
        attended = rearrange(
            attended,
            "(b w1 w2) c p1 p2 -> b c (w1 p1) (w2 p2)",
            w1=inputs.size(-2) // self.window_size,
            w2=inputs.size(-1) // self.window_size,
        )
        target = target + attended
        return target + self._mlp_group(
            _group_norm_slice(self.norm2, target, group), group
        )


class TCA(nn.Module):
    def __init__(
        self,
        dim: int = 192,
        depth: int = 4,
        ratio: int = 4,
        slices: int = 12,
        drop_path_rate: float = 0.3,
    ) -> None:
        del drop_path_rate
        super().__init__()
        if dim % slices:
            raise ValueError("FLIC TCA dimension must be divisible by slices.")
        self.num_layers = depth
        self.slices = slices
        self.start_token = nn.Parameter(torch.zeros(1, dim // slices, 1, 1))
        self.lift = nn.Conv2d(dim, dim * ratio, 3, 1, 1, groups=slices)
        self.start_token_from_hyperprior = nn.Conv2d(dim * 2, dim // slices, 3, 1, 1)
        self.dim = dim
        self.layers = nn.ModuleList(
            [TCA_Block(dim=dim * ratio, slices=slices) for _ in range(depth)]
        )

    def forward(self, hyper: Tensor, y: Tensor) -> Tensor:
        channels = y.size(1)
        start_token = self.start_token_from_hyperprior(hyper)
        outputs = self.lift(
            torch.cat((start_token, y[:, : -channels // self.slices]), 1)
        )
        for layer in self.layers:
            outputs = layer(outputs)
        return outputs

    def begin_incremental(self, hyper: Tensor) -> TCAIncrementalState:
        return TCAIncrementalState(
            self.start_token_from_hyperprior(hyper), len(self.layers)
        )

    def advance_incremental(
        self, state: TCAIncrementalState, previous_slice: Tensor | None
    ) -> Tensor:
        group = state.next_group
        if group >= self.slices:
            raise RuntimeError("FLIC incremental TCA already consumed all slices.")
        if group == 0:
            if previous_slice is not None:
                raise ValueError("The first FLIC slice must not have a predecessor.")
            inputs = state.start_token
        else:
            if previous_slice is None:
                raise ValueError("A FLIC slice requires its decoded predecessor.")
            inputs = previous_slice
        outputs = _grouped_conv_slice(self.lift, inputs, group)
        for layer, cache in zip(self.layers, state.block_caches, strict=True):
            outputs = layer.forward_group(outputs, group, cache)
        state.next_group += 1
        return outputs


class TCAEntropyIncrementalState:
    def __init__(self, tca: TCAIncrementalState, hyper: Tensor) -> None:
        self.tca = tca
        self.hyper = hyper


class TCA_EntropyModel(nn.Module):
    def __init__(
        self, dim: int = 192, depth: int = 4, ratio: int = 4, slices: int = 12
    ):
        super().__init__()
        self.slices = slices
        self.ratio = ratio
        self.TCA = TCA(dim=dim, slices=slices, depth=depth, ratio=ratio)
        self.hyper_trans = nn.Linear(dim * 2, dim * 2)
        self.entropy_parameters_net = nn.Sequential(
            nn.Conv2d(dim * (ratio + 2), dim * ratio // 2, 3, 1, 1, groups=slices),
            nn.GELU(),
            nn.Conv2d(dim * ratio // 2, dim * 3, 3, 1, 1, groups=slices),
            nn.GELU(),
            nn.Conv2d(dim * 3, dim * 3, 3, 1, 1, groups=slices),
        )

    def forward(self, hyper: Tensor, y: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        batch, channels, height, width = y.shape
        hyper1 = (
            self.hyper_trans(hyper.flatten(2).permute(0, 2, 1))
            .permute(0, 2, 1)
            .view(batch, channels, -1, height, width)
        )
        outputs = self.TCA(hyper, y).view(batch, channels, -1, height, width)
        outputs = torch.cat((outputs, hyper1), 2).view(
            batch, channels * (self.ratio + 2), height, width
        )
        outputs = self.entropy_parameters_net(outputs).view(
            batch, channels, 3, height, width
        )
        return (
            outputs[:, :, 0].contiguous(),
            outputs[:, :, 1].contiguous(),
            outputs[:, :, 2].contiguous(),
        )

    def begin_incremental(self, hyper: Tensor) -> TCAEntropyIncrementalState:
        batch, hyper_channels, height, width = hyper.shape
        channels = hyper_channels // 2
        transformed = (
            self.hyper_trans(hyper.flatten(2).permute(0, 2, 1))
            .permute(0, 2, 1)
            .view(batch, channels, 2, height, width)
        )
        return TCAEntropyIncrementalState(
            self.TCA.begin_incremental(hyper), transformed
        )

    def _entropy_group(self, inputs: Tensor, group: int) -> Tensor:
        outputs = _grouped_conv_slice(self.entropy_parameters_net[0], inputs, group)
        outputs = self.entropy_parameters_net[1](outputs)
        outputs = _grouped_conv_slice(self.entropy_parameters_net[2], outputs, group)
        outputs = self.entropy_parameters_net[3](outputs)
        return _grouped_conv_slice(self.entropy_parameters_net[4], outputs, group)

    def advance_incremental(
        self, state: TCAEntropyIncrementalState, previous_slice: Tensor | None
    ) -> tuple[Tensor, Tensor, Tensor]:
        group = state.tca.next_group
        outputs = self.TCA.advance_incremental(state.tca, previous_slice)
        batch, _, height, width = outputs.shape
        channels_per_slice = self.TCA.dim // self.slices
        outputs = outputs.view(batch, channels_per_slice, self.ratio, height, width)
        hyper = state.hyper[
            :, group * channels_per_slice : (group + 1) * channels_per_slice
        ]
        entropy_inputs = torch.cat((outputs, hyper), 2).reshape(
            batch, channels_per_slice * (self.ratio + 2), height, width
        )
        parameters = self._entropy_group(entropy_inputs, group).view(
            batch, channels_per_slice, 3, height, width
        )
        return (
            parameters[:, :, 0].contiguous(),
            parameters[:, :, 1].contiguous(),
            parameters[:, :, 2].contiguous(),
        )
