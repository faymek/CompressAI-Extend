"""Minimal VMamba-v2 blocks required by the released MambaIC checkpoint.

The author model uses only VMamba's ``selective_scan_cuda_core`` entry point.
It is deliberately imported lazily so importing the MambaIC model does not
make the optional CUDA extension a base CompressAI dependency.
"""

from __future__ import annotations

import math

from functools import partial
from typing import Any, Callable

import torch
import torch.nn as nn


def conv(in_channels: int, out_channels: int, kernel_size: int = 5, stride: int = 2):
    """Return the source-compatible strided convolution."""
    return nn.Conv2d(
        in_channels,
        out_channels,
        kernel_size=kernel_size,
        stride=stride,
        padding=kernel_size // 2,
    )


def deconv(in_channels: int, out_channels: int, kernel_size: int = 5, stride: int = 2):
    """Return the source-compatible transposed convolution."""
    return nn.ConvTranspose2d(
        in_channels,
        out_channels,
        kernel_size=kernel_size,
        stride=stride,
        output_padding=stride - 1,
        padding=kernel_size // 2,
    )


class DropPath(nn.Module):
    """Small native replacement for ``timm.layers.DropPath``.

    MambaIC inference runs in evaluation mode, where this is an identity. The
    training branch is retained so the source module semantics stay sensible.
    """

    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return value
        keep_prob = 1.0 - self.drop_prob
        shape = (value.shape[0],) + (1,) * (value.ndim - 1)
        random_tensor = keep_prob + torch.rand(
            shape, dtype=value.dtype, device=value.device
        )
        random_tensor.floor_()
        return value.div(keep_prob) * random_tensor


def _require_selective_scan_core():
    try:
        import selective_scan_cuda_core
    except ModuleNotFoundError as error:
        raise ModuleNotFoundError(
            "MambaIC requires VMamba's selective_scan_cuda_core extension. "
            "Install and run this card with the isolated 'lic-mambaic' UV "
            "group (for example: uv run --group eval --group lic-mambaic ...)."
        ) from error
    return selective_scan_cuda_core


class _SelectiveScanCore(torch.autograd.Function):
    """Autograd adapter for the exact VMamba ``core`` CUDA ABI."""

    @staticmethod
    @torch.amp.custom_fwd(device_type="cuda")
    def forward(
        ctx,
        u: torch.Tensor,
        delta: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        c: torch.Tensor,
        d: torch.Tensor | None = None,
        delta_bias: torch.Tensor | None = None,
        delta_softplus: bool = False,
    ) -> torch.Tensor:
        extension = _require_selective_scan_core()
        ctx.delta_softplus = delta_softplus
        output, scan_state, *_ = extension.fwd(
            u, delta, a, b, c, d, delta_bias, delta_softplus, 1
        )
        ctx.save_for_backward(u, delta, a, b, c, d, delta_bias, scan_state)
        return output

    @staticmethod
    @torch.amp.custom_bwd(device_type="cuda")
    def backward(ctx, grad_output: torch.Tensor):
        u, delta, a, b, c, d, delta_bias, scan_state = ctx.saved_tensors
        if grad_output.stride(-1) != 1:
            grad_output = grad_output.contiguous()
        extension = _require_selective_scan_core()
        gradients = extension.bwd(
            u,
            delta,
            a,
            b,
            c,
            d,
            delta_bias,
            grad_output,
            scan_state,
            ctx.delta_softplus,
            1,
        )
        du, ddelta, da, db, dc, dd, ddelta_bias, *_ = gradients
        return du, ddelta, da, db, dc, dd, ddelta_bias, None


class _CrossScan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = value.shape
        ctx.shape = (batch, channels, height, width)
        scans = value.new_empty((batch, 4, channels, height * width))
        scans[:, 0] = value.flatten(2, 3)
        scans[:, 1] = value.transpose(2, 3).flatten(2, 3)
        scans[:, 2:4] = torch.flip(scans[:, 0:2], dims=[-1])
        return scans

    @staticmethod
    def backward(ctx, gradients: torch.Tensor) -> torch.Tensor:
        batch, _, height, width = ctx.shape
        length = height * width
        gradients = gradients[:, 0:2] + gradients[:, 2:4].flip(dims=[-1]).view(
            batch, 2, -1, length
        )
        output = gradients[:, 0] + gradients[:, 1].view(
            batch, -1, width, height
        ).transpose(2, 3).contiguous().view(batch, -1, length)
        return output.view(batch, -1, height, width)


def _cross_selective_scan(
    value: torch.Tensor,
    x_proj_weight: torch.Tensor,
    dt_projs_weight: torch.Tensor,
    dt_projs_bias: torch.Tensor,
    a_logs: torch.Tensor,
    ds: torch.Tensor,
    out_norm: nn.Module,
) -> torch.Tensor:
    """Run the source-v2 directional scan without materializing four full scans.

    VMamba's four directions are independent after the source's grouped
    projections and until the final cross merge.  The source evaluates all
    recurrences as one kernel call, which needs four large scan states at
    once. MambaIC's CLIC images can exceed a 24 GiB device under that schedule.
    Keep the grouped projections on their source path, then call the exact
    ``core`` ABI once per direction so each recurrence state is released before
    the next one is constructed.
    """
    batch, _, height, width = value.shape
    _, state_size = a_logs.shape
    groups, inner_size, dt_rank = dt_projs_weight.shape
    length = height * width
    if groups != 4:
        raise ValueError("MambaIC compatibility requires four VMamba scan directions.")
    as_ = -torch.exp(a_logs.to(torch.float))
    ds = ds.to(torch.float)
    delta_bias = dt_projs_bias.view(-1).to(torch.float)

    scans = _CrossScan.apply(value)
    projected = torch.einsum("b k d l, k c d -> b k c l", scans, x_proj_weight)
    dt_inputs, b_values, c_values = torch.split(
        projected, [dt_rank, state_size, state_size], dim=2
    )
    dts = torch.einsum("b k r l, k d r -> b k d l", dt_inputs, dt_projs_weight)
    b_values = b_values.contiguous()
    c_values = c_values.contiguous()
    del projected, dt_inputs

    def run_direction(index: int) -> torch.Tensor:
        offset = index * inner_size
        return _SelectiveScanCore.apply(
            scans[:, index].to(torch.float),
            dts[:, index].contiguous().to(torch.float),
            as_[offset : offset + inner_size],
            b_values[:, index : index + 1].to(torch.float),
            c_values[:, index : index + 1].to(torch.float),
            ds[offset : offset + inner_size],
            delta_bias[offset : offset + inner_size],
            True,
        )

    rows = run_direction(0)
    rows = rows + run_direction(2).flip(dims=[-1])
    columns = run_direction(1)
    columns = columns + run_direction(3).flip(dims=[-1])
    merged = rows + columns.view(batch, -1, width, height).transpose(
        2, 3
    ).contiguous().view(batch, inner_size, length)
    merged = merged.transpose(1, 2).contiguous()
    return out_norm(merged).view(batch, height, width, -1).to(value.dtype)


class SS2D(nn.Module):
    """The released MambaIC's VMamba-v2 selective-scan block only."""

    def __init__(
        self,
        d_model: int = 96,
        d_state: int = 16,
        ssm_ratio: float = 2.0,
        dt_rank: int | str = "auto",
        act_layer: type[nn.Module] = nn.SiLU,
        d_conv: int = 3,
        conv_bias: bool = True,
        dropout: float = 0.0,
        bias: bool = False,
        dt_min: float = 0.001,
        dt_max: float = 0.1,
        dt_init: str = "random",
        dt_scale: float = 1.0,
        dt_init_floor: float = 1e-4,
        initialize: str = "v0",
        forward_type: str = "v2",
        **_: Any,
    ) -> None:
        super().__init__()
        if forward_type != "v2":
            raise ValueError(
                "MambaIC compatibility supports only VMamba forward_type='v2'."
            )
        if initialize != "v0":
            raise ValueError(
                "MambaIC compatibility supports only VMamba initialize='v0'."
            )
        if d_conv <= 1:
            raise ValueError(
                "MambaIC's released checkpoint requires the depthwise 3x3 scan convolution."
            )

        inner_size = int(ssm_ratio * d_model)
        rank = math.ceil(d_model / 16) if dt_rank == "auto" else int(dt_rank)
        groups = 4
        self.d_conv = d_conv
        self.in_proj = nn.Linear(d_model, inner_size * 2, bias=bias)
        self.act = act_layer()
        self.conv2d = nn.Conv2d(
            inner_size,
            inner_size,
            groups=inner_size,
            bias=conv_bias,
            kernel_size=d_conv,
            padding=(d_conv - 1) // 2,
        )
        self.out_norm = nn.LayerNorm(inner_size)
        self.x_proj_weight = nn.Parameter(
            torch.stack(
                [
                    nn.Linear(inner_size, rank + d_state * 2, bias=False).weight
                    for _ in range(groups)
                ],
                dim=0,
            )
        )
        self.out_proj = nn.Linear(inner_size, d_model, bias=bias)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        dt_projections = [
            self._dt_init(
                rank,
                inner_size,
                dt_scale,
                dt_init,
                dt_min,
                dt_max,
                dt_init_floor,
            )
            for _ in range(groups)
        ]
        self.dt_projs_weight = nn.Parameter(
            torch.stack([projection.weight for projection in dt_projections], dim=0)
        )
        self.dt_projs_bias = nn.Parameter(
            torch.stack([projection.bias for projection in dt_projections], dim=0)
        )
        self.A_logs = self._a_log_init(d_state, inner_size, copies=groups)
        self.Ds = self._d_init(inner_size, copies=groups)

    @staticmethod
    def _dt_init(
        rank: int,
        inner_size: int,
        dt_scale: float,
        dt_init: str,
        dt_min: float,
        dt_max: float,
        dt_init_floor: float,
    ) -> nn.Linear:
        projection = nn.Linear(rank, inner_size, bias=True)
        std = rank**-0.5 * dt_scale
        if dt_init == "constant":
            nn.init.constant_(projection.weight, std)
        elif dt_init == "random":
            nn.init.uniform_(projection.weight, -std, std)
        else:
            raise NotImplementedError(f"Unsupported dt initialization {dt_init!r}.")
        dt = torch.exp(
            torch.rand(inner_size) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        inverse_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            projection.bias.copy_(inverse_dt)
        return projection

    @staticmethod
    def _a_log_init(d_state: int, inner_size: int, copies: int) -> nn.Parameter:
        values = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(inner_size, 1)
        values = torch.log(values).unsqueeze(0).repeat(copies, 1, 1).flatten(0, 1)
        parameter = nn.Parameter(values)
        parameter._no_weight_decay = True
        return parameter

    @staticmethod
    def _d_init(inner_size: int, copies: int) -> nn.Parameter:
        values = torch.ones(inner_size).unsqueeze(0).repeat(copies, 1).flatten()
        parameter = nn.Parameter(values)
        parameter._no_weight_decay = True
        return parameter

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        value, gate = self.in_proj(value).chunk(2, dim=-1)
        gate = self.act(gate)
        value = value.permute(0, 3, 1, 2).contiguous()
        value = self.act(self.conv2d(value))
        value = _cross_selective_scan(
            value,
            self.x_proj_weight,
            self.dt_projs_weight,
            self.dt_projs_bias,
            self.A_logs,
            self.Ds,
            self.out_norm,
        )
        return self.dropout(self.out_proj(value * gate))


class VSSBlock(nn.Module):
    """NCHW wrapper preserving the MambaIC VSS state-dict namespace."""

    def __init__(
        self,
        hidden_dim: int,
        drop_path: float = 0.0,
        norm_layer: Callable[..., nn.Module] = partial(nn.LayerNorm, eps=1e-6),
        ssm_d_state: int = 16,
        ssm_ratio: float = 2.0,
        ssm_dt_rank: int | str = "auto",
        ssm_act_layer: type[nn.Module] = nn.SiLU,
        ssm_conv: int = 3,
        ssm_conv_bias: bool = True,
        ssm_drop_rate: float = 0.0,
        ssm_init: str = "v0",
        forward_type: str = "v2",
        use_checkpoint: bool = False,
        post_norm: bool = False,
        **_: Any,
    ) -> None:
        super().__init__()
        if use_checkpoint:
            raise ValueError(
                "MambaIC compatibility is inference-only and does not support checkpointed VSS blocks."
            )
        self.post_norm = post_norm
        self.norm = norm_layer(hidden_dim)
        self.op = SS2D(
            d_model=hidden_dim,
            d_state=ssm_d_state,
            ssm_ratio=ssm_ratio,
            dt_rank=ssm_dt_rank,
            act_layer=ssm_act_layer,
            d_conv=ssm_conv,
            conv_bias=ssm_conv_bias,
            dropout=ssm_drop_rate,
            initialize=ssm_init,
            forward_type=forward_type,
        )
        self.drop_path = DropPath(drop_path)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        value = value.permute(0, 2, 3, 1)
        if self.post_norm:
            value = value + self.drop_path(self.norm(self.op(value)))
        else:
            value = value + self.drop_path(self.op(self.norm(value)))
        return value.permute(0, 3, 1, 2)
