"""
Unified Point Transformer V3
Integrates:
1. Adaptive Z-Serialization (from model.py)
2. OA-Pooling & OA-Unpooling (from ap_model.py)

Modified by Gemini to allow toggling modules via parameters.
"""

from __future__ import annotations

import sys
from functools import partial
from contextlib import contextmanager
from addict import Dict
import math
import warnings
import torch
import torch.nn as nn
import spconv.pytorch as spconv
import torch_scatter
from timm.models.layers import DropPath
from collections import OrderedDict
from spconv.pytorch import ConvAlgo
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint

try:
    import flash_attn
except ImportError:
    flash_attn = None

from .serialization import encode


# ---------------------------------------------------------------------------- #
#                               Helper Functions                               #
# ---------------------------------------------------------------------------- #

@torch.inference_mode()
def offset2bincount(offset):
    return torch.diff(
        offset, prepend=torch.tensor([0], device=offset.device, dtype=torch.long)
    )


@torch.inference_mode()
def offset2batch(offset):
    bincount = offset2bincount(offset)
    return torch.arange(
        len(bincount), device=offset.device, dtype=torch.long
    ).repeat_interleave(bincount)


@torch.inference_mode()
def batch2offset(batch):
    return torch.cumsum(batch.bincount(), dim=0).long()


# 2026/3/12/19:05 增加 NaN/Inf 调试辅助函数，统一输出 attention 各阶段张量统计并支持 Flash 路径回退。
class AttentionDebugError(FloatingPointError):
    pass


def _tensor_debug_stats(x: torch.Tensor):
    if not torch.is_tensor(x):
        return dict(shape="non-tensor", dtype=type(x).__name__, max_abs=float("nan"), mean_abs=float("nan"))

    x_detached = x.detach()
    shape = tuple(x_detached.shape)
    dtype = str(x_detached.dtype).replace("torch.", "")

    if x_detached.numel() == 0:
        return dict(shape=shape, dtype=dtype, max_abs=0.0, mean_abs=0.0)

    finite_mask = torch.isfinite(x_detached)
    if finite_mask.any():
        finite_vals = x_detached[finite_mask]
        max_abs = float(finite_vals.abs().max().item())
        mean_abs = float(finite_vals.abs().mean().item())
    else:
        max_abs = float("inf")
        mean_abs = float("inf")

    return dict(shape=shape, dtype=dtype, max_abs=max_abs, mean_abs=mean_abs)


def _raise_if_non_finite(x: torch.Tensor, module_name: str, stage: str, **context):
    if bool(torch.isfinite(x).all().item()):
        return

    stats = _tensor_debug_stats(x)
    extra = ", ".join(f"{k}={v}" for k, v in context.items())
    raise AttentionDebugError(
        f"[{module_name}] non-finite detected at {stage} | "
        f"shape={stats['shape']} dtype={stats['dtype']} "
        f"max_abs={stats['max_abs']:.6g} mean_abs={stats['mean_abs']:.6g}"
        + (f" | {extra}" if extra else "")
    )


def _maybe_clip_tensor(x: torch.Tensor, clip_value):
    if clip_value is None:
        return x
    clip_value = float(clip_value)
    return x.clamp(min=-clip_value, max=clip_value)


# ---------------------------------------------------------------------------- #
#                               Data Structures                                #
# ---------------------------------------------------------------------------- #

class Point(Dict):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if "batch" not in self.keys() and "offset" in self.keys():
            self["batch"] = offset2batch(self.offset)
        elif "offset" not in self.keys() and "batch" in self.keys():
            self["offset"] = batch2offset(self.batch)

    def serialization(self, order="z", depth=None, shuffle_orders=False):
        assert "batch" in self.keys()
        if "grid_coord" not in self.keys():
            assert {"grid_size", "coord"}.issubset(self.keys())
            self["grid_coord"] = torch.div(
                self.coord - self.coord.min(0)[0],
                self.grid_size,
                rounding_mode="trunc",
            ).int()

        if depth is None:
            depth = int(self.grid_coord.max()).bit_length()
        self["serialized_depth"] = depth
        assert depth * 3 + len(self.offset).bit_length() <= 63
        assert depth <= 16

        # Use standard grid_coord only
        code = [
            encode(self.grid_coord, self.batch, depth, order=order_)
            for order_ in order
        ]
        code = torch.stack(code)
        order = torch.argsort(code)
        inverse = torch.zeros_like(order).scatter_(
            dim=1,
            index=order,
            src=torch.arange(0, code.shape[1], device=order.device).repeat(
                code.shape[0], 1
            ),
        )

        if shuffle_orders:
            perm = torch.randperm(code.shape[0], device=code.device)
            code = code[perm]
            order = order[perm]
            inverse = inverse[perm]

        self["serialized_code"] = code
        self["serialized_order"] = order
        self["serialized_inverse"] = inverse

    def sparsify(self, pad=96):
        assert {"feat", "batch"}.issubset(self.keys())
        if "grid_coord" not in self.keys():
            assert {"grid_size", "coord"}.issubset(self.keys())
            self["grid_coord"] = torch.div(
                self.coord - self.coord.min(0)[0],
                self.grid_size,
                rounding_mode="trunc",
            ).int()
        if "sparse_shape" not in self.keys():
            sparse_shape = torch.add(
                torch.max(self.grid_coord, dim=0).values, pad
            ).tolist()
            self["sparse_shape"] = sparse_shape
        if "sparse_conv_feat" not in self.keys():
            sparse_conv_feat = spconv.SparseConvTensor(
                features=self.feat,
                indices=torch.cat(
                    [self.batch.unsqueeze(-1).int(), self.grid_coord.int()], dim=1
                ).contiguous(),
                spatial_shape=self.sparse_shape,
                batch_size=self.batch[-1].tolist() + 1,
            )
            self["sparse_conv_feat"] = sparse_conv_feat


class PointBatchNorm(nn.Module):
    """
    A lightweight BatchNorm wrapper for Point containers.

    - If input is a Point: normalize x.feat (shape [N, C])
    - If input is a Tensor: normalize it directly
    """

    def __init__(self, channels: int, eps: float = 1e-5, momentum: float = 0.1):
        super().__init__()
        self.bn = nn.BatchNorm1d(channels, eps=eps, momentum=momentum)

    def forward(self, x):
        # Point-like: has attribute feat
        if hasattr(x, "feat"):
            x.feat = self.bn(x.feat)
            return x
        # Tensor
        return self.bn(x)


# ---------------------------------------------------------------------------- #
#                            Base Modules & Layers                             #
# ---------------------------------------------------------------------------- #

class PointModule(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)


class PointSequential(PointModule):
    def __init__(self, *args, **kwargs):
        super().__init__()
        if len(args) == 1 and isinstance(args[0], OrderedDict):
            for key, module in args[0].items():
                self.add_module(key, module)
        else:
            for idx, module in enumerate(args):
                self.add_module(str(idx), module)
        for name, module in kwargs.items():
            if sys.version_info < (3, 6):
                raise ValueError("kwargs only supported in py36+")
            if name in self._modules:
                raise ValueError("name exists.")
            self.add_module(name, module)

    def __getitem__(self, idx):
        if not (-len(self) <= idx < len(self)):
            raise IndexError("index {} is out of range".format(idx))
        if idx < 0:
            idx += len(self)
        it = iter(self._modules.values())
        for i in range(idx):
            next(it)
        return next(it)

    def __len__(self):
        return len(self._modules)

    def add(self, module, name=None):
        if name is None:
            name = str(len(self._modules))
            if name in self._modules:
                raise KeyError("name exists")
        self.add_module(name, module)

    def forward(self, input):
        for k, module in self._modules.items():
            if isinstance(module, PointModule):
                input = module(input)
            elif spconv.modules.is_spconv_module(module):
                if isinstance(input, Point):
                    input.sparse_conv_feat = module(input.sparse_conv_feat)
                    input.feat = input.sparse_conv_feat.features
                else:
                    input = module(input)
            else:
                if isinstance(input, Point):
                    input.feat = module(input.feat)
                    if "sparse_conv_feat" in input.keys():
                        input.sparse_conv_feat = input.sparse_conv_feat.replace_feature(
                            input.feat
                        )
                elif isinstance(input, spconv.SparseConvTensor):
                    if input.indices.shape[0] != 0:
                        input = input.replace_feature(module(input.features))
                else:
                    input = module(input)
        return input


class PDNorm(PointModule):
    def __init__(
        self,
        num_features,
        norm_layer,
        context_channels=256,
        conditions=("ScanNet", "S3DIS", "Structured3D"),
        decouple=True,
        adaptive=False,
    ):
        super().__init__()
        self.conditions = conditions
        self.decouple = decouple
        self.adaptive = adaptive

        if self.decouple:
            self.norm = nn.ModuleList([norm_layer(num_features) for _ in conditions])
        else:
            self.norm = norm_layer(num_features)

        if self.adaptive:
            self.modulation = nn.Sequential(
                nn.SiLU(),
                nn.Linear(context_channels, 2 * num_features, bias=True),
            )

    def forward(self, point):
        assert {"feat", "condition"}.issubset(point.keys())

        if isinstance(point.condition, str):
            condition = point.condition
        else:
            condition = point.condition[0]

        if self.decouple:
            assert condition in self.conditions
            norm = self.norm[self.conditions.index(condition)]
        else:
            norm = self.norm

        point.feat = norm(point.feat)

        if self.adaptive:
            assert "context" in point.keys()
            shift, scale = self.modulation(point.context).chunk(2, dim=1)
            point.feat = point.feat * (1.0 + scale) + shift

        return point


class MLP(nn.Module):
    def __init__(self, in_channels, hidden_channels=None, out_channels=None, act_layer=nn.GELU, drop=0.0,
                 checkpoint_activation=True, checkpoint_min_elements=1048576):
        super().__init__()
        out_channels = out_channels or in_channels
        hidden_channels = hidden_channels or in_channels
        self.fc1 = nn.Linear(in_channels, hidden_channels)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_channels, out_channels)
        self.drop = nn.Dropout(drop)
        self.checkpoint_activation = bool(checkpoint_activation)
        self.checkpoint_min_elements = int(checkpoint_min_elements)

    def _forward_impl(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

    def forward(self, x):
        if (
            self.checkpoint_activation
            and self.training
            and torch.is_grad_enabled()
            and x.requires_grad
            and x.numel() >= self.checkpoint_min_elements
        ):
            return torch_checkpoint(
                self._forward_impl,
                x,
                use_reentrant=False,
                preserve_rng_state=True,
            )
        return self._forward_impl(x)


class RPE(torch.nn.Module):
    def __init__(self, patch_size, num_heads):
        super().__init__()
        self.patch_size = patch_size
        self.num_heads = num_heads
        self.pos_bnd = int((4 * patch_size) ** (1 / 3) * 2)
        self.rpe_num = 2 * self.pos_bnd + 1
        self.rpe_table = torch.nn.Parameter(torch.zeros(3 * self.rpe_num, num_heads))
        torch.nn.init.trunc_normal_(self.rpe_table, std=0.02)

    def forward(self, coord):
        idx = (
                coord.clamp(-self.pos_bnd, self.pos_bnd)
                + self.pos_bnd
                + torch.arange(3, device=coord.device) * self.rpe_num
        )
        out = self.rpe_table.index_select(0, idx.reshape(-1))
        out = out.view(idx.shape + (-1,)).sum(3)
        out = out.permute(0, 3, 1, 2)
        return out


class ZAwareLocalSoftReorder(nn.Module):
    """
    Upgraded Z reorder:
        overlapping-window friendly reliability-guided banded soft rank

    Main idea:
        1) keep original Z-statistics backbone: std_i / cnt_i / res_i / z_soft / delta_t
        2) augment with local geometry + cross-modal spectral reliability
        3) output token-level reliability r_i / uncertainty u_i
        4) perform banded soft rank only within local radius r
        5) keep return_aux interface so SharedMemoryAttention can still build G1 uncertainty

    Compatibility:
        - forward(point, return_aux=False):
            * False -> delta_t
            * True  -> delta_t, aux_dict
        - reorder_two_patch_features(...):
            now performs reliability-guided banded soft rank
        - reorder_patch_features(...):
            compatibility wrapper for single-branch input
    """

    def __init__(
        self,
        hidden_dim=32,
        delta_t_max=0.5,
        sigma_t=0.2,
        xy_coarse_shift=1,
        min_count=8,
        eps=1e-6,
        res_clip=10.0,
        reorder_chunk_w=1,
        band_radius=4,
        pair_hidden_dim=32,
        reliability_hidden_dim=32,
    ):
        super().__init__()
        self.delta_t_max = float(delta_t_max)
        self.sigma_t = float(sigma_t)
        self.xy_coarse_shift = int(xy_coarse_shift)
        self.min_count = int(min_count)
        self.eps = float(eps)
        self.res_clip = float(res_clip)
        self.reorder_chunk_w = int(reorder_chunk_w)
        self.band_radius = int(band_radius)

        if self.band_radius < 1:
            raise ValueError(f"band_radius must be >= 1, got {self.band_radius}")

        self.z_conf_head = nn.Sequential(
            nn.Linear(3, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

        self.delta_t_head = nn.Sequential(
            nn.Linear(4, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

        self.q_dim = 10

        self.reliability_head = nn.Sequential(
            nn.Linear(self.q_dim, reliability_hidden_dim),
            nn.GELU(),
            nn.Linear(reliability_hidden_dim, 1),
        )

        self.pair_feat_dim = self.q_dim * 2 + 3
        self.pair_score_head = nn.Sequential(
            nn.Linear(self.pair_feat_dim, pair_hidden_dim),
            nn.GELU(),
            nn.Linear(pair_hidden_dim, 1),
        )

    def extra_repr(self) -> str:
        return (
            f"delta_t_max={self.delta_t_max}, "
            f"sigma_t={self.sigma_t}, "
            f"xy_coarse_shift={self.xy_coarse_shift}, "
            f"min_count={self.min_count}, "
            f"res_clip={self.res_clip}, "
            f"band_radius={self.band_radius}"
        )

    def compute_z_stats(self, point, return_aux=False, return_delta_t=False):
        """
        Compute Z-related statistics that are used by both:
            1) reorder path
            2) shared-memory uncertainty path when reorder is disabled

        Args:
            return_aux:
                whether to return aux dict
            return_delta_t:
                whether to also return signed delta_t

        Returns:
            - if return_aux=False and return_delta_t=False:
                  aux
            - if return_aux=True and return_delta_t=False:
                  aux
            - if return_aux=False and return_delta_t=True:
                  delta_t
            - if return_aux=True and return_delta_t=True:
                  delta_t, aux
        """
        if "grid_coord" not in point.keys():
            assert {"grid_size", "coord"}.issubset(point.keys())
            point["grid_coord"] = torch.div(
                point.coord - point.coord.min(0)[0],
                point.grid_size,
                rounding_mode="trunc",
            ).int()

        g = point.grid_coord
        b = point.batch.long()
        z = g[:, 2].float()

        with torch.no_grad():
            x = (g[:, 0].long() >> self.xy_coarse_shift)
            y = (g[:, 1].long() >> self.xy_coarse_shift)

            max_x = int(x.max().item()) + 1
            max_y = int(y.max().item()) + 1
            key = b * (max_x * max_y) + x * max_y + y

            _, inv = torch.unique(key, sorted=True, return_inverse=True)
            G = int(inv.max().item()) + 1

            ones = torch.ones_like(z)
            cnt_g = torch_scatter.scatter_sum(ones, inv, dim=0, dim_size=G)
            sum_g = torch_scatter.scatter_sum(z, inv, dim=0, dim_size=G)
            mean_g = sum_g / (cnt_g + self.eps)

            sum2_g = torch_scatter.scatter_sum(z * z, inv, dim=0, dim_size=G)
            ez2_g = sum2_g / (cnt_g + self.eps)
            var_g = (ez2_g - mean_g * mean_g).clamp_min(0.0)
            std_g = torch.sqrt(var_g + self.eps)

            cnt_i = cnt_g[inv]
            mean_i = mean_g[inv]
            std_i = std_g[inv]
            res_i = (z - mean_i).abs() / (std_i + 1e-3)

            valid = cnt_i >= self.min_count
            std_i = torch.where(valid, std_i, std_i.new_full(std_i.shape, 1e3))
            res_i = torch.where(valid, res_i, res_i.new_full(res_i.shape, self.res_clip))

        phi = torch.stack(
            [
                torch.log1p(std_i),
                torch.log1p(cnt_i.float()),
                res_i.clamp(max=self.res_clip),
            ],
            dim=1,
        )
        c = torch.sigmoid(self.z_conf_head(phi)).squeeze(-1)
        z_anchor = mean_i
        z_soft = c * z + (1.0 - c) * z_anchor

        psi = torch.stack(
            [
                torch.log1p(std_i),
                torch.log1p(cnt_i.float()),
                res_i.clamp(max=self.res_clip),
                (z - z_soft).abs(),
            ],
            dim=1,
        )
        delta_t = self.delta_t_max * torch.tanh(self.delta_t_head(psi)).squeeze(-1)

        aux = {
            "std_i": std_i,
            "cnt_i": cnt_i.float(),
            "res_i": res_i,
            "z_soft": z_soft,
            "z_abs_soft_gap": (z - z_soft).abs(),
            "delta_t_abs": delta_t.abs(),
        }

        if return_delta_t and return_aux:
            return delta_t, aux
        if return_delta_t:
            return delta_t
        return aux

    def compute_delta_t(self, point, return_aux=False):
        if return_aux:
            return self.compute_z_stats(point, return_aux=True, return_delta_t=True)
        return self.compute_z_stats(point, return_aux=False, return_delta_t=True)

    def _build_local_geom_terms(self, coord_patch: torch.Tensor):
        W, K, _ = coord_patch.shape
        z = coord_patch[..., 2]

        z_prev = torch.roll(z, shifts=1, dims=1)
        z_next = torch.roll(z, shifts=-1, dims=1)
        z_prev[:, 0] = z[:, 0]
        z_next[:, -1] = z[:, -1]
        local_z_grad = 0.5 * ((z - z_prev).abs() + (z_next - z).abs())

        xyz_prev = torch.roll(coord_patch, shifts=1, dims=1)
        xyz_next = torch.roll(coord_patch, shifts=-1, dims=1)
        xyz_prev[:, 0] = coord_patch[:, 0]
        xyz_next[:, -1] = coord_patch[:, -1]
        local_coord_var = 0.5 * (
            (coord_patch - xyz_prev).pow(2).mean(dim=-1) +
            (xyz_next - coord_patch).pow(2).mean(dim=-1)
        )

        pos = torch.linspace(
            0.0, 1.0, K, device=coord_patch.device, dtype=coord_patch.dtype
        )
        boundary_prior = (2.0 * (pos - 0.5).abs()).view(1, K).expand(W, K)
        return local_z_grad, local_coord_var, boundary_prior

    def _build_local_spectral_terms(self, xa_patch: torch.Tensor, xb_patch: torch.Tensor):
        xb_centered = xb_patch - xb_patch.mean(dim=1, keepdim=True)
        local_hsi_var = torch.sqrt(
            xb_centered.pow(2).mean(dim=-1).clamp_min(self.eps)
        )

        cm = min(xa_patch.shape[-1], xb_patch.shape[-1])
        xa_cmp = F.normalize(xa_patch[..., :cm], dim=-1, eps=1e-6)
        xb_cmp = F.normalize(xb_patch[..., :cm], dim=-1, eps=1e-6)
        consistency = (xa_cmp * xb_cmp).sum(dim=-1).clamp(-1.0, 1.0)
        modality_conflict = 1.0 - consistency
        return local_hsi_var, modality_conflict

    def _build_q_and_reliability(
        self,
        xa_patch: torch.Tensor,
        xb_patch: torch.Tensor,
        coord_patch: torch.Tensor,
        aux_patch: dict,
    ):
        local_z_grad, local_coord_var, boundary_prior = self._build_local_geom_terms(coord_patch)
        local_hsi_var, modality_conflict = self._build_local_spectral_terms(xa_patch, xb_patch)

        q_feat = torch.stack(
            [
                torch.log1p(aux_patch["std_i"]),
                torch.log1p(aux_patch["cnt_i"]),
                aux_patch["res_i"],
                aux_patch["z_abs_soft_gap"],
                aux_patch["delta_t_abs"],
                local_z_grad,
                local_coord_var,
                boundary_prior,
                local_hsi_var,
                modality_conflict,
            ],
            dim=-1,
        )

        reliability = torch.sigmoid(self.reliability_head(q_feat))
        uncertainty = 1.0 - reliability
        return q_feat, reliability, uncertainty

    def _band_neighbors(self, x: torch.Tensor, radius: int):
        W, K, D = x.shape
        device = x.device
        offsets = torch.arange(-radius, radius + 1, device=device)
        L = offsets.numel()

        base = torch.arange(K, device=device).view(1, K, 1)
        cand = base + offsets.view(1, 1, L)
        valid = (cand >= 0) & (cand < K)
        cand_clamped = cand.clamp(0, K - 1).expand(W, -1, -1)

        x_expand = x.unsqueeze(1).expand(W, K, K, D)
        idx = cand_clamped.unsqueeze(-1).expand(W, K, L, D)
        x_nb = torch.gather(x_expand, dim=2, index=idx)
        relpos = (offsets.float() / float(radius)).view(1, 1, L)
        return x_nb, valid.expand(W, -1, -1), relpos

    def _build_banded_assignment(
        self,
        xa_patch: torch.Tensor,
        xb_patch: torch.Tensor,
        q_feat: torch.Tensor,
        reliability: torch.Tensor,
        radius: int,
    ):
        W, K, _ = q_feat.shape

        q_nb, valid, relpos = self._band_neighbors(q_feat, radius)
        xa_nb, _, _ = self._band_neighbors(xa_patch, radius)
        xb_nb, _, _ = self._band_neighbors(xb_patch, radius)

        q_i = q_feat.unsqueeze(2).expand_as(q_nb)

        xa_i = F.normalize(xa_patch, dim=-1, eps=1e-6).unsqueeze(2)
        xb_i = F.normalize(xb_patch, dim=-1, eps=1e-6).unsqueeze(2)
        xa_j = F.normalize(xa_nb, dim=-1, eps=1e-6)
        xb_j = F.normalize(xb_nb, dim=-1, eps=1e-6)

        sim_a = (xa_i * xa_j).sum(dim=-1, keepdim=True)
        sim_b = (xb_i * xb_j).sum(dim=-1, keepdim=True)

        relpos = relpos.expand(W, K, -1).unsqueeze(-1)

        pair_feat = torch.cat(
            [q_i, q_nb, sim_a, sim_b, relpos],
            dim=-1,
        )

        logits = self.pair_score_head(pair_feat).squeeze(-1)

        center_idx = radius
        logits[:, :, center_idx] = logits[:, :, center_idx] + reliability.squeeze(-1)

        logits = logits.masked_fill(~valid, -1e4)
        P = torch.softmax(logits, dim=-1)
        return P

    def _apply_banded_assignment(self, x_patch: torch.Tensor, P: torch.Tensor, radius: int):
        x_nb, _, _ = self._band_neighbors(x_patch, radius)
        x_out = (P.unsqueeze(-1) * x_nb).sum(dim=2)
        return x_out

    def reorder_two_patch_features(
        self,
        xa_patch: torch.Tensor,
        xb_patch: torch.Tensor,
        coord_patch: torch.Tensor,
        aux_patch: dict,
        band_radius: int = None,
        return_aux: bool = False,
    ):
        if xa_patch.dim() != 3 or xb_patch.dim() != 3:
            raise ValueError(
                f"xa_patch / xb_patch must be [W,K,C], got {xa_patch.shape} / {xb_patch.shape}"
            )
        if coord_patch.dim() != 3 or coord_patch.shape[-1] != 3:
            raise ValueError(f"coord_patch must be [W,K,3], got {coord_patch.shape}")

        W, K, _ = xa_patch.shape
        if xb_patch.shape[:2] != (W, K):
            raise ValueError(f"xa/xb shape mismatch: {xa_patch.shape} vs {xb_patch.shape}")
        if coord_patch.shape[:2] != (W, K):
            raise ValueError(f"coord shape mismatch: {coord_patch.shape} vs {(W, K, 3)}")

        for key in ["std_i", "cnt_i", "res_i", "z_abs_soft_gap", "delta_t_abs"]:
            if key not in aux_patch:
                raise KeyError(f"aux_patch missing required key: {key}")
            if aux_patch[key].shape != (W, K):
                raise ValueError(f"aux_patch[{key}] must be [W,K], got {aux_patch[key].shape}")

        radius = self.band_radius if band_radius is None else int(band_radius)

        q_feat, reliability, uncertainty = self._build_q_and_reliability(
            xa_patch=xa_patch,
            xb_patch=xb_patch,
            coord_patch=coord_patch,
            aux_patch=aux_patch,
        )

        P = self._build_banded_assignment(
            xa_patch=xa_patch,
            xb_patch=xb_patch,
            q_feat=q_feat,
            reliability=reliability,
            radius=radius,
        )

        xa_reordered = self._apply_banded_assignment(xa_patch, P, radius)
        xb_reordered = self._apply_banded_assignment(xb_patch, P, radius)

        if not return_aux:
            return xa_reordered, xb_reordered

        reorder_aux = {
            "q_feat": q_feat,
            "reliability": reliability,
            "uncertainty": uncertainty,
            "band_assignment": P,
        }
        return xa_reordered, xb_reordered, reorder_aux

    def reorder_patch_features(
        self,
        x_patch: torch.Tensor,
        coord_patch: torch.Tensor,
        aux_patch: dict,
        band_radius: int = None,
        return_weight: bool = False,
    ):
        if x_patch.dim() != 3:
            raise ValueError(f"x_patch must be [W,K,C], got {x_patch.shape}")
        if coord_patch.dim() != 3:
            raise ValueError(f"coord_patch must be [W,K,3], got {coord_patch.shape}")

        x_out, _, reorder_aux = self.reorder_two_patch_features(
            xa_patch=x_patch,
            xb_patch=x_patch,
            coord_patch=coord_patch,
            aux_patch=aux_patch,
            band_radius=band_radius,
            return_aux=True,
        )

        if return_weight:
            return x_out, reorder_aux["band_assignment"]
        return x_out, None

    def forward(self, point, return_aux=False):
        return self.compute_delta_t(point, return_aux=return_aux)


class SerializedAttention(PointModule):
    # 2026/3/12/19:05 增加单流 attention 的 NaN 检查、Flash dtype 策略和失败回退逻辑。
    def __init__(
        self,
        channels,
        num_heads,
        patch_size,
        qkv_bias=True,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
        order_index=0,
        enable_rpe=False,
        enable_flash=True,
        upcast_attention=True,
        upcast_softmax=True,
        debug_nan=False,
        flash_dtype_policy="auto",
        flash_fallback_policy="raise",
        qkv_clip=None,
    ):
        super().__init__()
        assert channels % num_heads == 0
        self.channels = channels
        self.num_heads = num_heads
        self.patch_size_max = patch_size
        self.scale = qk_scale or (channels // num_heads) ** -0.5
        self.order_index = order_index
        self.upcast_attention = upcast_attention
        self.upcast_softmax = upcast_softmax
        self.enable_rpe = enable_rpe
        self.enable_flash = enable_flash
        self.debug_nan = bool(debug_nan)
        self.flash_dtype_policy = str(flash_dtype_policy).lower().strip()
        self.flash_fallback_policy = str(flash_fallback_policy).lower().strip()
        self.qkv_clip = float(qkv_clip) if qkv_clip is not None else None
        self.flash_disabled_for_run = False

        if self.flash_dtype_policy not in {"auto", "bf16", "fp16"}:
            raise ValueError(f"Unsupported flash_dtype_policy: {flash_dtype_policy}")
        if self.flash_fallback_policy not in {"raise", "disable_flash_for_batch", "disable_flash_for_run"}:
            raise ValueError(f"Unsupported flash_fallback_policy: {flash_fallback_policy}")

        self.flash_enabled = bool(enable_flash and flash_attn is not None)
        if self.flash_enabled:
            assert enable_rpe is False, "Set enable_rpe to False when enable Flash Attention"
            assert upcast_attention is False, "Set upcast_attention=False when enable Flash Attention"
            assert upcast_softmax is False, "Set upcast_softmax=False when enable Flash Attention"
            self.patch_size = patch_size
            self.attn_drop = attn_drop
        else:
            self.patch_size = 0
            self.attn_drop = torch.nn.Dropout(attn_drop)

        self.qkv = torch.nn.Linear(channels, channels * 3, bias=qkv_bias)
        self.proj = torch.nn.Linear(channels, channels)
        self.proj_drop = torch.nn.Dropout(proj_drop)
        self.softmax = torch.nn.Softmax(dim=-1)
        self.rpe = RPE(patch_size, num_heads) if self.enable_rpe else None
        self._cached_cu_seqlens = None

    def _flash_ready(self):
        return bool(self.flash_enabled and not self.flash_disabled_for_run)

    def _resolve_flash_dtype(self, device: torch.device):
        if device.type != "cuda":
            return None
        if self.flash_dtype_policy == "bf16":
            return torch.bfloat16 if torch.cuda.is_bf16_supported() else None
        if self.flash_dtype_policy == "fp16":
            return torch.float16
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
        if self.debug_nan:
            return None
        return torch.float16

    def _debug_context(self, patch_size, dtype=None):
        ctx = {
            "order_index": self.order_index,
            "flash_enabled": self._flash_ready(),
            "patch_size": patch_size,
        }
        if dtype is not None:
            ctx["dtype"] = str(dtype).replace("torch.", "")
        return ctx

    def _check_tensor(self, tensor, stage, patch_size):
        if self.debug_nan:
            _raise_if_non_finite(
                tensor,
                module_name=self.__class__.__name__,
                stage=stage,
                **self._debug_context(patch_size, getattr(tensor, "dtype", None)),
            )

    def _run_non_flash(self, qkv, point, order, K, C, H):
        q, k, v = qkv.reshape(-1, K, 3, H, C // H).permute(2, 0, 3, 1, 4).unbind(dim=0)
        if self.upcast_attention:
            q = q.float()
            k = k.float()
        attn = (q * self.scale) @ k.transpose(-2, -1)
        if self.enable_rpe:
            attn = attn + self.rpe(self.get_rel_pos(point, order))
        if self.upcast_softmax:
            attn = attn.float()
        attn = self.softmax(attn)
        attn = self.attn_drop(attn).to(qkv.dtype)
        feat = (attn @ v).transpose(1, 2).reshape(-1, C)
        return feat

    def _run_flash(self, qkv, K, C, H):
        target_dtype = self._resolve_flash_dtype(qkv.device)
        if target_dtype is None:
            raise AttentionDebugError(
                f"[{self.__class__.__name__}] Flash disabled by dtype policy | "
                f"order_index={self.order_index} policy={self.flash_dtype_policy} debug_nan={self.debug_nan}"
            )

        qkv_flash = qkv.to(target_dtype).reshape(-1, 3, H, C // H).contiguous()
        self._check_tensor(qkv_flash, "flash_input", K)
        feat = flash_attn.flash_attn_varlen_qkvpacked_func(
            qkv_flash,
            self._cached_cu_seqlens,
            max_seqlen=K,
            dropout_p=self.attn_drop if self.training else 0.0,
            softmax_scale=self.scale,
        ).reshape(-1, C)
        self._check_tensor(feat, "flash_output", K)
        return feat.to(qkv.dtype)

    @torch.no_grad()
    def get_rel_pos(self, point, order):
        K = self.patch_size
        rel_pos_key = f"rel_pos_{self.order_index}"
        if rel_pos_key not in point.keys():
            grid_coord = point.grid_coord[order]
            grid_coord = grid_coord.reshape(-1, K, 3)
            point[rel_pos_key] = grid_coord.unsqueeze(2) - grid_coord.unsqueeze(1)
        return point[rel_pos_key]

    @torch.no_grad()
    def get_padding_and_inverse(self, point):
        pad_key = "pad"
        unpad_key = "unpad"
        cu_seqlens_key = "cu_seqlens_key"
        if pad_key not in point.keys() or unpad_key not in point.keys() or cu_seqlens_key not in point.keys():
            offset = point.offset
            bincount = offset2bincount(offset)
            bincount_pad = (torch.div(bincount + self.patch_size - 1, self.patch_size,
                                      rounding_mode="trunc") * self.patch_size)
            mask_pad = bincount > self.patch_size
            bincount_pad = ~mask_pad * bincount + mask_pad * bincount_pad
            _offset = nn.functional.pad(offset, (1, 0))
            _offset_pad = nn.functional.pad(torch.cumsum(bincount_pad, dim=0), (1, 0))
            pad = torch.arange(_offset_pad[-1], device=offset.device)
            unpad = torch.arange(_offset[-1], device=offset.device)
            cu_seqlens = []
            for i in range(len(offset)):
                unpad[_offset[i]: _offset[i + 1]] += _offset_pad[i] - _offset[i]
                if bincount[i] != bincount_pad[i]:
                    pad[_offset_pad[i + 1] - self.patch_size + (bincount[i] % self.patch_size): _offset_pad[
                        i + 1]] = pad[
                        _offset_pad[i + 1] - 2 * self.patch_size + (bincount[i] % self.patch_size): _offset_pad[
                            i + 1] - self.patch_size]
                pad[_offset_pad[i]: _offset_pad[i + 1]] -= _offset_pad[i] - _offset[i]
                cu_seqlens.append(
                    torch.arange(_offset_pad[i], _offset_pad[i + 1], step=self.patch_size, dtype=torch.int32,
                                 device=offset.device))
            point[pad_key] = pad
            point[unpad_key] = unpad
            point[cu_seqlens_key] = nn.functional.pad(torch.concat(cu_seqlens), (0, 1), value=_offset_pad[-1])
        return point[pad_key], point[unpad_key], point[cu_seqlens_key]

    def forward(self, point):
        if not self._flash_ready():
            bincount = offset2bincount(point.offset)
            min_points = bincount.min().item()
            self.patch_size = max(1, min(min_points, self.patch_size_max))
        H = self.num_heads
        K = self.patch_size
        C = self.channels
        pad, unpad, cu_seqlens = self.get_padding_and_inverse(point)
        self._cached_cu_seqlens = cu_seqlens
        order = point.serialized_order[self.order_index][pad]
        inverse = unpad[point.serialized_inverse[self.order_index]]
        self._check_tensor(point.feat, "attn_input", K)
        qkv = self.qkv(point.feat)[order]
        qkv = _maybe_clip_tensor(qkv, self.qkv_clip)
        self._check_tensor(qkv, "qkv", K)

        if not self._flash_ready():
            feat = self._run_non_flash(qkv, point, order, K, C, H)
        else:
            try:
                feat = self._run_flash(qkv, K, C, H)
            except Exception:
                if self.flash_fallback_policy == "raise":
                    raise
                if self.flash_fallback_policy == "disable_flash_for_run":
                    self.flash_disabled_for_run = True
                feat = self._run_non_flash(qkv, point, order, K, C, H)

        feat = feat[inverse]
        self._check_tensor(feat, "attn_output", K)
        feat = self.proj(feat)
        self._check_tensor(feat, "proj_output", K)
        feat = self.proj_drop(feat)
        point.feat = feat
        return point


# =========================
# Dual-stream helpers (Scheme A)
# =========================

class DualModalSplit(nn.Module):
    def __init__(self, lidar_in_dim: int = 5, hsi_in_dim: int = 32):
        super().__init__()
        self.lidar_in_dim = int(lidar_in_dim)
        self.hsi_in_dim = int(hsi_in_dim)

    def forward(self, feat: torch.Tensor):
        """
        feat: (N, C)
        returns:
          lidar_feat: (N, lidar_in_dim)
          hsi_feat:   (N, hsi_in_dim)
        """
        assert feat.dim() == 2, f"feat must be (N,C), got {feat.shape}"
        c = feat.shape[1]
        need = self.lidar_in_dim + self.hsi_in_dim
        if c < need:
            raise ValueError(
                f"Feature dim={c} < required lidar+hsi={need}. "
                f"Check transform/model dims."
            )

        lidar_feat = feat[:, : self.lidar_in_dim]
        hsi_feat = feat[:, self.lidar_in_dim: self.lidar_in_dim + self.hsi_in_dim]
        return lidar_feat, hsi_feat


class DualFuse(nn.Module):
    """把双流融合回单流，用于: (1) stage 输出 skip 给 decoder (2) sparse conv / pooling 需要单流"""

    def __init__(self, channels, mode="linear"):
        super().__init__()
        self.mode = mode
        if mode == "linear":
            self.proj = nn.Linear(channels * 2, channels)
        elif mode == "sum":
            self.proj = None
        else:
            raise ValueError(f"Unknown fuse mode: {mode}")

    def forward(self, a, b):
        if self.mode == "linear":
            return self.proj(torch.cat([a, b], dim=-1))
        # sum
        return 0.5 * (a + b)




# =========================
# CoBa-GMBridge-P0 modules
# =========================

class CobaGauPosLSE(PointModule):
    """
    CoBa-style GauPos-LSE (Gaussian-position-enhanced Local Spatial Encoding).

    Formula-aligned implementation for this PTv3 codebase:
    - GPE uses Pi = Concat[p_i, Δp_ik, dis_ik, G(p_i)] with Δp_ik = p_i - p_i(k);
    - the GPE branch produces FG, the [p_i, F_i] linear branch produces FC,
      and output follows FO = MLP(Concat[FG + FC, F]);
    - local neighbors are collected from existing serialized order to avoid global cdist/KNN;
    - when dual_stream=True, the structure residual is written back to
      point.feat_lidar and point.feat_hsi before DualJointBlock;
    - when dual_stream=False, it is a single-stream feature enhancer used by MCIM bridge.
    """

    def __init__(
        self,
        channels: int,
        neighbor_k: int = 16,
        sigma: float = 0.2,
        hidden_ratio: float = 1.0,
        gate_init: float = 0.05,
        coord_scale: float = 1.0,
        dropout: float = 0.0,
        gpe_reduce: str = "max",
        dual_stream: bool = False,
        fuse_mode: str = "linear",
        order_index: int = 0,
        stage_name: str = "",
        use_checkpoint: bool = True,
        point_chunk_size: int = 16384,
    ):
        super().__init__()
        self.channels = int(channels)
        self.neighbor_k = int(neighbor_k)
        self.sigma = float(sigma)
        self.coord_scale = float(coord_scale)
        self.gpe_reduce = str(gpe_reduce).lower().strip()
        self.dual_stream = bool(dual_stream)
        self.order_index = int(order_index)
        self.stage_name = str(stage_name)
        self.use_checkpoint = bool(use_checkpoint)
        self.point_chunk_size = int(point_chunk_size)
        if self.neighbor_k < 1:
            raise ValueError(f"neighbor_k must be >= 1, got {neighbor_k}")
        if self.sigma <= 0:
            raise ValueError(f"sigma must be > 0, got {sigma}")
        if self.coord_scale <= 0:
            raise ValueError(f"coord_scale must be > 0, got {coord_scale}")
        if not (0.0 < float(gate_init) < 1.0):
            raise ValueError(f"gate_init must be in (0, 1), got {gate_init}")
        if self.gpe_reduce not in {"max", "mean"}:
            raise ValueError(f"gpe_reduce must be 'max' or 'mean', got {gpe_reduce!r}")
        if self.point_chunk_size < 1:
            raise ValueError(f"point_chunk_size must be >= 1, got {point_chunk_size}")

        hidden = max(8, int(round(self.channels * float(hidden_ratio))))
        pos_dim = 10  # p_i xyz + Δp_ik xyz + distance + gaussian xyz
        self.pos_mlp = nn.Sequential(
            nn.Linear(pos_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, self.channels),
        )
        # Fig.4 lower branch: Linear layer over the original point representation [p_i, F_i].
        self.feat_linear = nn.Linear(self.channels + 3, self.channels)
        self.out_mlp = nn.Sequential(
            nn.Linear(self.channels * 2, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, self.channels),
        )
        init_logit = math.log(float(gate_init) / (1.0 - float(gate_init)))
        self.gate_logit = nn.Parameter(torch.tensor(init_logit, dtype=torch.float32))

        if self.dual_stream:
            self.proj_lidar = nn.Linear(self.channels, self.channels)
            self.proj_hsi = nn.Linear(self.channels, self.channels)
            self.fuse = DualFuse(self.channels, mode=fuse_mode)
        else:
            self.proj_lidar = None
            self.proj_hsi = None
            self.fuse = None

        self.last_stats = {}
        self._record_runtime_stats = True

    @contextmanager
    def _runtime_stats_context(self, enabled: bool):
        previous = self._record_runtime_stats
        self._record_runtime_stats = bool(enabled)
        try:
            yield
        finally:
            self._record_runtime_stats = previous

    def _checkpoint_context_fn(self):
        # Record diagnostics during the real forward only. Backward recomputation
        # skips repeated GPU synchronizations from .item() statistics.
        return self._runtime_stats_context(True), self._runtime_stats_context(False)

    def extra_repr(self) -> str:
        return (
            f"channels={self.channels}, neighbor_k={self.neighbor_k}, sigma={self.sigma}, "
            f"coord_scale={self.coord_scale}, gpe_reduce={self.gpe_reduce}, "
            f"dual_stream={self.dual_stream}, stage={self.stage_name}, "
            f"checkpoint={self.use_checkpoint}, chunk={self.point_chunk_size}"
        )

    @torch.no_grad()
    def _serialized_neighbor_index(self, point: Point, start: int = 0, end: int | None = None):
        if "serialized_order" not in point.keys() or "serialized_inverse" not in point.keys():
            raise KeyError("CobaGauPosLSE requires point.serialized_order and point.serialized_inverse")
        order_bank = point.serialized_order
        inv_bank = point.serialized_inverse
        oi = self.order_index % int(order_bank.shape[0])
        order = order_bank[oi].long()
        inverse = inv_bank[oi].long()
        n = int(order.numel())
        device = order.device
        if end is None:
            end = n
        start = int(start)
        end = int(end)
        if n == 0:
            return order.new_zeros((0, self.neighbor_k)), order.new_zeros((0, self.neighbor_k), dtype=torch.bool)

        half = self.neighbor_k // 2
        offsets = torch.arange(-half, -half + self.neighbor_k, device=device)
        pos = inverse[start:end].view(-1, 1)
        cand_pos = pos + offsets.view(1, -1)
        valid = (cand_pos >= 0) & (cand_pos < n)
        cand_pos = cand_pos.clamp(0, n - 1)
        nb_idx = order[cand_pos]

        if "batch" in point.keys():
            b = point.batch.long()
            valid = valid & (b[nb_idx] == b[start:end].view(-1, 1))
        return nb_idx, valid

    def _compute_delta_impl(self, point: Point, feat: torch.Tensor):
        if feat.dim() != 2 or feat.shape[1] != self.channels:
            raise ValueError(f"CobaGauPosLSE expected feat [N,{self.channels}], got {tuple(feat.shape)}")
        if "coord" not in point.keys():
            raise KeyError("CobaGauPosLSE requires point.coord")

        coord = point.coord.float()
        if coord.numel() == 0:
            delta = feat.new_zeros(feat.shape)
            self.last_stats = {
                "gate": float(torch.sigmoid(self.gate_logit).detach().cpu()),
                "delta_norm_ratio": 0.0,
                "neighbor_valid_ratio": 0.0,
                "gaussian_weight_mean": 0.0,
                "gaussian_mean": 0.0,
                "gaussian_min": 0.0,
                "gaussian_max": 0.0,
                "dist_mean": 0.0,
                "rel_abs_mean": 0.0,
                "fg_norm_ratio": 0.0,
                "fc_norm_ratio": 0.0,
                "fg_fc_cos": 0.0,
            }
            return delta

        # Batch-centered absolute coordinate term for numerical stability.
        if "batch" in point.keys():
            batch = point.batch.long()
            batch_mean = torch_scatter.scatter_mean(coord, batch, dim=0)
            coord_centered = coord - batch_mean[batch]
        else:
            coord_centered = coord - coord.mean(dim=0, keepdim=True)

        nb_idx, valid = self._serialized_neighbor_index(point)
        nb_coord = coord[nb_idx]
        center_coord = coord.view(-1, 1, 3)

        # Eq.(1): Δp_ik = p_i - p_i(k), i.e. center minus neighbor.
        rel = (center_coord - nb_coord) / self.coord_scale
        dist = torch.linalg.norm(rel, dim=-1, keepdim=True)

        # Eq.(2): independent Gaussian enhancement along x/y/z.
        gaussian = torch.exp(-0.5 * (rel / self.sigma).pow(2))

        # Eq.(4): Pi = Concat[p_i, Δp_ik, dis_ik, G(p_i)].
        center_point = coord_centered / self.coord_scale
        center_norm = center_point.view(-1, 1, 3).expand_as(rel)
        pos_feat = torch.cat([center_norm, rel, dist, gaussian], dim=-1)

        # Fig.4 upper branch: GPE block -> FG in R^{N×C}.
        # The paper abstracts the GPE block as point-wise output. Since Eq.(1)-(4)
        # define neighbor-wise positional terms, we reduce the neighbor dimension
        # inside the GPE block. Default max reduction is RandLA-style and avoids
        # averaging away strong local/boundary positional responses.
        pos_encoded = self.pos_mlp(pos_feat)
        valid_expanded = valid.unsqueeze(-1)
        if self.gpe_reduce == "max":
            neg_large = torch.finfo(pos_encoded.dtype).min if pos_encoded.dtype.is_floating_point else -1e4
            pos_masked = pos_encoded.masked_fill(~valid_expanded, neg_large)
            fg = pos_masked.max(dim=1).values
            no_valid = ~valid.any(dim=1)
            if bool(no_valid.any().item()):
                fg = torch.where(no_valid.unsqueeze(-1), torch.zeros_like(fg), fg)
        else:
            mask = valid.to(pos_encoded.dtype).unsqueeze(-1)
            denom = mask.sum(dim=1).clamp_min(1.0)
            fg = (pos_encoded * mask).sum(dim=1) / denom

        # Fig.4 lower branch: Linear([p_i, F_i]) -> FC.
        fc_input = torch.cat([center_point.to(dtype=feat.dtype), feat], dim=-1)
        fc = self.feat_linear(fc_input)

        # Eq.(5): FO = MLP(Concat[FG + FC, F]).
        delta = self.out_mlp(torch.cat([fg + fc, feat], dim=-1))

        with torch.no_grad():
            gated = torch.sigmoid(self.gate_logit).to(delta.dtype) * delta
            feat_norm = feat.detach().float().norm(dim=1).mean().clamp_min(1e-6)
            delta_norm = gated.detach().float().norm(dim=1).mean()

            valid_mask = valid.to(gaussian.dtype).unsqueeze(-1)
            valid_count = valid_mask.sum().clamp_min(1.0)
            valid_count_xyz = (valid_count * 3.0).clamp_min(1.0)
            gaussian_masked = gaussian * valid_mask
            rel_abs_masked = rel.abs() * valid_mask
            dist_masked = dist * valid_mask
            if bool(valid.any().item()):
                gaussian_valid = gaussian[valid]
                gaussian_min = float(gaussian_valid.min().detach().cpu())
                gaussian_max = float(gaussian_valid.max().detach().cpu())
            else:
                gaussian_min = 0.0
                gaussian_max = 0.0

            fg_norm = fg.detach().float().norm(dim=1).mean()
            fc_norm = fc.detach().float().norm(dim=1).mean()
            fg_fc_cos = F.cosine_similarity(
                fg.detach().float(), fc.detach().float(), dim=1, eps=1e-6
            ).mean()

            self.last_stats = {
                "gate": float(torch.sigmoid(self.gate_logit).detach().cpu()),
                "delta_norm_ratio": float((delta_norm / feat_norm).detach().cpu()),
                "neighbor_valid_ratio": float(valid.float().mean().detach().cpu()) if valid.numel() > 0 else 0.0,
                "gaussian_weight_mean": float((gaussian_masked.sum() / valid_count_xyz).detach().cpu()),
                "gaussian_mean": float((gaussian_masked.sum() / valid_count_xyz).detach().cpu()),
                "gaussian_min": gaussian_min,
                "gaussian_max": gaussian_max,
                "dist_mean": float((dist_masked.sum() / valid_count).detach().cpu()),
                "rel_abs_mean": float((rel_abs_masked.sum() / valid_count_xyz).detach().cpu()),
                "fg_norm_ratio": float((fg_norm / feat_norm).detach().cpu()),
                "fc_norm_ratio": float((fc_norm / feat_norm).detach().cpu()),
                "fg_fc_cos": float(fg_fc_cos.detach().cpu()),
            }
        return delta

    def _compute_delta_chunked(self, point: Point, feat: torch.Tensor):
        """Memory-equivalent GauPos-LSE evaluation with point-wise chunking."""
        record_stats = self._record_runtime_stats
        if feat.dim() != 2 or feat.shape[1] != self.channels:
            raise ValueError(f"CobaGauPosLSE expected feat [N,{self.channels}], got {tuple(feat.shape)}")
        if "coord" not in point.keys():
            raise KeyError("CobaGauPosLSE requires point.coord")

        coord = point.coord.float()
        if coord.numel() == 0:
            self.last_stats = {
                "gate_mean": float(torch.sigmoid(self.gate_logit).detach().cpu()),
                "delta_norm_ratio": 0.0,
                "neighbor_valid_ratio": 0.0,
                "gaussian_weight_mean": 0.0,
                "gaussian_mean": 0.0,
                "gaussian_min": 0.0,
                "gaussian_max": 0.0,
                "dist_mean": 0.0,
                "rel_abs_mean": 0.0,
                "fg_norm_ratio": 0.0,
                "fc_norm_ratio": 0.0,
                "fg_fc_cos": 0.0,
                "cuda_peak_mem_gib": 0.0,
            }
            return feat.new_zeros(feat.shape)

        if "batch" in point.keys():
            batch = point.batch.long()
            batch_mean = torch_scatter.scatter_mean(coord, batch, dim=0)
            coord_centered = coord - batch_mean[batch]
        else:
            coord_centered = coord - coord.mean(dim=0, keepdim=True)
        center_point = coord_centered / self.coord_scale

        delta_parts = []
        valid_pairs = 0.0
        neighbor_slots = 0
        gaussian_sum = 0.0
        rel_abs_sum = 0.0
        dist_sum = 0.0
        gaussian_min = float("inf")
        gaussian_max = float("-inf")
        fg_norm_sum = 0.0
        fc_norm_sum = 0.0
        fg_fc_cos_sum = 0.0
        point_count = 0

        num_points = int(feat.shape[0])
        for start in range(0, num_points, self.point_chunk_size):
            end = min(start + self.point_chunk_size, num_points)
            nb_idx, valid = self._serialized_neighbor_index(point, start=start, end=end)
            nb_coord = coord[nb_idx]
            center_coord = coord[start:end].view(-1, 1, 3)

            # CoBa Eq.(1): center minus neighbor. The sign is intentionally kept.
            rel = (center_coord - nb_coord) / self.coord_scale
            dist = torch.linalg.norm(rel, dim=-1, keepdim=True)
            gaussian = torch.exp(-0.5 * (rel / self.sigma).pow(2))

            center_chunk = center_point[start:end]
            center_norm = center_chunk.view(-1, 1, 3).expand_as(rel)
            pos_feat = torch.cat([center_norm, rel, dist, gaussian], dim=-1)
            pos_encoded = self.pos_mlp(pos_feat)
            valid_expanded = valid.unsqueeze(-1)
            if self.gpe_reduce == "max":
                pos_masked = pos_encoded.masked_fill(
                    ~valid_expanded, torch.finfo(pos_encoded.dtype).min
                )
                fg = pos_masked.max(dim=1).values
                no_valid = ~valid.any(dim=1)
                if bool(no_valid.any().item()):
                    fg = torch.where(no_valid.unsqueeze(-1), torch.zeros_like(fg), fg)
            else:
                mask = valid.to(pos_encoded.dtype).unsqueeze(-1)
                fg = (pos_encoded * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)

            feat_chunk = feat[start:end]
            fc = self.feat_linear(
                torch.cat([center_chunk.to(dtype=feat.dtype), feat_chunk], dim=-1)
            )
            # CoBa Fig.4 / Eq.(5): FG + FC, concatenate F, then MLP.
            delta_chunk = self.out_mlp(torch.cat([fg + fc, feat_chunk], dim=-1))
            delta_parts.append(delta_chunk)

            if record_stats:
                with torch.no_grad():
                    valid_mask = valid.to(gaussian.dtype).unsqueeze(-1)
                    chunk_valid = float(valid.sum().item())
                    valid_pairs += chunk_valid
                    neighbor_slots += int(valid.numel())
                    gaussian_sum += float((gaussian * valid_mask).sum().item())
                    rel_abs_sum += float((rel.abs() * valid_mask).sum().item())
                    dist_sum += float((dist * valid_mask).sum().item())
                    if chunk_valid > 0:
                        gaussian_valid = gaussian[valid]
                        gaussian_min = min(gaussian_min, float(gaussian_valid.min().item()))
                        gaussian_max = max(gaussian_max, float(gaussian_valid.max().item()))
                    fg_norm_sum += float(fg.detach().float().norm(dim=1).sum().item())
                    fc_norm_sum += float(fc.detach().float().norm(dim=1).sum().item())
                    fg_fc_cos_sum += float(
                        F.cosine_similarity(
                            fg.detach().float(), fc.detach().float(), dim=1, eps=1e-6
                        ).sum().item()
                    )
                    point_count += end - start

        delta = torch.cat(delta_parts, dim=0)
        if record_stats:
            with torch.no_grad():
                gate = torch.sigmoid(self.gate_logit).to(delta.dtype)
                feat_norm = feat.detach().float().norm(dim=1).mean().clamp_min(1e-6)
                delta_norm = (gate * delta).detach().float().norm(dim=1).mean()
                if valid_pairs <= 0:
                    gaussian_min = 0.0
                    gaussian_max = 0.0
                valid_xyz = max(valid_pairs * 3.0, 1.0)
                point_denom = max(point_count, 1)
                fg_norm = feat_norm.new_tensor(fg_norm_sum / point_denom)
                fc_norm = feat_norm.new_tensor(fc_norm_sum / point_denom)
                cuda_peak = (
                    torch.cuda.max_memory_allocated(feat.device) / (1024 ** 3)
                    if feat.is_cuda else 0.0
                )
                self.last_stats = {
                    "gate_mean": float(gate.detach().cpu()),
                    "delta_norm_ratio": float((delta_norm / feat_norm).detach().cpu()),
                    "neighbor_valid_ratio": valid_pairs / max(neighbor_slots, 1),
                    "gaussian_weight_mean": gaussian_sum / valid_xyz,
                    "gaussian_mean": gaussian_sum / valid_xyz,
                    "gaussian_min": gaussian_min,
                    "gaussian_max": gaussian_max,
                    "dist_mean": dist_sum / max(valid_pairs, 1.0),
                    "rel_abs_mean": rel_abs_sum / valid_xyz,
                    "fg_norm_ratio": float((fg_norm / feat_norm).detach().cpu()),
                    "fc_norm_ratio": float((fc_norm / feat_norm).detach().cpu()),
                    "fg_fc_cos": fg_fc_cos_sum / point_denom,
                    "cuda_peak_mem_gib": float(cuda_peak),
                }
        return delta

    def compute_delta(self, point: Point, feat=None):
        if feat is None:
            feat = point.feat
        if self.use_checkpoint and self.training and torch.is_grad_enabled() and feat.requires_grad:
            return torch_checkpoint(
                lambda input_feat: self._compute_delta_chunked(point, input_feat),
                feat,
                use_reentrant=False,
                preserve_rng_state=True,
                context_fn=self._checkpoint_context_fn,
            )
        return self._compute_delta_chunked(point, feat)

    def forward(self, point: Point):
        if self.dual_stream:
            if "feat_lidar" not in point.keys() or "feat_hsi" not in point.keys():
                raise KeyError("dual-stream CobaGauPosLSE requires point.feat_lidar and point.feat_hsi")
            base_feat = point.feat
            delta = self.compute_delta(point, base_feat)
            gate = torch.sigmoid(self.gate_logit).to(delta.dtype)
            delta = gate * delta
            point.feat_lidar = point.feat_lidar + self.proj_lidar(delta)
            point.feat_hsi = point.feat_hsi + self.proj_hsi(delta)
            point.feat = self.fuse(point.feat_lidar, point.feat_hsi)
        else:
            delta = self.compute_delta(point, point.feat)
            gate = torch.sigmoid(self.gate_logit).to(delta.dtype)
            point.feat = point.feat + gate * delta

        # Encoder path has sparse_conv_feat and must stay in sync for CPE/spconv.
        # MCIM bridge clones intentionally drop sparse_conv_feat, so do not rebuild
        # SparseConvTensor there; bridge only needs coordinate/serialized neighbors.
        if "sparse_conv_feat" in point.keys():
            point.sparse_conv_feat = point.sparse_conv_feat.replace_feature(point.feat)
        return point


class CobaMCIMBridge(PointModule):
    """
    CoBa-style 4-level MCIM bridge for the current U-Net.

    Input skip chain: [skip0, skip1, skip2, skip3]
    Direction: high-resolution shallow context -> lower-resolution deep context.
    Output: write `mcim_skip` into each skip point for decoder unpooling.
    """

    def __init__(
        self,
        channels=(32, 64, 128, 256),
        neighbor_k: int = 16,
        sigma: float = 0.2,
        hidden_ratio: float = 1.0,
        gate_init: float = 0.05,
        coord_scale: float = 1.0,
        dropout: float = 0.0,
        gpe_reduce: str = "max",
        order_index: int = 0,
        use_checkpoint: bool = True,
        point_chunk_size: int = 16384,
    ):
        super().__init__()
        self.channels = tuple(int(c) for c in channels)
        if len(self.channels) != 4:
            raise ValueError(f"CobaMCIMBridge P0 expects 4 skip stages, got {self.channels}")
        self.lse = nn.ModuleList([
            CobaGauPosLSE(
                channels=c,
                neighbor_k=neighbor_k,
                sigma=sigma,
                hidden_ratio=hidden_ratio,
                gate_init=gate_init,
                coord_scale=coord_scale,
                dropout=dropout,
                gpe_reduce=gpe_reduce,
                dual_stream=False,
                order_index=order_index,
                stage_name=f"mcim{s}",
                use_checkpoint=use_checkpoint,
                point_chunk_size=point_chunk_size,
            ) for s, c in enumerate(self.channels)
        ])
        self.down_proj = nn.ModuleList([
            nn.Linear(self.channels[s - 1], self.channels[s]) if s > 0 else nn.Identity()
            for s in range(len(self.channels))
        ])
        self.last_stats = {}

    @staticmethod
    def _clone_point_with_feat(point: Point, feat: torch.Tensor) -> Point:
        tmp = Point(Dict(point))
        tmp.feat = feat
        if "sparse_conv_feat" in tmp.keys():
            tmp.pop("sparse_conv_feat")
        return tmp

    @staticmethod
    def _down_align(src_feat: torch.Tensor, target_point: Point, out_size: int):
        if "pooling_inverse" not in target_point.keys():
            raise KeyError("CobaMCIMBridge needs target_point.pooling_inverse for high-to-low alignment")
        cluster = target_point.pooling_inverse.long()
        if cluster.numel() != src_feat.shape[0]:
            raise ValueError(
                f"pooling_inverse length {cluster.numel()} does not match source feat length {src_feat.shape[0]}"
            )
        return torch_scatter.scatter_mean(src_feat, cluster, dim=0, dim_size=int(out_size))

    def forward(self, skip_points):
        if len(skip_points) < 4:
            raise ValueError(f"CobaMCIMBridge expects at least 4 skip points, got {len(skip_points)}")
        skip_points = list(skip_points[:4])
        prev_enhanced = None
        stats = {}

        for s, point in enumerate(skip_points):
            x = point.feat
            if x.shape[1] != self.channels[s]:
                raise ValueError(f"MCIM skip{s} expected C={self.channels[s]}, got {tuple(x.shape)}")

            mixed = x
            if s > 0 and prev_enhanced is not None:
                down = self._down_align(prev_enhanced, point, out_size=x.shape[0])
                down = self.down_proj[s](down)
                # Required GMBridge-P0 recurrence: skip_s + Down(mcim_{s-1}).
                mixed = mixed + down
                with torch.no_grad():
                    stats[f"mcim{s}_down_norm_ratio"] = float(
                        down.detach().float().norm(dim=1).mean()
                        / x.detach().float().norm(dim=1).mean().clamp_min(1e-6)
                    )
                    stats[f"mcim{s}_mixed_norm_ratio"] = float(
                        mixed.detach().float().norm(dim=1).mean()
                        / x.detach().float().norm(dim=1).mean().clamp_min(1e-6)
                    )

            tmp = self._clone_point_with_feat(point, mixed)
            enhanced = self.lse[s](tmp).feat
            delta = enhanced - x
            point["mcim_skip"] = delta
            prev_enhanced = enhanced

            with torch.no_grad():
                # This is the complete residual stored in parent.mcim_skip and
                # later consumed by decoder unpooling. Keep it separate from
                # the inner GauPos-LSE residual to avoid a same-key overwrite.
                stats[f"mcim{s}_bridge_delta_norm_ratio"] = float(
                    delta.detach().float().norm(dim=1).mean()
                    / x.detach().float().norm(dim=1).mean().clamp_min(1e-6)
                )
                for k, v in self.lse[s].last_stats.items():
                    stats[f"mcim{s}_gaupos_{k}"] = v

        stats["cuda_peak_mem_gib"] = (
            torch.cuda.max_memory_allocated(skip_points[0].feat.device) / (1024 ** 3)
            if skip_points[0].feat.is_cuda else 0.0
        )
        self.last_stats = stats
        return skip_points


class SharedMemoryAttention(nn.Module):
    """
    G1 shared-memory joint module:
        token -> memory -> token

    New front-end before memory attention:
        1) overlapping serialized windows
        2) reliability-guided banded soft rank (inside ZAwareLocalSoftReorder)
        3) aggregate repeated tokens back to serialized sequence
        4) feed reordered tokens into the original shared-memory G1 core

    Shared-memory core itself is intentionally preserved.
    """

    _unsupported_runtime_warning_emitted = False

    def __init__(
        self,
        channels_a,
        channels_b,
        num_heads,
        patch_size=1024,
        qkv_bias=True,
        attn_drop=0.0,
        proj_drop=0.0,
        order_index=0,
        enable_flash=False,
        upcast_attention=False,
        upcast_softmax=False,
        joint_dim=None,
        use_modality_embed=True,
        enable_z_reorder=True,
        z_reorder_hidden_dim=32,
        z_reorder_delta_t_max=0.5,
        z_reorder_sigma_t=0.2,
        z_reorder_xy_coarse_shift=1,
        z_reorder_min_count=8,
        z_reorder_res_clip=10.0,
        debug_nan=False,
        flash_dtype_policy="auto",
        flash_fallback_policy="raise",
        qkv_clip=None,
        memory_tokens=8,
        overlap_stride_ratio=0.5,
        z_reorder_band_radius=4,
        no_reorder_uncertainty_mode="z_stats",
        fusion_type="shared_memory",
        enable_write_vector_gate=False,
        enable_role_write_bias=False,
        role_router_temperature=1.0,
        role_bias_scale=1.0,
        write_gate_scale=0.3,
        enable_selective_write=True,
        selective_write_hidden_dim=32,
        selective_write_init_bias=0.0,
        selective_write_mode="soft",
        selective_write_threshold=0.60,
        selective_write_topk_ratio=0.25,
        selective_write_topk_min_keep=8,
        selective_write_detach_mask=False,
        analysis_enabled=False,
        analysis_collect_attention=False,
        analysis_max_windows=4,
        stage_index=0,
        enable_gate_regularization=False,
        gate_reg_warmup_epochs=0,
        gate_reg_write_weight=0.0,
        gate_reg_read_weight=0.0,
        gate_reg_alpha_weight=0.0,
        gate_reg_write_targets=None,
        gate_reg_read_targets=None,
        gate_reg_alpha_caps=None,
        enable_write_content_stopgrad=False,
        write_content_stopgrad_mode="partial",
        write_content_stopgrad_rho=0.30,
        write_content_stopgrad_stages=(0, 1, 2),
        enable_slot_prototype_write=False,
        slot_write_topk=2,
        slot_write_temperature=1.0,
        slot_write_update_scale=1.0,
        slot_write_load_balance_weight=0.0,
    ):
        super().__init__()

        self.channels_a = int(channels_a)
        self.channels_b = int(channels_b)
        self.num_heads = int(num_heads)
        self.patch_size_max = int(patch_size)
        self.order_index = int(order_index)
        self.debug_nan = bool(debug_nan)
        self.enable_flash_requested = bool(enable_flash)
        self.enable_flash = False
        self.upcast_attention = bool(upcast_attention)
        self.upcast_softmax = bool(upcast_softmax)
        self.flash_dtype_policy = str(flash_dtype_policy).lower().strip()
        self.flash_fallback_policy = str(flash_fallback_policy).lower().strip()
        self.qkv_clip = float(qkv_clip) if qkv_clip is not None else None
        self.flash_supported = False
        self.flash_backend = "torch.nn.MultiheadAttention"
        self.flash_unsupported_reason = (
            "SharedMemoryAttention currently uses torch.nn.MultiheadAttention "
            "for shared-memory read/write; FlashAttention-specific knobs are ignored."
        )

        self.overlap_stride_ratio = float(overlap_stride_ratio)
        self.z_reorder_band_radius = int(z_reorder_band_radius)
        self.no_reorder_uncertainty_mode = str(no_reorder_uncertainty_mode).lower().strip()

        self.fusion_type = str(fusion_type).lower().strip()
        if self.fusion_type not in {"shared_memory", "cpa"}:
            raise ValueError(
                f"fusion_type must be 'shared_memory' or 'cpa', got {fusion_type!r}"
            )

        self.enable_write_vector_gate = bool(enable_write_vector_gate)
        self.enable_role_write_bias = bool(enable_role_write_bias)
        self.role_router_temperature = float(role_router_temperature)
        self.role_bias_scale = float(role_bias_scale)

        # write 回到标量 residual gate
        self.write_gate_res_scale = float(write_gate_scale)

        # token-level selective write
        self.enable_selective_write = bool(enable_selective_write)
        self.selective_write_hidden_dim = int(selective_write_hidden_dim)
        self.selective_write_init_bias = float(selective_write_init_bias)

        self.selective_write_mode = str(selective_write_mode).lower().strip()
        self.selective_write_threshold = float(selective_write_threshold)
        self.selective_write_topk_ratio = float(selective_write_topk_ratio)
        self.selective_write_topk_min_keep = int(selective_write_topk_min_keep)
        self.selective_write_detach_mask = bool(selective_write_detach_mask)

        if self.selective_write_mode not in {"soft", "threshold", "topk"}:
            raise ValueError(
                f"selective_write_mode must be one of "
                f"{{'soft', 'threshold', 'topk'}}, got {selective_write_mode!r}"
            )
        if not (0.0 <= self.selective_write_threshold <= 1.0):
            raise ValueError(
                f"selective_write_threshold must be in [0, 1], got {self.selective_write_threshold}"
            )
        if not (0.0 < self.selective_write_topk_ratio <= 1.0):
            raise ValueError(
                f"selective_write_topk_ratio must be in (0, 1], got {self.selective_write_topk_ratio}"
            )
        if self.selective_write_topk_min_keep < 1:
            raise ValueError(
                f"selective_write_topk_min_keep must be >= 1, got {self.selective_write_topk_min_keep}"
            )

        if self.role_router_temperature <= 0:
            raise ValueError(
                f"role_router_temperature must be > 0, got {self.role_router_temperature}"
            )

        self.analysis_enabled = bool(analysis_enabled)
        self.analysis_collect_attention = bool(analysis_collect_attention)
        self.analysis_max_windows = int(analysis_max_windows)
        self.analysis_stage_name = "unset"
        self._analysis_cache = []

        self.stage_index = int(stage_index)

        self.enable_gate_regularization = bool(enable_gate_regularization)
        self.gate_reg_warmup_epochs = int(gate_reg_warmup_epochs)

        self.gate_reg_write_weight = float(gate_reg_write_weight)
        self.gate_reg_read_weight = float(gate_reg_read_weight)
        self.gate_reg_alpha_weight = float(gate_reg_alpha_weight)

        self.gate_reg_write_targets = (
            None if gate_reg_write_targets is None
            else tuple(float(v) for v in gate_reg_write_targets)
        )
        self.gate_reg_read_targets = (
            None if gate_reg_read_targets is None
            else tuple(float(v) for v in gate_reg_read_targets)
        )
        self.gate_reg_alpha_caps = (
            None if gate_reg_alpha_caps is None
            else tuple(float(v) for v in gate_reg_alpha_caps)
        )

        if self.gate_reg_write_targets is not None:
            if not (0 <= self.stage_index < len(self.gate_reg_write_targets)):
                raise ValueError(
                    f"stage_index={self.stage_index} is out of range for "
                    f"gate_reg_write_targets(len={len(self.gate_reg_write_targets)})"
                )
            self.gate_reg_write_target = float(self.gate_reg_write_targets[self.stage_index])
        else:
            self.gate_reg_write_target = None

        if self.gate_reg_read_targets is not None:
            if not (0 <= self.stage_index < len(self.gate_reg_read_targets)):
                raise ValueError(
                    f"stage_index={self.stage_index} is out of range for "
                    f"gate_reg_read_targets(len={len(self.gate_reg_read_targets)})"
                )
            self.gate_reg_read_target = float(self.gate_reg_read_targets[self.stage_index])
        else:
            self.gate_reg_read_target = None

        if self.gate_reg_alpha_caps is not None:
            if not (0 <= self.stage_index < len(self.gate_reg_alpha_caps)):
                raise ValueError(
                    f"stage_index={self.stage_index} is out of range for "
                    f"gate_reg_alpha_caps(len={len(self.gate_reg_alpha_caps)})"
                )
            self.gate_reg_alpha_cap = float(self.gate_reg_alpha_caps[self.stage_index])
        else:
            self.gate_reg_alpha_cap = None

        self.runtime_gate_regularization_enabled = bool(enable_gate_regularization)
        self.runtime_gate_reg_progress = 0.0

        self.enable_write_content_stopgrad = bool(enable_write_content_stopgrad)
        self.write_content_stopgrad_mode = str(write_content_stopgrad_mode).lower().strip()
        self.write_content_stopgrad_rho = float(write_content_stopgrad_rho)
        self.write_content_stopgrad_stages = tuple(sorted(int(v) for v in write_content_stopgrad_stages))
        if self.write_content_stopgrad_mode not in {"full", "partial"}:
            raise ValueError(
                f"write_content_stopgrad_mode must be one of {{'full', 'partial'}}, got {write_content_stopgrad_mode!r}"
            )
        if not (0.0 <= self.write_content_stopgrad_rho <= 1.0):
            raise ValueError(
                f"write_content_stopgrad_rho must be in [0, 1], got {self.write_content_stopgrad_rho}"
            )
        self.runtime_write_content_stopgrad_enabled = bool(enable_write_content_stopgrad)

        self.enable_slot_prototype_write = bool(enable_slot_prototype_write)
        self.slot_write_topk = int(slot_write_topk)
        self.slot_write_temperature = float(slot_write_temperature)
        self.slot_write_update_scale = float(slot_write_update_scale)
        self.slot_write_load_balance_weight = float(slot_write_load_balance_weight)
        if self.slot_write_topk < 1:
            raise ValueError(f"slot_write_topk must be >= 1, got {self.slot_write_topk}")
        if self.slot_write_temperature <= 0:
            raise ValueError(
                f"slot_write_temperature must be > 0, got {self.slot_write_temperature}"
            )
        if self.slot_write_update_scale < 0:
            raise ValueError(
                f"slot_write_update_scale must be >= 0, got {self.slot_write_update_scale}"
            )
        if self.slot_write_load_balance_weight < 0:
            raise ValueError(
                f"slot_write_load_balance_weight must be >= 0, got {self.slot_write_load_balance_weight}"
            )

        self._latest_aux_sum = None
        self._latest_aux_terms = {}
        self._latest_aux_count = 0


        if self.no_reorder_uncertainty_mode not in {"constant", "z_stats"}:
            raise ValueError(
                "no_reorder_uncertainty_mode must be one of "
                "{'constant', 'z_stats'}, got "
                f"{no_reorder_uncertainty_mode!r}"
            )

        if joint_dim is None:
            joint_dim = max(self.channels_a, self.channels_b)
        self.joint_dim = int(joint_dim)

        if self.joint_dim % self.num_heads != 0:
            raise ValueError(
                f"joint_dim={self.joint_dim} must be divisible by num_heads={self.num_heads}"
            )

        # ----- CPA kernel (for controlled replacement) -----
        # 关键修改：
        # 只有 fusion_type == "cpa" 时才真正创建 CPA 参数，
        # 避免在 shared_memory 运行时提前消耗随机数、改变后续参数初始化。
        self.cpa_attn_a = None
        self.cpa_attn_b = None
        self.cpa_gamma_a = None
        self.cpa_gamma_b = None

        if self.fusion_type == "cpa":
            self.cpa_attn_a = nn.MultiheadAttention(
                embed_dim=self.joint_dim,
                num_heads=self.num_heads,
                dropout=attn_drop,
                bias=qkv_bias,
                batch_first=True,
            )
            self.cpa_attn_b = nn.MultiheadAttention(
                embed_dim=self.joint_dim,
                num_heads=self.num_heads,
                dropout=attn_drop,
                bias=qkv_bias,
                batch_first=True,
            )
            self.cpa_gamma_a = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
            self.cpa_gamma_b = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

        self.enable_z_reorder = bool(enable_z_reorder)

        # 无论 enable_z_reorder 开或关，都保留 z_reorder 模块，
        # 关闭时只是不执行 reorder_two_patch_features，但仍可计算真实 Z 统计量。
        self.z_reorder = ZAwareLocalSoftReorder(
            hidden_dim=z_reorder_hidden_dim,
            delta_t_max=z_reorder_delta_t_max,
            sigma_t=z_reorder_sigma_t,
            xy_coarse_shift=z_reorder_xy_coarse_shift,
            min_count=z_reorder_min_count,
            res_clip=z_reorder_res_clip,
            reorder_chunk_w=1,
            band_radius=self.z_reorder_band_radius,
            pair_hidden_dim=max(16, z_reorder_hidden_dim),
            reliability_hidden_dim=max(16, z_reorder_hidden_dim),
        )

        self.use_modality_embed = bool(use_modality_embed)
        if self.use_modality_embed:
            self.mod_embed_a = nn.Parameter(torch.zeros(1, 1, self.joint_dim))
            self.mod_embed_b = nn.Parameter(torch.zeros(1, 1, self.joint_dim))
            nn.init.trunc_normal_(self.mod_embed_a, std=0.02)
            nn.init.trunc_normal_(self.mod_embed_b, std=0.02)

        self.proj_a_in = nn.Linear(self.channels_a, self.joint_dim, bias=True)
        self.proj_b_in = nn.Linear(self.channels_b, self.joint_dim, bias=True)

        self.memory_tokens = int(memory_tokens)
        self.mem_param = nn.Parameter(torch.randn(self.memory_tokens, self.joint_dim) * 0.02)

        gate_hidden_dim = max(16, self.joint_dim // 2)
        compare_dim = max(16, self.joint_dim // 2)
        self.gate_hidden_dim = gate_hidden_dim
        self.compare_dim = compare_dim
        self.budget_hidden_dim = 32

        unsupported_knobs = []
        if self.enable_flash_requested:
            unsupported_knobs.extend(
                ["enable_flash", "flash_dtype_policy", "flash_fallback_policy"]
            )
        if self.upcast_attention:
            unsupported_knobs.append("upcast_attention")
        if self.upcast_softmax:
            unsupported_knobs.append("upcast_softmax")
        if self.qkv_clip is not None:
            unsupported_knobs.append("qkv_clip")
        if unsupported_knobs and not self.__class__._unsupported_runtime_warning_emitted:
            warnings.warn(
                "SharedMemoryAttention does not support FlashAttention/runtime tensor knobs yet; "
                f"ignoring {', '.join(unsupported_knobs)} and using "
                f"{self.flash_backend} for shared-memory blocks.",
                RuntimeWarning,
                stacklevel=2,
            )
            self.__class__._unsupported_runtime_warning_emitted = True

        self.uncertainty_head = nn.Sequential(
            nn.Linear(5, gate_hidden_dim),
            nn.GELU(),
            nn.Linear(gate_hidden_dim, 1),
        )

        self.boundary_head = nn.Sequential(
            nn.Linear(3, gate_hidden_dim),
            nn.GELU(),
            nn.Linear(gate_hidden_dim, 1),
        )

        self.comp_proj_a = nn.Linear(self.joint_dim, compare_dim, bias=True)
        self.comp_proj_b = nn.Linear(self.joint_dim, compare_dim, bias=True)

        gate_in_dim = self.joint_dim + 3

        # ---- write gate: 改回标量 ----
        self.mlp_write = nn.Sequential(
            nn.Linear(gate_in_dim, gate_hidden_dim),
            nn.GELU(),
            nn.Linear(gate_hidden_dim, 1),
        )

        # ---- read gate: 先保持原来的标量版本 ----
        self.mlp_read = nn.Sequential(
            nn.Linear(gate_in_dim, gate_hidden_dim),
            nn.GELU(),
            nn.Linear(gate_hidden_dim, 1),
        )

        # ---- 新增：token-level selective write，只看 u / b / c ----
        self.selective_write_head = nn.Sequential(
            nn.Linear(3, self.selective_write_hidden_dim),
            nn.GELU(),
            nn.Linear(self.selective_write_hidden_dim, 1),
        )

        # 初始化最后一层 bias，方便控制 selective write 初始强度
        if hasattr(self.selective_write_head[-1], "bias") and self.selective_write_head[-1].bias is not None:
            nn.init.constant_(self.selective_write_head[-1].bias, self.selective_write_init_bias)

        if self.enable_role_write_bias:
            self.num_write_roles = 2
            self.role_router = nn.Sequential(
                nn.Linear(3, gate_hidden_dim),
                nn.GELU(),
                nn.Linear(gate_hidden_dim, self.num_write_roles),
            )
            self.mem_role_bias = nn.Parameter(
                torch.randn(self.num_write_roles, self.memory_tokens, self.joint_dim) * 0.01
            )
        else:
            self.num_write_roles = 1
            self.role_router = None
            self.mem_role_bias = None

        self.budget_mlp = nn.Sequential(
            nn.Linear(9, self.budget_hidden_dim),
            nn.GELU(),
            nn.Linear(self.budget_hidden_dim, 1),
        )

        self.register_buffer("lambda_a", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("lambda_b", torch.tensor(1.0, dtype=torch.float32))

        self.write_attn_a = nn.MultiheadAttention(
            embed_dim=self.joint_dim,
            num_heads=self.num_heads,
            dropout=attn_drop,
            bias=qkv_bias,
            batch_first=True,
        )
        self.write_attn_b = nn.MultiheadAttention(
            embed_dim=self.joint_dim,
            num_heads=self.num_heads,
            dropout=attn_drop,
            bias=qkv_bias,
            batch_first=True,
        )

        self.read_attn_a = nn.MultiheadAttention(
            embed_dim=self.joint_dim,
            num_heads=self.num_heads,
            dropout=attn_drop,
            bias=qkv_bias,
            batch_first=True,
        )
        self.read_attn_b = nn.MultiheadAttention(
            embed_dim=self.joint_dim,
            num_heads=self.num_heads,
            dropout=attn_drop,
            bias=qkv_bias,
            batch_first=True,
        )

        self.proj_a_out = nn.Linear(self.joint_dim, self.channels_a, bias=True)
        self.proj_b_out = nn.Linear(self.joint_dim, self.channels_b, bias=True)
        self.proj_drop = nn.Dropout(proj_drop)


    def set_analysis_mode(self, enabled=True, collect_attention=False, max_windows=4):
        self.analysis_enabled = bool(enabled)
        self.analysis_collect_attention = bool(collect_attention)
        self.analysis_max_windows = int(max_windows)

    def clear_analysis_cache(self):
        self._analysis_cache = []

    def pop_analysis_cache(self):
        out = self._analysis_cache
        self._analysis_cache = []
        return out

    def set_runtime_ablation_flags(
            self,
            gate_reg_enabled=None,
            write_stopgrad_enabled=None,
            gate_reg_progress=None,
    ):
        if gate_reg_enabled is not None:
            self.runtime_gate_regularization_enabled = (
                    bool(gate_reg_enabled) and self.enable_gate_regularization
            )
        if write_stopgrad_enabled is not None:
            self.runtime_write_content_stopgrad_enabled = (
                    bool(write_stopgrad_enabled) and self.enable_write_content_stopgrad
            )
        if gate_reg_progress is not None:
            self.runtime_gate_reg_progress = float(gate_reg_progress)

    def _reset_aux_loss(self):
        self._latest_aux_sum = None
        self._latest_aux_terms = {}
        self._latest_aux_count = 0

    def _append_aux_loss(self, loss_tensor=None, **term_values):
        if loss_tensor is not None:
            if self._latest_aux_sum is None:
                self._latest_aux_sum = loss_tensor
            else:
                self._latest_aux_sum = self._latest_aux_sum + loss_tensor
            self._latest_aux_count += 1
        for key, value in term_values.items():
            self._latest_aux_terms[key] = self._latest_aux_terms.get(key, 0.0) + float(value)

    def pop_aux_loss(self):
        if self._latest_aux_sum is None:
            self._reset_aux_loss()
            return None
        denom = max(int(self._latest_aux_count), 1)
        out = {
            "loss": self._latest_aux_sum / float(denom),
            "terms": {k: v / float(denom) for k, v in self._latest_aux_terms.items()},
        }
        self._reset_aux_loss()
        return out

    @staticmethod
    def _binary_entropy(p, eps=1e-6):
        p = p.clamp(eps, 1.0 - eps)
        return -(p * torch.log(p) + (1.0 - p) * torch.log(1.0 - p))

    def _compute_gate_regularization(self, alpha, g_read_a, g_read_b, g_write_a, g_write_b):
        if not (self.training and self.runtime_gate_regularization_enabled):
            return alpha.new_zeros(()), {}

        ramp = float(getattr(self, "runtime_gate_reg_progress", 1.0))
        if ramp <= 0.0:
            return alpha.new_zeros(()), {}

        total = alpha.new_zeros(())
        term_logs = {}

        # 1) write prior: strongest, low-mean target
        if self.gate_reg_write_weight > 0 and self.gate_reg_write_target is not None:
            write_mean = 0.5 * (g_write_a.mean() + g_write_b.mean())
            write_loss = (write_mean - self.gate_reg_write_target).pow(2)
            write_term = (ramp * self.gate_reg_write_weight) * write_loss
            total = total + write_term
            term_logs["gate_write"] = float(write_term.detach().item())

        # 2) read prior: weaker, medium-mean target
        if self.gate_reg_read_weight > 0 and self.gate_reg_read_target is not None:
            read_mean = 0.5 * (g_read_a.mean() + g_read_b.mean())
            read_loss = (read_mean - self.gate_reg_read_target).pow(2)
            read_term = (ramp * self.gate_reg_read_weight) * read_loss
            total = total + read_term
            term_logs["gate_read"] = float(read_term.detach().item())

        # 3) alpha prior: one-sided upper cap
        if self.gate_reg_alpha_weight > 0 and self.gate_reg_alpha_cap is not None:
            alpha_mean = alpha.mean()
            alpha_loss = F.relu(alpha_mean - self.gate_reg_alpha_cap).pow(2)
            alpha_term = (ramp * self.gate_reg_alpha_weight) * alpha_loss
            total = total + alpha_term
            term_logs["gate_alpha_cap"] = float(alpha_term.detach().item())

        term_logs["gate_ramp"] = ramp
        term_logs["gate_total"] = float(total.detach().item())
        return total, term_logs

    def _apply_write_content_stopgrad(self, x):
        stage_enabled = self.stage_index in set(self.write_content_stopgrad_stages)
        if not (
            self.training
            and self.runtime_write_content_stopgrad_enabled
            and stage_enabled
        ):
            return x

        if self.write_content_stopgrad_mode == "full":
            return x.detach()

        rho = self.write_content_stopgrad_rho
        return rho * x + (1.0 - rho) * x.detach()

    def _slot_write_single(self, mem_base, x_write, need_weights):
        topk = min(self.slot_write_topk, self.memory_tokens)
        x_norm = F.normalize(x_write, dim=-1, eps=1e-6)
        mem_norm = F.normalize(mem_base, dim=-1, eps=1e-6)
        slot_logits = torch.bmm(x_norm, mem_norm.transpose(1, 2)) / self.slot_write_temperature
        if topk < self.memory_tokens:
            top_idx = torch.topk(slot_logits, k=topk, dim=-1).indices
            mask = torch.full_like(slot_logits, -1.0e4)
            mask.scatter_(-1, top_idx, 0.0)
            slot_logits = slot_logits + mask
        assign = torch.softmax(slot_logits, dim=-1)
        numer = torch.einsum("wkm,wkd->wmd", assign, x_write)
        denom = assign.sum(dim=1).unsqueeze(-1).clamp_min(1e-6)
        mem_delta = numer / denom
        mem_out = mem_base + self.slot_write_update_scale * mem_delta
        attn_w = assign.transpose(1, 2) if need_weights else None
        slot_usage = assign.mean(dim=1)
        return mem_out, attn_w, slot_usage

    def _slice_attn_sample(self, attn_tensor):
        if attn_tensor is None:
            return None
        keep = min(int(attn_tensor.shape[0]), int(self.analysis_max_windows))
        return attn_tensor[:keep].detach().float().cpu()


    def _get_patch_size(self, point):
        bincount = offset2bincount(point.offset)
        K = min(
            self.patch_size_max,
            int(bincount.min().item()) if bincount.numel() > 0 else self.patch_size_max,
        )
        K = max(int(K), 1)
        return K

    def _get_window_stride(self, K: int):
        stride = max(1, int(round(K * self.overlap_stride_ratio)))
        stride = min(stride, K)
        return stride

    def _index_windows_tensor(self, x: torch.Tensor, idx_w: torch.Tensor):
        return x[idx_w]

    def _index_windows_dict(self, aux: dict, idx_w: torch.Tensor):
        return {k: v[idx_w] for k, v in aux.items()}

    def _build_overlap_window_index(self, n: int, K: int, stride: int, device):
        if n <= 0:
            raise ValueError(f"n must be > 0, got {n}")
        if K <= 0:
            raise ValueError(f"K must be > 0, got {K}")
        if stride <= 0:
            raise ValueError(f"stride must be > 0, got {stride}")

        if n <= K:
            idx = torch.arange(K, device=device)
            valid = idx < n
            idx = idx.clamp(max=max(n - 1, 0)).unsqueeze(0)
            valid = valid.unsqueeze(0)
            return idx, valid

        starts = list(range(0, max(n - K, 0) + 1, stride))
        if starts[-1] != n - K:
            starts.append(n - K)

        idx_w = []
        valid_w = []
        ar = torch.arange(K, device=device)
        for s in starts:
            idx = s + ar
            valid = idx < n
            idx = idx.clamp(max=n - 1)
            idx_w.append(idx)
            valid_w.append(valid)

        idx_w = torch.stack(idx_w, dim=0)
        valid_w = torch.stack(valid_w, dim=0)
        return idx_w, valid_w

    def _window_position_weight(self, K: int, device, dtype):
        pos = torch.arange(K, device=device, dtype=dtype)
        center = 0.5 * (K - 1)
        denom = max(center, 1.0)
        weight = 1.0 - (pos - center).abs() / denom
        return weight.clamp_min(1e-3)

    def _aggregate_overlapping_windows(
        self,
        out_w: torch.Tensor,
        idx_w: torch.Tensor,
        valid_w: torch.Tensor,
        n: int,
    ):
        Wc, K, C = out_w.shape
        out = out_w.new_zeros(n, C)
        den = out_w.new_zeros(n, 1)
        pos_w = self._window_position_weight(
            K, device=out_w.device, dtype=out_w.dtype
        ).view(1, K)

        idx_flat = idx_w.reshape(-1)

        # 关键修复：
        # 不要用 .float()，否则在 bf16 autocast 下会把 val_flat 升成 float32，
        # 进而在 index_add_ 时和 bf16 的 out/den 冲突。
        valid_flat = (valid_w.to(dtype=out_w.dtype) * pos_w).reshape(-1, 1)
        val_flat = out_w.reshape(-1, C) * valid_flat

        out.index_add_(0, idx_flat, val_flat)
        den.index_add_(0, idx_flat, valid_flat)

        out = out / den.clamp_min(1e-6)
        return out

    def _build_uncertainty(self, aux_w: dict):
        if "uncertainty" in aux_w:
            return aux_w["uncertainty"]

        x = torch.stack(
            [
                torch.log1p(aux_w["std_i"]),
                torch.log1p(aux_w["cnt_i"]),
                aux_w["res_i"],
                aux_w["z_abs_soft_gap"],
                aux_w["delta_t_abs"],
            ],
            dim=-1,
        )
        return torch.sigmoid(self.uncertainty_head(x))

    def _build_boundary(self, coord_w: torch.Tensor):
        W, K, _ = coord_w.shape
        pos = torch.linspace(0.0, 1.0, K, device=coord_w.device, dtype=coord_w.dtype)
        pos = pos.view(1, K, 1).expand(W, K, 1)

        xyz_prev = torch.roll(coord_w, shifts=1, dims=1)
        xyz_next = torch.roll(coord_w, shifts=-1, dims=1)
        xyz_prev[:, 0] = coord_w[:, 0]
        xyz_next[:, -1] = coord_w[:, -1]

        local_var = 0.5 * (
            (coord_w - xyz_prev).pow(2).mean(dim=-1, keepdim=True) +
            (xyz_next - coord_w).pow(2).mean(dim=-1, keepdim=True)
        )

        boundary_prior = (2.0 * (pos - 0.5).abs())
        feat = torch.cat([local_var, boundary_prior, coord_w[..., 2:3]], dim=-1)
        return torch.sigmoid(self.boundary_head(feat))

    def _build_conflict(self, fa_u: torch.Tensor, fb_u: torch.Tensor):
        pa = F.normalize(self.comp_proj_a(fa_u), dim=-1, eps=1e-6)
        pb = F.normalize(self.comp_proj_b(fb_u), dim=-1, eps=1e-6)
        c = 1.0 - (pa * pb).sum(dim=-1, keepdim=True).clamp(-1.0, 1.0)
        return c

    def _build_write_roles(self, u: torch.Tensor, b: torch.Tensor, c: torch.Tensor):
        if not self.enable_role_write_bias:
            ones = torch.ones_like(u)
            return ones, ones.mean(dim=1, keepdim=True)

        role_in = torch.cat([u, b, c], dim=-1)
        role_logits = self.role_router(role_in) / self.role_router_temperature
        role_probs = torch.softmax(role_logits, dim=-1)
        role_window = role_probs.mean(dim=1)
        role_window = role_window / role_window.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        return role_probs, role_window

    def _shared_write_memory(self, write_attn, mem_base, x_write, role_probs, role_window, need_weights):
        def _single_write(mem_query, x_value):
            if self.enable_slot_prototype_write:
                return self._slot_write_single(mem_query, x_value, need_weights)
            mem_out, attn_w = write_attn(
                query=mem_query,
                key=x_value,
                value=x_value,
                need_weights=need_weights,
                average_attn_weights=True,
            )
            return mem_out, attn_w, None

        if not self.enable_role_write_bias:
            mem_out, attn_w, slot_usage = _single_write(mem_base, x_write)
            return mem_out, attn_w, slot_usage

        role_outputs = []
        attn_samples = []
        slot_usages = []
        for ridx in range(self.num_write_roles):
            role_weight = role_probs[..., ridx:ridx + 1]
            mem_role = mem_base + self.role_bias_scale * self.mem_role_bias[ridx].unsqueeze(0).to(mem_base.dtype)
            mem_role_out, attn_w, slot_usage = _single_write(mem_role, role_weight * x_write)
            role_outputs.append(mem_role_out)
            if need_weights and attn_w is not None:
                attn_samples.append(attn_w)
            if slot_usage is not None:
                slot_usages.append(slot_usage)

        mem_out = 0.0
        for ridx, role_out in enumerate(role_outputs):
            mem_out = mem_out + role_window[:, ridx:ridx + 1].unsqueeze(-1) * role_out

        attn_w_out = None
        if need_weights and len(attn_samples) > 0:
            attn_w_out = sum(attn_samples) / float(len(attn_samples))

        slot_usage_out = None
        if len(slot_usages) > 0:
            slot_usage_out = 0.0
            for ridx, usage in enumerate(slot_usages):
                slot_usage_out = slot_usage_out + role_window[:, ridx:ridx + 1] * usage
        return mem_out, attn_w_out, slot_usage_out

    def _build_selective_write_mask(self, selective_score: torch.Tensor):
        """
        selective_score: [W, K, 1], already in [0, 1]
        return:
            mask:  [W, K, 1]
            debug: [W, K, 1]
        """
        if selective_score.dim() != 3 or selective_score.shape[-1] != 1:
            raise ValueError(
                f"selective_score must be [W, K, 1], got {tuple(selective_score.shape)}"
            )

        if self.selective_write_mode == "soft":
            mask = selective_score

        elif self.selective_write_mode == "threshold":
            mask = (selective_score >= self.selective_write_threshold)

        elif self.selective_write_mode == "topk":
            W, K, _ = selective_score.shape
            keep_k = max(
                self.selective_write_topk_min_keep,
                int(math.ceil(K * self.selective_write_topk_ratio)),
            )
            keep_k = min(keep_k, K)

            score_2d = selective_score.squeeze(-1)  # [W, K]
            topk_idx = torch.topk(score_2d, k=keep_k, dim=1).indices

            mask_2d = torch.zeros(
                score_2d.shape,
                device=score_2d.device,
                dtype=torch.bool,
            )
            mask_2d.scatter_(1, topk_idx, True)
            mask = mask_2d.unsqueeze(-1)

        else:
            raise RuntimeError(f"Unexpected selective_write_mode={self.selective_write_mode}")

        if self.selective_write_detach_mask and torch.is_floating_point(mask):
            mask = mask.detach()

        return mask, mask

    def _window_g1(self, xa_w, xb_w, coord_w, aux_w, K):
        fa_u = self.proj_a_in(xa_w)
        fb_u = self.proj_b_in(xb_w)

        if self.use_modality_embed:
            fa_u = fa_u + self.mod_embed_a
            fb_u = fb_u + self.mod_embed_b

        u = self._build_uncertainty(aux_w)
        b = self._build_boundary(coord_w)
        c = self._build_conflict(fa_u, fb_u)

        debug = {
            "u": u,
            "b": b,
            "c": c,
        }

        need_weights = bool(self.analysis_enabled and self.analysis_collect_attention)

        if self.fusion_type == "shared_memory":
            gate_a = torch.cat([fa_u, u, b, c], dim=-1)
            gate_b = torch.cat([fb_u, u, b, c], dim=-1)

            # ---- read gate 先保持原样 ----
            g_read_a = torch.sigmoid(self.mlp_read(gate_a))
            g_read_b = torch.sigmoid(self.mlp_read(gate_b))

            # ---- write gate 改回标量 residual ----
            g_write_a = torch.sigmoid(self.mlp_write(gate_a))  # [W, K, 1]
            g_write_b = torch.sigmoid(self.mlp_write(gate_b))  # [W, K, 1]

            scalar_scale = self.write_gate_res_scale
            write_gain_a = 1.0 + scalar_scale * (2.0 * g_write_a - 1.0)
            write_gain_b = 1.0 + scalar_scale * (2.0 * g_write_b - 1.0)

            # ---- token-level selective write: soft / threshold / topk ----
            if self.enable_selective_write:
                selective_in = torch.cat([u, b, c], dim=-1)  # [W, K, 3]

                selective_score = torch.sigmoid(self.selective_write_head(selective_in))
                s_write, s_write_debug = self._build_selective_write_mask(selective_score)

                s_write_a = s_write
                s_write_b = s_write
                s_write_a_debug = s_write_debug
                s_write_b_debug = s_write_debug
            else:
                s_write_a = torch.ones_like(g_write_a)
                s_write_b = torch.ones_like(g_write_b)
                s_write_a_debug = s_write_a
                s_write_b_debug = s_write_b

            # ---- 最终 write：标量 gate × token selective write ----
            fa_content = self._apply_write_content_stopgrad(fa_u)
            fb_content = self._apply_write_content_stopgrad(fb_u)

            fa_w = fa_content * write_gain_a
            fb_w = fb_content * write_gain_b

            if self.selective_write_mode == "soft":
                fa_w.mul_(s_write_a)
                fb_w.mul_(s_write_b)
            else:
                fa_w.masked_fill_(~s_write_a, 0)
                fb_w.masked_fill_(~s_write_b, 0)

            # ---- debug ----
            g_write_a_debug = g_write_a
            g_write_b_debug = g_write_b

            role_probs, role_window = self._build_write_roles(u=u, b=b, c=c)

            W = fa_u.shape[0]
            mem = self.mem_param.unsqueeze(0).expand(W, -1, -1)

            mem_a, write_w_a, slot_usage_a = self._shared_write_memory(
                write_attn=self.write_attn_a,
                mem_base=mem,
                x_write=fa_w,
                role_probs=role_probs,
                role_window=role_window,
                need_weights=need_weights,
            )
            mem_b, write_w_b, slot_usage_b = self._shared_write_memory(
                write_attn=self.write_attn_b,
                mem_base=mem,
                x_write=fb_w,
                role_probs=role_probs,
                role_window=role_window,
                need_weights=need_weights,
            )

            budget_feat = torch.cat(
                [
                    u.mean(dim=1),
                    b.mean(dim=1),
                    c.mean(dim=1),
                    u.max(dim=1).values,
                    b.max(dim=1).values,
                    c.max(dim=1).values,
                    u.min(dim=1).values,
                    b.min(dim=1).values,
                    c.min(dim=1).values,
                ],
                dim=-1,
            )
            alpha = torch.sigmoid(self.budget_mlp(budget_feat)).unsqueeze(1)

            gate_aux_loss, gate_aux_logs = self._compute_gate_regularization(
                alpha=alpha,
                g_read_a=g_read_a,
                g_read_b=g_read_b,
                g_write_a=g_write_a,
                g_write_b=g_write_b,
            )

            slot_balance_loss = alpha.new_zeros(())
            slot_aux_logs = {}
            if (
                    self.training
                    and self.enable_slot_prototype_write
                    and self.slot_write_load_balance_weight > 0
                    and slot_usage_a is not None
                    and slot_usage_b is not None
            ):
                uniform = slot_usage_a.new_full(slot_usage_a.shape, 1.0 / float(slot_usage_a.shape[-1]))
                lb_a = (slot_usage_a - uniform).pow(2).mean()
                lb_b = (slot_usage_b - uniform).pow(2).mean()
                slot_balance_loss = self.slot_write_load_balance_weight * 0.5 * (lb_a + lb_b)
                slot_aux_logs["slot_balance"] = float(slot_balance_loss.detach().item())
            slot_aux_logs["slot_balance_total"] = float(slot_balance_loss.detach().item())

            self._append_aux_loss(
                gate_aux_loss + slot_balance_loss,
                **gate_aux_logs,
                **slot_aux_logs,
            )

            mem_mix_a = alpha * mem_a + (1.0 - alpha) * mem
            mem_mix_b = alpha * mem_b + (1.0 - alpha) * mem

            read_a, read_w_a = self.read_attn_a(
                query=fa_u, key=mem_mix_b, value=mem_mix_b,
                need_weights=need_weights,
                average_attn_weights=True,
            )
            read_b, read_w_b = self.read_attn_b(
                query=fb_u, key=mem_mix_a, value=mem_mix_a,
                need_weights=need_weights,
                average_attn_weights=True,
            )

            fa_tilde = fa_u + g_read_a * read_a
            fb_tilde = fb_u + g_read_b * read_b

            debug.update({
                "g_write_a": g_write_a_debug,
                "g_write_b": g_write_b_debug,
                "s_write_a": s_write_a_debug,
                "s_write_b": s_write_b_debug,
                "g_read_a": g_read_a,
                "g_read_b": g_read_b,
                "alpha": alpha.expand(-1, xa_w.shape[1], -1),
            })
            if slot_usage_a is not None:
                slot_entropy_a = -(slot_usage_a.clamp_min(1e-6) * torch.log(slot_usage_a.clamp_min(1e-6))).sum(dim=-1,
                                                                                                               keepdim=True)
                slot_peak_a = slot_usage_a.max(dim=-1, keepdim=True).values
                debug["slot_entropy_a"] = slot_entropy_a.unsqueeze(1).expand(-1, xa_w.shape[1], -1)
                debug["slot_peak_a"] = slot_peak_a.unsqueeze(1).expand(-1, xa_w.shape[1], -1)
            if slot_usage_b is not None:
                slot_entropy_b = -(slot_usage_b.clamp_min(1e-6) * torch.log(slot_usage_b.clamp_min(1e-6))).sum(dim=-1,
                                                                                                               keepdim=True)
                slot_peak_b = slot_usage_b.max(dim=-1, keepdim=True).values
                debug["slot_entropy_b"] = slot_entropy_b.unsqueeze(1).expand(-1, xb_w.shape[1], -1)
                debug["slot_peak_b"] = slot_peak_b.unsqueeze(1).expand(-1, xb_w.shape[1], -1)
            if self.enable_role_write_bias:
                debug["role_stable"] = role_probs[..., 0:1]
                debug["role_detail"] = role_probs[..., 1:2]

            if need_weights:
                debug["attn_samples"] = {
                    "write_attn_a": self._slice_attn_sample(write_w_a),
                    "write_attn_b": self._slice_attn_sample(write_w_b),
                    "read_attn_a": self._slice_attn_sample(read_w_a),
                    "read_attn_b": self._slice_attn_sample(read_w_b),
                }


        else:
            # ----- CPA controlled replacement -----
            if (
                    self.cpa_attn_a is None
                    or self.cpa_attn_b is None
                    or self.cpa_gamma_a is None
                    or self.cpa_gamma_b is None
            ):
                raise RuntimeError(
                    "fusion_type='cpa' but CPA kernel is not initialized. "
                    "Please build the model with fusion_type='cpa', "
                    "or keep fusion_type='shared_memory'."
                )
            cross_a, cross_w_a = self.cpa_attn_a(
                query=fa_u, key=fb_u, value=fb_u,
                need_weights=need_weights,
                average_attn_weights=True,
            )
            cross_b, cross_w_b = self.cpa_attn_b(
                query=fb_u, key=fa_u, value=fa_u,
                need_weights=need_weights,
                average_attn_weights=True,
            )
            gamma_a = torch.sigmoid(self.cpa_gamma_a).to(cross_a.dtype)
            gamma_b = torch.sigmoid(self.cpa_gamma_b).to(cross_b.dtype)

            fa_tilde = fa_u + gamma_a * cross_a
            fb_tilde = fb_u + gamma_b * cross_b

            nan_like = torch.full_like(u, float("nan"))
            debug.update({
                "g_write_a": nan_like,
                "g_write_b": nan_like,
                "s_write_a": nan_like,
                "s_write_b": nan_like,
                "g_read_a": nan_like,
                "g_read_b": nan_like,
                "alpha": nan_like,
                "slot_entropy_a": nan_like,
                "slot_entropy_b": nan_like,
                "slot_peak_a": nan_like,
                "slot_peak_b": nan_like,
            })

            if need_weights:
                debug["attn_samples"] = {
                    "cross_attn_a": self._slice_attn_sample(cross_w_a),
                    "cross_attn_b": self._slice_attn_sample(cross_w_b),
                }

        da = self.proj_drop(self.proj_a_out(fa_tilde))
        db = self.proj_drop(self.proj_b_out(fb_tilde))
        return da, db, debug

    def _check_tensor(self, tensor, stage, patch_size):
        if self.debug_nan:
            _raise_if_non_finite(
                tensor,
                module_name=self.__class__.__name__,
                stage=stage,
                patch_size=patch_size,
                dtype=str(getattr(tensor, "dtype", "unknown")).replace("torch.", ""),
            )

    def _build_no_reorder_aux(self, point, xa: torch.Tensor):
        if self.no_reorder_uncertainty_mode == "z_stats":
            return self.z_reorder.compute_z_stats(point, return_aux=False)

        N = xa.shape[0]
        device = xa.device
        dtype = point.coord.dtype if "coord" in point.keys() else xa.dtype
        return {
            "std_i": torch.zeros(N, device=device, dtype=dtype),
            "cnt_i": torch.ones(N, device=device, dtype=dtype),
            "res_i": torch.zeros(N, device=device, dtype=dtype),
            "z_soft": torch.zeros(N, device=device, dtype=dtype),
            "z_abs_soft_gap": torch.zeros(N, device=device, dtype=dtype),
            "delta_t_abs": torch.zeros(N, device=device, dtype=dtype),
        }

    def forward(self, point, xa, xb):
        self._reset_aux_loss()
        if xa.shape[0] != xb.shape[0]:
            raise ValueError(f"xa and xb must have same N, got {xa.shape} vs {xb.shape}")
        if xa.dim() != 2 or xb.dim() != 2:
            raise ValueError(f"xa/xb must be [N,C], got {xa.shape} and {xb.shape}")

        K = self._get_patch_size(point)
        stride = self._get_window_stride(K)

        order = point.serialized_order[self.order_index]
        inverse = point.serialized_inverse[self.order_index]

        if self.enable_z_reorder:
            delta_t_all, aux_all = self.z_reorder(point, return_aux=True)
        else:
            delta_t_all = None
            aux_all = self._build_no_reorder_aux(point, xa)

        bincount = offset2bincount(point.offset)
        stat_keys = (
            "u", "b", "c",
            "g_write_a", "g_write_b",
            "s_write_a", "s_write_b",
            "g_read_a", "g_read_b",
            "alpha",
            "role_stable", "role_detail",
            "slot_entropy_a", "slot_entropy_b",
            "slot_peak_a", "slot_peak_b",
        )
        stat_serial_parts = {k: [] for k in stat_keys}
        attn_samples = []

        out_a_serial_parts = []
        out_b_serial_parts = []

        start = 0
        for n in bincount.tolist():
            serial_st = start
            serial_ed = start + n
            order_i = order[serial_st:serial_ed]

            xa_i = xa[order_i]
            xb_i = xb[order_i]
            coord_i = point.coord[order_i]

            aux_i = {
                "std_i": aux_all["std_i"][order_i],
                "cnt_i": aux_all["cnt_i"][order_i],
                "res_i": aux_all["res_i"][order_i],
                "z_abs_soft_gap": aux_all["z_abs_soft_gap"][order_i],
                "delta_t_abs": aux_all["delta_t_abs"][order_i],
            }

            start = serial_ed

            idx_w, valid_w = self._build_overlap_window_index(
                n=n,
                K=K,
                stride=stride,
                device=xa_i.device,
            )

            xa_w = self._index_windows_tensor(xa_i, idx_w)
            xb_w = self._index_windows_tensor(xb_i, idx_w)
            coord_w = self._index_windows_tensor(coord_i, idx_w)
            aux_w = self._index_windows_dict(aux_i, idx_w)

            if self.enable_z_reorder:
                xa_w, xb_w, reorder_aux = self.z_reorder.reorder_two_patch_features(
                    xa_patch=xa_w,
                    xb_patch=xb_w,
                    coord_patch=coord_w,
                    aux_patch=aux_w,
                    band_radius=self.z_reorder_band_radius,
                    return_aux=True,
                )
                aux_w["reliability"] = reorder_aux["reliability"]
                aux_w["uncertainty"] = reorder_aux["uncertainty"]

            da_w, db_w, debug_w = self._window_g1(
                xa_w=xa_w,
                xb_w=xb_w,
                coord_w=coord_w,
                aux_w=aux_w,
                K=K,
            )
            if self.analysis_enabled:
                for key in stat_keys:
                    if key in debug_w:
                        stat_i = self._aggregate_overlapping_windows(
                            out_w=debug_w[key],
                            idx_w=idx_w,
                            valid_w=valid_w,
                            n=n,
                        )
                        stat_serial_parts[key].append(stat_i)

                if self.analysis_collect_attention and ("attn_samples" in debug_w):
                    attn_samples.append(debug_w["attn_samples"])

            da_i = self._aggregate_overlapping_windows(
                out_w=da_w,
                idx_w=idx_w,
                valid_w=valid_w,
                n=n,
            )
            db_i = self._aggregate_overlapping_windows(
                out_w=db_w,
                idx_w=idx_w,
                valid_w=valid_w,
                n=n,
            )

            out_a_serial_parts.append(da_i)
            out_b_serial_parts.append(db_i)

        out_a_serial = torch.cat(out_a_serial_parts, dim=0)
        out_b_serial = torch.cat(out_b_serial_parts, dim=0)

        self._check_tensor(out_a_serial, "serial_out_a", K)
        self._check_tensor(out_b_serial, "serial_out_b", K)

        out_a = out_a_serial[inverse]
        out_b = out_b_serial[inverse]
        if self.analysis_enabled:
            root_to_stage = _get_root_to_point_inverse(point)
            entry = {
                "stage_name": self.analysis_stage_name,
                "fusion_type": self.fusion_type,
                "num_points": int(out_a.shape[0]),
                "coord": point.coord.detach().float().cpu(),
                "root_to_stage": root_to_stage.detach().cpu(),
            }

            for key in stat_keys:
                if len(stat_serial_parts[key]) == 0:
                    continue
                stat_serial = torch.cat(stat_serial_parts[key], dim=0)
                entry[key] = stat_serial[inverse].reshape(-1).detach().float().cpu()

            if self.analysis_collect_attention and len(attn_samples) > 0:
                entry["attn_samples"] = attn_samples[: self.analysis_max_windows]

            self._analysis_cache.append(entry)

        self._check_tensor(out_a, "out_a_inverse", K)
        self._check_tensor(out_b, "out_b_inverse", K)

        return out_a, out_b

class Block(PointModule):
    def __init__(
        self,
        channels,
        num_heads,
        patch_size=48,
        mlp_ratio=4.0,
        qkv_bias=True,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
        drop_path=0.0,
        norm_layer=nn.LayerNorm,
        act_layer=nn.GELU,
        pre_norm=True,
        order_index=0,
        cpe_indice_key=None,
        enable_rpe=False,
        enable_flash=True,
        upcast_attention=True,
        upcast_softmax=True,
        debug_nan=False,
        flash_dtype_policy="auto",
        flash_fallback_policy="raise",
        qkv_clip=None,
    ):
        super().__init__()
        self.channels = channels
        self.pre_norm = pre_norm
        self.cpe = PointSequential(
            spconv.SubMConv3d(channels, channels, kernel_size=3, padding=1, bias=True, indice_key=cpe_indice_key,
                              algo=ConvAlgo.Native),
            nn.Linear(channels, channels),
            norm_layer(channels),
        )
        self.norm1 = PointSequential(norm_layer(channels))
        self.attn = SerializedAttention(channels=channels, patch_size=patch_size, num_heads=num_heads,
                                        qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=proj_drop,
                                        order_index=order_index, enable_rpe=enable_rpe, enable_flash=enable_flash,
                                        upcast_attention=upcast_attention, upcast_softmax=upcast_softmax,
                                        debug_nan=debug_nan, flash_dtype_policy=flash_dtype_policy,
                                        flash_fallback_policy=flash_fallback_policy, qkv_clip=qkv_clip)
        self.norm2 = PointSequential(norm_layer(channels))
        self.mlp = PointSequential(
            MLP(in_channels=channels, hidden_channels=int(channels * mlp_ratio), out_channels=channels,
                act_layer=act_layer, drop=proj_drop))
        self.drop_path = PointSequential(DropPath(drop_path) if drop_path > 0.0 else nn.Identity())

    def forward(self, point: Point):
        shortcut = point.feat
        point = self.cpe(point)
        point.feat = shortcut + point.feat
        shortcut = point.feat
        if self.pre_norm: point = self.norm1(point)
        point = self.drop_path(self.attn(point))
        point.feat = shortcut + point.feat
        if not self.pre_norm: point = self.norm1(point)
        shortcut = point.feat
        if self.pre_norm: point = self.norm2(point)
        point = self.drop_path(self.mlp(point))
        point.feat = shortcut + point.feat
        if not self.pre_norm: point = self.norm2(point)
        point.sparse_conv_feat = point.sparse_conv_feat.replace_feature(point.feat)
        return point


class DualJointBlock(PointModule):
    def __init__(
            self,
            channels,
            num_heads,
            patch_size=128,
            mlp_ratio=4.0,
            qkv_bias=True,
            attn_drop=0.0,
            proj_drop=0.0,
            drop_path=0.0,
            norm_layer=nn.LayerNorm,
            act_layer=nn.GELU,
            pre_norm=True,
            order_index=0,
            cpe_indice_key=None,
            enable_flash=True,
            upcast_attention=False,
            upcast_softmax=False,
            fuse_mode="linear",
            joint_dim=None,
            learnable_joint_scale=True,
            joint_gate_init=0.25,
            joint_residual_scale=1.0,
            use_modality_embed=True,
            enable_z_reorder=True,
            z_reorder_hidden_dim=32,
            z_reorder_delta_t_max=0.5,
            z_reorder_sigma_t=0.2,
            z_reorder_xy_coarse_shift=1,
            z_reorder_min_count=8,
            z_reorder_res_clip=10.0,
            debug_nan=False,
            flash_dtype_policy="auto",
            flash_fallback_policy="raise",
            qkv_clip=None,
            memory_tokens=8,
            overlap_stride_ratio=0.5,
            z_reorder_band_radius=4,
            no_reorder_uncertainty_mode="z_stats",
            fusion_type="shared_memory",
            enable_write_vector_gate=False,
            enable_role_write_bias=False,
            role_router_temperature=1.0,
            role_bias_scale=1.0,
            write_gate_scale=0.3,
            enable_selective_write=False,
            selective_write_hidden_dim=32,
            selective_write_init_bias=0.0,
            selective_write_mode="soft",
            selective_write_threshold=0.60,
            selective_write_topk_ratio=0.25,
            selective_write_topk_min_keep=8,
            selective_write_detach_mask=False,
            stage_index=0,
            enable_gate_regularization=False,
            gate_reg_warmup_epochs=0,
            gate_reg_write_weight=0.0,
            gate_reg_read_weight=0.0,
            gate_reg_alpha_weight=0.0,
            gate_reg_write_targets=None,
            gate_reg_read_targets=None,
            gate_reg_alpha_caps=None,
            enable_write_content_stopgrad=False,
            write_content_stopgrad_mode="partial",
            write_content_stopgrad_rho=0.30,
            write_content_stopgrad_stages=(0, 1, 2),
            enable_slot_prototype_write=False,
            slot_write_topk=2,
            slot_write_temperature=1.0,
            slot_write_update_scale=1.0,
            slot_write_load_balance_weight=0.0,
    ):
        super().__init__()
        assert isinstance(channels, (tuple, list)) and len(channels) == 2, \
            f"DualJointBlock expects channels=(Ca,Cb), got {channels}"

        self.channels_a = int(channels[0])
        self.channels_b = int(channels[1])
        self.pre_norm = bool(pre_norm)

        self.cpe_a = PointSequential(
            spconv.SubMConv3d(
                self.channels_a,
                self.channels_a,
                kernel_size=3,
                padding=1,
                bias=True,
                indice_key=cpe_indice_key,
                algo=ConvAlgo.Native,
            ),
            nn.Linear(self.channels_a, self.channels_a),
            norm_layer(self.channels_a),
        )
        self.cpe_b = PointSequential(
            spconv.SubMConv3d(
                self.channels_b,
                self.channels_b,
                kernel_size=3,
                padding=1,
                bias=True,
                indice_key=cpe_indice_key,
                algo=ConvAlgo.Native,
            ),
            nn.Linear(self.channels_b, self.channels_b),
            norm_layer(self.channels_b),
        )

        self.norm1_a = norm_layer(self.channels_a)
        self.norm1_b = norm_layer(self.channels_b)

        # ---- fixed: dual-stream joint module must use SharedMemoryAttention ----
        self.attn = SharedMemoryAttention(
            channels_a=self.channels_a,
            channels_b=self.channels_b,
            num_heads=num_heads,
            patch_size=patch_size,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=proj_drop,
            order_index=order_index,
            enable_flash=enable_flash,
            upcast_attention=upcast_attention,
            upcast_softmax=upcast_softmax,
            joint_dim=joint_dim,
            use_modality_embed=use_modality_embed,
            enable_z_reorder=enable_z_reorder,
            z_reorder_hidden_dim=z_reorder_hidden_dim,
            z_reorder_delta_t_max=z_reorder_delta_t_max,
            z_reorder_sigma_t=z_reorder_sigma_t,
            z_reorder_xy_coarse_shift=z_reorder_xy_coarse_shift,
            z_reorder_min_count=z_reorder_min_count,
            z_reorder_res_clip=z_reorder_res_clip,
            debug_nan=debug_nan,
            flash_dtype_policy=flash_dtype_policy,
            flash_fallback_policy=flash_fallback_policy,
            qkv_clip=qkv_clip,
            memory_tokens=memory_tokens,
            overlap_stride_ratio=overlap_stride_ratio,
            z_reorder_band_radius=z_reorder_band_radius,
            no_reorder_uncertainty_mode=no_reorder_uncertainty_mode,
            fusion_type=fusion_type,
            enable_write_vector_gate=enable_write_vector_gate,
            enable_role_write_bias=enable_role_write_bias,
            role_router_temperature=role_router_temperature,
            role_bias_scale=role_bias_scale,
            write_gate_scale=write_gate_scale,
            enable_selective_write=enable_selective_write,
            selective_write_hidden_dim=selective_write_hidden_dim,
            selective_write_init_bias=selective_write_init_bias,
            selective_write_mode=selective_write_mode,
            selective_write_threshold=selective_write_threshold,
            selective_write_topk_ratio=selective_write_topk_ratio,
            selective_write_topk_min_keep=selective_write_topk_min_keep,
            selective_write_detach_mask=selective_write_detach_mask,
            stage_index=stage_index,
            enable_gate_regularization=enable_gate_regularization,
            gate_reg_warmup_epochs=gate_reg_warmup_epochs,
            gate_reg_write_weight=gate_reg_write_weight,
            gate_reg_read_weight=gate_reg_read_weight,
            gate_reg_alpha_weight=gate_reg_alpha_weight,
            gate_reg_write_targets=gate_reg_write_targets,
            gate_reg_read_targets=gate_reg_read_targets,
            gate_reg_alpha_caps=gate_reg_alpha_caps,
            enable_write_content_stopgrad=enable_write_content_stopgrad,
            write_content_stopgrad_mode=write_content_stopgrad_mode,
            write_content_stopgrad_rho=write_content_stopgrad_rho,
            write_content_stopgrad_stages=write_content_stopgrad_stages,
            enable_slot_prototype_write=enable_slot_prototype_write,
            slot_write_topk=slot_write_topk,
            slot_write_temperature=slot_write_temperature,
            slot_write_update_scale=slot_write_update_scale,
            slot_write_load_balance_weight=slot_write_load_balance_weight,
        )

        self.norm2_a = norm_layer(self.channels_a)
        self.norm2_b = norm_layer(self.channels_b)

        self.mlp_a = MLP(
            in_channels=self.channels_a,
            hidden_channels=int(self.channels_a * mlp_ratio),
            out_channels=self.channels_a,
            act_layer=act_layer,
            drop=proj_drop,
        )
        self.mlp_b = MLP(
            in_channels=self.channels_b,
            hidden_channels=int(self.channels_b * mlp_ratio),
            out_channels=self.channels_b,
            act_layer=act_layer,
            drop=proj_drop,
        )

        self.fuse = DualFuse(self.channels_a, mode=fuse_mode)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

        self.joint_residual_scale = float(joint_residual_scale)
        if not (0.0 <= self.joint_residual_scale <= 1.0):
            raise ValueError(
                f"joint_residual_scale must be in [0, 1], got {self.joint_residual_scale}"
            )

        joint_gate_init = float(joint_gate_init)
        if not (0.0 < joint_gate_init < 1.0):
            raise ValueError(f"joint_gate_init must be in (0, 1), got {joint_gate_init}")

        init_logit = math.log(joint_gate_init / (1.0 - joint_gate_init))
        if learnable_joint_scale:
            self.joint_gate_a = nn.Parameter(torch.tensor(init_logit, dtype=torch.float32))
            self.joint_gate_b = nn.Parameter(torch.tensor(init_logit, dtype=torch.float32))
        else:
            self.register_buffer("joint_gate_a", torch.tensor(init_logit, dtype=torch.float32))
            self.register_buffer("joint_gate_b", torch.tensor(init_logit, dtype=torch.float32))

    def forward(self, point):
        if "feat_lidar" not in point.keys() or "feat_hsi" not in point.keys():
            raise KeyError("DualJointBlock expects point.feat_lidar and point.feat_hsi")

        fa = point.feat_lidar
        fb = point.feat_hsi

        # branch A CPE
        shortcut_a = fa
        point.feat = fa
        point.sparse_conv_feat = point.sparse_conv_feat.replace_feature(fa)
        fa = self.cpe_a(point).feat + shortcut_a

        # branch B CPE
        shortcut_b = fb
        point.feat = fb
        point.sparse_conv_feat = point.sparse_conv_feat.replace_feature(fb)
        fb = self.cpe_b(point).feat + shortcut_b

        # joint attention
        sa, sb = fa, fb
        if self.pre_norm:
            fa = self.norm1_a(fa)
            fb = self.norm1_b(fb)

        da, db = self.attn(point, fa, fb)
        joint_scale_a = torch.sigmoid(self.joint_gate_a).to(da.dtype)
        joint_scale_b = torch.sigmoid(self.joint_gate_b).to(db.dtype)
        joint_residual_scale = da.new_tensor(self.joint_residual_scale)

        fa = sa + self.drop_path(joint_residual_scale * joint_scale_a * da)
        fb = sb + self.drop_path(joint_residual_scale * joint_scale_b * db)

        if not self.pre_norm:
            fa = self.norm1_a(fa)
            fb = self.norm1_b(fb)

        # branch MLP
        sa, sb = fa, fb
        if self.pre_norm:
            fa = self.norm2_a(fa)
            fb = self.norm2_b(fb)

        fa = sa + self.drop_path(self.mlp_a(fa))
        fb = sb + self.drop_path(self.mlp_b(fb))

        if not self.pre_norm:
            fa = self.norm2_a(fa)
            fb = self.norm2_b(fb)

        point.feat_lidar = fa
        point.feat_hsi = fb
        point.feat = self.fuse(fa, fb)
        point.sparse_conv_feat = point.sparse_conv_feat.replace_feature(point.feat)
        return point


class Embedding(PointModule):
    def __init__(self, in_channels, embed_channels, norm_layer=None, act_layer=None):
        super().__init__()
        self.in_channels = in_channels
        self.embed_channels = embed_channels
        self.stem = PointSequential(
            conv=spconv.SubMConv3d(in_channels, embed_channels, kernel_size=3, padding=1, bias=False, indice_key="stem",
                                   algo=ConvAlgo.Native)
        )
        if norm_layer is not None: self.stem.add(norm_layer(embed_channels), name="norm")
        if act_layer is not None: self.stem.add(act_layer(), name="act")

    def forward(self, point: Point):
        return self.stem(point)


# ---------------------------------------------------------------------------- #
#                   Pooling / Unpooling Modules (Standard & OA)                #
# ---------------------------------------------------------------------------- #

# --- Standard Serialized Pooling (from model.py) ---
class SerializedPooling(PointModule):
    def __init__(self, in_channels, out_channels, stride=2, norm_layer=None, act_layer=None, reduce="max",
                 shuffle_orders=True, traceable=True):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        self.reduce = reduce
        self.shuffle_orders = shuffle_orders
        self.traceable = traceable
        self.proj = nn.Linear(in_channels, out_channels)
        if norm_layer is not None: self.norm = PointSequential(norm_layer(out_channels))
        if act_layer is not None: self.act = PointSequential(act_layer())

    def forward(self, point: Point):
        pooling_depth = (math.ceil(self.stride) - 1).bit_length()
        if pooling_depth > point.serialized_depth: pooling_depth = 0
        assert {"serialized_code", "serialized_order", "serialized_inverse", "serialized_depth"}.issubset(point.keys())
        code = point.serialized_code >> pooling_depth * 3
        code_, cluster, counts = torch.unique(code[0], sorted=True, return_inverse=True, return_counts=True)
        _, indices = torch.sort(cluster)
        idx_ptr = torch.cat([counts.new_zeros(1), torch.cumsum(counts, dim=0)])
        head_indices = indices[idx_ptr[:-1]]
        code = code[:, head_indices]
        order = torch.argsort(code)
        inverse = torch.zeros_like(order).scatter_(dim=1, index=order,
                                                   src=torch.arange(0, code.shape[1], device=order.device).repeat(
                                                       code.shape[0], 1))
        if self.shuffle_orders:
            perm = torch.randperm(code.shape[0], device=code.device)
            code = code[perm]
            order = order[perm]
            inverse = inverse[perm]
        point_dict = Dict(
            feat=torch_scatter.segment_csr(self.proj(point.feat)[indices], idx_ptr, reduce=self.reduce),
            coord=torch_scatter.segment_csr(point.coord[indices], idx_ptr, reduce="mean"),
            grid_coord=point.grid_coord[head_indices] >> pooling_depth,
            serialized_code=code, serialized_order=order, serialized_inverse=inverse,
            serialized_depth=point.serialized_depth - pooling_depth,
            batch=point.batch[head_indices]
        )
        if "condition" in point.keys(): point_dict["condition"] = point.condition
        if "context" in point.keys(): point_dict["context"] = point.context
        if self.traceable:
            point_dict["pooling_inverse"] = cluster
            point_dict["pooling_parent"] = point
        point = Point(point_dict)
        if hasattr(self, 'norm'): point = self.norm(point)
        if hasattr(self, 'act'): point = self.act(point)
        point.sparsify()
        return point


# --- Standard Serialized Unpooling (from model.py) ---
class SerializedUnpooling(PointModule):
    def __init__(
        self,
        in_channels,
        skip_channels,
        out_channels,
        norm_layer=None,
        act_layer=None,
        traceable=False,
        dual_skip_channels=0,
        mcim_skip_channels=0,
        mcim_inject_gate_init=0.10,
    ):
        super().__init__()
        self.proj = nn.Linear(in_channels, out_channels)
        self.proj_skip = nn.Linear(skip_channels, out_channels)
        self.dual_skip_channels = int(dual_skip_channels)
        self.mcim_skip_channels = int(mcim_skip_channels)
        if self.dual_skip_channels > 0:
            self.proj_dual_skip = nn.Linear(self.dual_skip_channels, out_channels)
        if self.mcim_skip_channels > 0:
            self.proj_mcim_skip = nn.Linear(self.mcim_skip_channels, out_channels)
            gate_init = float(mcim_inject_gate_init)
            if not (0.0 < gate_init < 1.0):
                raise ValueError(
                    f"mcim_inject_gate_init must be in (0, 1), got {mcim_inject_gate_init}"
                )
            self.mcim_inject_logit = nn.Parameter(
                torch.tensor(math.log(gate_init / (1.0 - gate_init)), dtype=torch.float32)
            )
        self.last_stats = {}
        if norm_layer is not None:
            self.norm = norm_layer(out_channels)
        if act_layer is not None:
            self.act = act_layer()
        self.traceable = traceable

    def forward(self, point):
        parent = point.pop("pooling_parent")
        inverse = point.pop("pooling_inverse")

        point.feat = self.proj(point.feat)
        skip_feat = self.proj_skip(parent.feat)
        if self.dual_skip_channels > 0 and "skip_dual" in parent.keys():
            skip_feat = skip_feat + self.proj_dual_skip(parent.skip_dual)
        if self.mcim_skip_channels > 0 and "mcim_skip" in parent.keys():
            inject_gate = torch.sigmoid(self.mcim_inject_logit).to(skip_feat.dtype)
            projected_mcim = self.proj_mcim_skip(parent.mcim_skip)
            gated_mcim = inject_gate * projected_mcim
            with torch.no_grad():
                reference_norm = torch.linalg.vector_norm(
                    skip_feat.detach(), dim=1, dtype=torch.float32
                ).mean().clamp_min(1e-6)
                projected_norm = torch.linalg.vector_norm(
                    projected_mcim.detach(), dim=1, dtype=torch.float32
                ).mean()
                gated_norm = torch.linalg.vector_norm(
                    gated_mcim.detach(), dim=1, dtype=torch.float32
                ).mean()
                self.last_stats = {
                    "mcim_inject_gate_mean": float(inject_gate.detach().float().cpu()),
                    "mcim_projected_norm_ratio": float((projected_norm / reference_norm).cpu()),
                    "mcim_gated_inject_norm_ratio": float((gated_norm / reference_norm).cpu()),
                }
            skip_feat = skip_feat + gated_mcim
        parent.feat = skip_feat + point.feat[inverse]

        # keep sparse tensor in sync for subsequent spconv CPE
        if "sparse_conv_feat" in parent.keys():
            parent.sparse_conv_feat = parent.sparse_conv_feat.replace_feature(parent.feat)
        else:
            parent.sparsify()

        if self.traceable:
            parent["unpooling_parent"] = point
        return parent


# --- Adaptive Pooling Components (from ap_model.py) ---
class ARAggregation(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        self.fc_weight = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.BatchNorm1d(channels // reduction),
            nn.ReLU(),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, feat, idx_ptr):
        weights = self.fc_weight(feat)
        weighted_feat = feat * weights
        aggregated_feat = torch_scatter.segment_csr(
            weighted_feat, idx_ptr, reduce="sum"
        )
        return aggregated_feat


class OAPooling(PointModule):
    def __init__(self, in_channels, out_channels, stride=2, norm_layer=None, act_layer=None, shuffle_orders=True,
                 traceable=True, reduce="max"):  # added reduce arg to match signature, ignored
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        self.shuffle_orders = shuffle_orders
        self.traceable = traceable
        self.proj = nn.Linear(in_channels, out_channels)
        # Innovation: AR Module
        self.ar_module = ARAggregation(out_channels)
        if norm_layer is not None: self.norm = PointSequential(norm_layer(out_channels))
        if act_layer is not None: self.act = PointSequential(act_layer())

    def forward(self, point: Point):
        pooling_depth = (math.ceil(self.stride) - 1).bit_length()
        if pooling_depth > point.serialized_depth: pooling_depth = 0
        assert {"serialized_code", "serialized_order", "serialized_inverse", "serialized_depth"}.issubset(point.keys())
        code = point.serialized_code >> pooling_depth * 3
        code_, cluster, counts = torch.unique(code[0], sorted=True, return_inverse=True, return_counts=True)
        _, indices = torch.sort(cluster)
        idx_ptr = torch.cat([counts.new_zeros(1), torch.cumsum(counts, dim=0)])
        head_indices = indices[idx_ptr[:-1]]
        code = code[:, head_indices]
        order = torch.argsort(code)
        inverse = torch.zeros_like(order).scatter_(dim=1, index=order,
                                                   src=torch.arange(0, code.shape[1], device=order.device).repeat(
                                                       code.shape[0], 1))
        if self.shuffle_orders:
            perm = torch.randperm(code.shape[0], device=code.device)
            code = code[perm]
            order = order[perm]
            inverse = inverse[perm]

        # Adaptive Aggregation
        feat_projected = self.proj(point.feat)
        feat_sorted = feat_projected[indices]
        feat_aggregated = self.ar_module(feat_sorted, idx_ptr)

        coord_aggregated = torch_scatter.segment_csr(point.coord[indices], idx_ptr, reduce="mean")
        point_dict = Dict(
            feat=feat_aggregated,
            coord=coord_aggregated,
            grid_coord=point.grid_coord[head_indices] >> pooling_depth,
            serialized_code=code, serialized_order=order, serialized_inverse=inverse,
            serialized_depth=point.serialized_depth - pooling_depth,
            batch=point.batch[head_indices]
        )
        if "condition" in point.keys(): point_dict["condition"] = point.condition
        if "context" in point.keys(): point_dict["context"] = point.context
        if self.traceable:
            point_dict["pooling_inverse"] = cluster
            point_dict["pooling_parent"] = point
        point = Point(point_dict)
        if hasattr(self, 'norm'): point = self.norm(point)
        if hasattr(self, 'act'): point = self.act(point)
        point.sparsify()
        return point


class OAUnpooling(PointModule):
    def __init__(
        self,
        in_channels,
        skip_channels,
        out_channels,
        norm_layer=None,
        act_layer=None,
        traceable=False,
        dual_skip_channels=0,
        mcim_skip_channels=0,
        mcim_inject_gate_init=0.10,
    ):
        super().__init__()
        self.traceable = traceable
        self.dual_skip_channels = int(dual_skip_channels)
        self.mcim_skip_channels = int(mcim_skip_channels)
        if self.dual_skip_channels > 0:
            self.dual_skip_adapter = nn.Linear(self.dual_skip_channels, skip_channels)
        if self.mcim_skip_channels > 0:
            self.mcim_skip_adapter = nn.Linear(self.mcim_skip_channels, skip_channels)
            gate_init = float(mcim_inject_gate_init)
            if not (0.0 < gate_init < 1.0):
                raise ValueError(
                    f"mcim_inject_gate_init must be in (0, 1), got {mcim_inject_gate_init}"
                )
            self.mcim_inject_logit = nn.Parameter(
                torch.tensor(math.log(gate_init / (1.0 - gate_init)), dtype=torch.float32)
            )
        self.last_stats = {}
        self.fuse = nn.Sequential(
            nn.Linear(skip_channels + in_channels, out_channels),
            nn.BatchNorm1d(out_channels) if norm_layer is None else norm_layer(out_channels),
            nn.ReLU()
        )
        self.refine = spconv.SubMConv3d(
            out_channels, out_channels, kernel_size=3, padding=1, bias=False, algo=ConvAlgo.Native
        )

    def forward(self, point):
        assert "pooling_parent" in point.keys()
        assert "pooling_inverse" in point.keys()
        parent = point.pop("pooling_parent")
        inverse = point.pop("pooling_inverse")
        feat_upsampled = point.feat[inverse]
        parent_skip = parent.feat
        if self.dual_skip_channels > 0 and "skip_dual" in parent.keys():
            parent_skip = parent_skip + self.dual_skip_adapter(parent.skip_dual)
        if self.mcim_skip_channels > 0 and "mcim_skip" in parent.keys():
            inject_gate = torch.sigmoid(self.mcim_inject_logit).to(parent_skip.dtype)
            projected_mcim = self.mcim_skip_adapter(parent.mcim_skip)
            gated_mcim = inject_gate * projected_mcim
            with torch.no_grad():
                reference_norm = torch.linalg.vector_norm(
                    parent_skip.detach(), dim=1, dtype=torch.float32
                ).mean().clamp_min(1e-6)
                projected_norm = torch.linalg.vector_norm(
                    projected_mcim.detach(), dim=1, dtype=torch.float32
                ).mean()
                gated_norm = torch.linalg.vector_norm(
                    gated_mcim.detach(), dim=1, dtype=torch.float32
                ).mean()
                self.last_stats = {
                    "mcim_inject_gate_mean": float(inject_gate.detach().float().cpu()),
                    "mcim_projected_norm_ratio": float((projected_norm / reference_norm).cpu()),
                    "mcim_gated_inject_norm_ratio": float((gated_norm / reference_norm).cpu()),
                }
            parent_skip = parent_skip + gated_mcim
        feat_fused = torch.cat([feat_upsampled, parent_skip], dim=1)
        feat_fused = self.fuse(feat_fused)
        parent.feat = feat_fused
        if "sparse_conv_feat" not in parent.keys():
            parent.sparsify()
        else:
            parent.sparse_conv_feat = parent.sparse_conv_feat.replace_feature(parent.feat)
        # Geometric refinement using SubMConv3d
        parent.sparse_conv_feat = self.refine(parent.sparse_conv_feat)
        parent.feat = parent.sparse_conv_feat.features
        if self.traceable:
            parent["unpooling_parent"] = point
        return parent


# ---------------------------------------------------------------------------- #
#                               Unified Model Class                            #
# ---------------------------------------------------------------------------- #

class DualStemEmbedding(PointModule):
    """
    Dual-stream stem embedding:
    - split raw input features into LiDAR / HSI
    - each modality passes through its own PTv3-style sparse stem
    - fuse back to point.feat for downstream sparse conv / pooling
    """

    def __init__(
            self,
            lidar_in_dim,
            hsi_in_dim,
            embed_channels,
            fuse_mode="linear",
            norm_layer=None,
            act_layer=None,
    ):
        super().__init__()
        self.split_modal = DualModalSplit(
            lidar_in_dim=lidar_in_dim,
            hsi_in_dim=hsi_in_dim,
        )

        self.embedding_lidar = Embedding(
            in_channels=lidar_in_dim,
            embed_channels=embed_channels,
            norm_layer=norm_layer,
            act_layer=act_layer,
        )
        self.embedding_hsi = Embedding(
            in_channels=hsi_in_dim,
            embed_channels=embed_channels,
            norm_layer=norm_layer,
            act_layer=act_layer,
        )
        self.fuse = DualFuse(embed_channels, mode=fuse_mode)

    def forward(self, point: Point):
        feat_lidar_in, feat_hsi_in = self.split_modal(point.feat)

        # ----- lidar stem -----
        point.feat = feat_lidar_in
        point.sparse_conv_feat = point.sparse_conv_feat.replace_feature(point.feat)
        point = self.embedding_lidar(point)
        feat_lidar = point.feat

        # ----- hsi stem -----
        point.feat = feat_hsi_in
        point.sparse_conv_feat = point.sparse_conv_feat.replace_feature(point.feat)
        point = self.embedding_hsi(point)
        feat_hsi = point.feat

        # ----- write back -----
        point["feat_lidar"] = feat_lidar
        point["feat_hsi"] = feat_hsi
        point.feat = self.fuse(feat_lidar, feat_hsi)
        point.sparse_conv_feat = point.sparse_conv_feat.replace_feature(point.feat)
        return point

def _make_traceable_parent_point(point: Point) -> Point:
    """
    Build a lightweight parent Point for skip connection tracing.

    Keep fields actually needed by decoder / unpooling, and
    preserve nested pooling trace so multi-stage decoder can
    repeatedly unpool.
    """
    parent_dict = Dict(
        feat=point.feat,
        coord=point.coord,
        grid_coord=point.grid_coord,
        batch=point.batch,
        offset=point.offset,
        serialized_code=point.serialized_code,
        serialized_order=point.serialized_order,
        serialized_inverse=point.serialized_inverse,
        serialized_depth=point.serialized_depth,
    )

    if "sparse_conv_feat" in point.keys():
        parent_dict["sparse_conv_feat"] = point.sparse_conv_feat
    if "sparse_shape" in point.keys():
        parent_dict["sparse_shape"] = point.sparse_shape
    if "condition" in point.keys():
        parent_dict["condition"] = point.condition
    if "context" in point.keys():
        parent_dict["context"] = point.context

    # --- critical: preserve recursive skip chain for later decoder stages ---
    if "pooling_parent" in point.keys():
        parent_dict["pooling_parent"] = point.pooling_parent
    if "pooling_inverse" in point.keys():
        parent_dict["pooling_inverse"] = point.pooling_inverse

    return Point(parent_dict)

def _get_root_to_point_inverse(point: Point):
    """
    Return a vector of length N_root such that:
        root_to_point[i] = current stage token index that original point i belongs to

    For the root-resolution stage, this is simply arange(N_root).
    For pooled stages, compose pooling_inverse recursively along pooling_parent.
    """
    cache_key = "analysis_root_to_point_inverse"
    if cache_key in point.keys():
        return point[cache_key]

    if "pooling_parent" in point.keys() and "pooling_inverse" in point.keys():
        parent = point.pooling_parent
        root_to_parent = _get_root_to_point_inverse(parent)
        root_to_point = point.pooling_inverse.long()[root_to_parent]
    else:
        root_to_point = torch.arange(
            point.coord.shape[0],
            device=point.coord.device,
            dtype=torch.long,
        )

    point[cache_key] = root_to_point
    return root_to_point


class DualSerializedPooling(PointModule):
    """
    Dual-stream serialized pooling:
    - shared clustering / ordering
    - modality-specific pooling for feat_lidar / feat_hsi
    - fused pooled feature written to point.feat

    Memory-optimized traceable mode:
    - store a lightweight parent Point for skip connection
    - avoid retaining feat_lidar / feat_hsi in pooling_parent
    """

    def __init__(
            self,
            in_channels,
            out_channels,
            stride=2,
            norm_layer=None,
            act_layer=None,
            reduce="max",
            shuffle_orders=True,
            traceable=True,
            fuse_mode="linear",
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        self.reduce = reduce
        self.shuffle_orders = shuffle_orders
        self.traceable = traceable

        self.proj_lidar = nn.Linear(in_channels, out_channels)
        self.proj_hsi = nn.Linear(in_channels, out_channels)
        self.fuse = DualFuse(out_channels, mode=fuse_mode)
        self.skip_comp_dim = max(8, in_channels // 4)
        self.skip_proj_lidar = nn.Linear(in_channels, self.skip_comp_dim)
        self.skip_proj_hsi = nn.Linear(in_channels, self.skip_comp_dim)

        if norm_layer is not None:
            self.norm_lidar = PointSequential(norm_layer(out_channels))
            self.norm_hsi = PointSequential(norm_layer(out_channels))
        else:
            self.norm_lidar = None
            self.norm_hsi = None

        if act_layer is not None:
            self.act_lidar = PointSequential(act_layer())
            self.act_hsi = PointSequential(act_layer())
        else:
            self.act_lidar = None
            self.act_hsi = None

    def forward(self, point: Point):
        assert "feat_lidar" in point.keys() and "feat_hsi" in point.keys(), \
            "DualSerializedPooling expects point.feat_lidar and point.feat_hsi"

        pooling_depth = (math.ceil(self.stride) - 1).bit_length()
        if pooling_depth > point.serialized_depth:
            pooling_depth = 0

        assert {
            "serialized_code",
            "serialized_order",
            "serialized_inverse",
            "serialized_depth",
        }.issubset(point.keys())

        code = point.serialized_code >> (pooling_depth * 3)
        code_, cluster, counts = torch.unique(
            code[0], sorted=True, return_inverse=True, return_counts=True
        )
        _, indices = torch.sort(cluster)
        idx_ptr = torch.cat([counts.new_zeros(1), torch.cumsum(counts, dim=0)])
        head_indices = indices[idx_ptr[:-1]]

        code = code[:, head_indices]
        order = torch.argsort(code)
        inverse = torch.zeros_like(order).scatter_(
            dim=1,
            index=order,
            src=torch.arange(0, code.shape[1], device=order.device).repeat(code.shape[0], 1),
        )

        if self.shuffle_orders:
            perm = torch.randperm(code.shape[0], device=code.device)
            code = code[perm]
            order = order[perm]
            inverse = inverse[perm]

        feat_lidar = torch_scatter.segment_csr(
            self.proj_lidar(point.feat_lidar)[indices],
            idx_ptr,
            reduce=self.reduce,
        )
        feat_hsi = torch_scatter.segment_csr(
            self.proj_hsi(point.feat_hsi)[indices],
            idx_ptr,
            reduce=self.reduce,
        )

        if self.norm_lidar is not None:
            tmp = Point(Dict(feat=feat_lidar))
            tmp = self.norm_lidar(tmp)
            feat_lidar = tmp.feat

            tmp = Point(Dict(feat=feat_hsi))
            tmp = self.norm_hsi(tmp)
            feat_hsi = tmp.feat

        if self.act_lidar is not None:
            tmp = Point(Dict(feat=feat_lidar))
            tmp = self.act_lidar(tmp)
            feat_lidar = tmp.feat

            tmp = Point(Dict(feat=feat_hsi))
            tmp = self.act_hsi(tmp)
            feat_hsi = tmp.feat

        feat_fused = self.fuse(feat_lidar, feat_hsi)
        coord = torch_scatter.segment_csr(point.coord[indices], idx_ptr, reduce="mean")

        point_dict = Dict(
            feat=feat_fused,
            feat_lidar=feat_lidar,
            feat_hsi=feat_hsi,
            coord=coord,
            grid_coord=point.grid_coord[head_indices] >> pooling_depth,
            serialized_code=code,
            serialized_order=order,
            serialized_inverse=inverse,
            serialized_depth=point.serialized_depth - pooling_depth,
            batch=point.batch[head_indices],
        )

        if "condition" in point.keys():
            point_dict["condition"] = point.condition
        if "context" in point.keys():
            point_dict["context"] = point.context

        if self.traceable:
            point_dict["pooling_inverse"] = cluster
            parent = _make_traceable_parent_point(point)
            parent["skip_dual"] = torch.cat(
                [
                    self.skip_proj_lidar(point.feat_lidar),
                    self.skip_proj_hsi(point.feat_hsi),
                ],
                dim=1,
            )
            point_dict["pooling_parent"] = parent

        point = Point(point_dict)
        point.sparsify()
        return point


class DualOAPooling(PointModule):
    """
    Dual-stream OA pooling:
    - shared clustering / ordering
    - modality-specific OA aggregation for feat_lidar / feat_hsi
    - fused pooled feature written to point.feat

    Memory-optimized traceable mode:
    - store a lightweight parent Point for skip connection
    - avoid retaining feat_lidar / feat_hsi in pooling_parent
    """

    def __init__(
            self,
            in_channels,
            out_channels,
            stride=2,
            norm_layer=None,
            act_layer=None,
            shuffle_orders=True,
            traceable=True,
            reduce="max",  # compatibility only
            fuse_mode="linear",
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        self.shuffle_orders = shuffle_orders
        self.traceable = traceable
        self.reduce = reduce

        self.proj_lidar = nn.Linear(in_channels, out_channels)
        self.proj_hsi = nn.Linear(in_channels, out_channels)

        self.ar_lidar = ARAggregation(out_channels)
        self.ar_hsi = ARAggregation(out_channels)

        self.fuse = DualFuse(out_channels, mode=fuse_mode)
        self.skip_comp_dim = max(8, in_channels // 4)
        self.skip_proj_lidar = nn.Linear(in_channels, self.skip_comp_dim)
        self.skip_proj_hsi = nn.Linear(in_channels, self.skip_comp_dim)

        if norm_layer is not None:
            self.norm_lidar = PointSequential(norm_layer(out_channels))
            self.norm_hsi = PointSequential(norm_layer(out_channels))
        else:
            self.norm_lidar = None
            self.norm_hsi = None

        if act_layer is not None:
            self.act_lidar = PointSequential(act_layer())
            self.act_hsi = PointSequential(act_layer())
        else:
            self.act_lidar = None
            self.act_hsi = None

    def forward(self, point: Point):
        assert "feat_lidar" in point.keys() and "feat_hsi" in point.keys(), \
            "DualOAPooling expects point.feat_lidar and point.feat_hsi"

        pooling_depth = (math.ceil(self.stride) - 1).bit_length()
        if pooling_depth > point.serialized_depth:
            pooling_depth = 0

        assert {
            "serialized_code",
            "serialized_order",
            "serialized_inverse",
            "serialized_depth",
        }.issubset(point.keys())

        code = point.serialized_code >> (pooling_depth * 3)
        code_, cluster, counts = torch.unique(
            code[0], sorted=True, return_inverse=True, return_counts=True
        )

        _, indices = torch.sort(cluster)
        idx_ptr = torch.cat([counts.new_zeros(1), torch.cumsum(counts, dim=0)])
        head_indices = indices[idx_ptr[:-1]]

        code = code[:, head_indices]
        order = torch.argsort(code)
        inverse = torch.zeros_like(order).scatter_(
            dim=1,
            index=order,
            src=torch.arange(0, code.shape[1], device=order.device).repeat(code.shape[0], 1),
        )

        if self.shuffle_orders:
            perm = torch.randperm(code.shape[0], device=code.device)
            code = code[perm]
            order = order[perm]
            inverse = inverse[perm]

        feat_lidar_proj = self.proj_lidar(point.feat_lidar)
        feat_hsi_proj = self.proj_hsi(point.feat_hsi)

        feat_lidar_pool = self.ar_lidar(feat_lidar_proj[indices], idx_ptr)
        feat_hsi_pool = self.ar_hsi(feat_hsi_proj[indices], idx_ptr)

        if self.norm_lidar is not None:
            tmp = Point(Dict(feat=feat_lidar_pool))
            tmp = self.norm_lidar(tmp)
            feat_lidar_pool = tmp.feat

            tmp = Point(Dict(feat=feat_hsi_pool))
            tmp = self.norm_hsi(tmp)
            feat_hsi_pool = tmp.feat

        if self.act_lidar is not None:
            tmp = Point(Dict(feat=feat_lidar_pool))
            tmp = self.act_lidar(tmp)
            feat_lidar_pool = tmp.feat

            tmp = Point(Dict(feat=feat_hsi_pool))
            tmp = self.act_hsi(tmp)
            feat_hsi_pool = tmp.feat

        feat_fused_pool = self.fuse(feat_lidar_pool, feat_hsi_pool)

        coord_pool = torch_scatter.segment_csr(
            point.coord[indices],
            idx_ptr,
            reduce="mean",
        )

        point_dict = Dict(
            feat=feat_fused_pool,
            feat_lidar=feat_lidar_pool,
            feat_hsi=feat_hsi_pool,
            coord=coord_pool,
            grid_coord=point.grid_coord[head_indices] >> pooling_depth,
            serialized_code=code,
            serialized_order=order,
            serialized_inverse=inverse,
            serialized_depth=point.serialized_depth - pooling_depth,
            batch=point.batch[head_indices],
        )

        if "condition" in point.keys():
            point_dict["condition"] = point.condition
        if "context" in point.keys():
            point_dict["context"] = point.context

        if self.traceable:
            point_dict["pooling_inverse"] = cluster
            parent = _make_traceable_parent_point(point)
            parent["skip_dual"] = torch.cat(
                [
                    self.skip_proj_lidar(point.feat_lidar),
                    self.skip_proj_hsi(point.feat_hsi),
                ],
                dim=1,
            )
            point_dict["pooling_parent"] = parent

        point = Point(point_dict)
        point.sparsify()
        return point


class UnifiedPointTransformerV3(PointModule):
    def __init__(
            self,
            in_channels=6,
            order=("z", "z-trans", "hilbert", "hilbert-trans"),
            stride=(2, 2, 2, 2),
            enc_depths=(2, 2, 2, 6, 2),
            enc_channels=(32, 64, 128, 256, 512),
            enc_num_head=(2, 4, 8, 16, 32),
            enc_patch_size=(512, 512, 512, 512, 512),
            dec_depths=(2, 2, 2, 2),
            dec_channels=(64, 64, 128, 256),
            dec_num_head=(4, 4, 8, 16),
            dec_patch_size=(512, 512, 512, 512),
            mlp_ratio=4,
            qkv_bias=True,
            qk_scale=None,
            attn_drop=0.0,
            proj_drop=0.0,
            drop_path=0.3,
            pre_norm=True,
            shuffle_orders=True,
            enable_rpe=False,
            enable_flash=False,
            upcast_attention=False,
            upcast_softmax=False,
            cls_mode=False,
            pdnorm_bn=False,
            pdnorm_ln=False,
            pdnorm_decouple=True,
            pdnorm_adaptive=False,
            pdnorm_affine=True,
            pdnorm_conditions=("ScanNet", "S3DIS", "Structured3D"),
            num_classes=None,
            enable_oa_pooling=False,
            dual_stream=True,
            lidar_in_dim=5,
            hsi_in_dim=32,
            dual_fuse_mode="linear",
            use_joint_modality_embed=True,
            joint_dim=None,
            enc_joint_dim=(16, 32, 48, 48, 64),
            learnable_joint_scale=True,
            enc_joint_gate_init=(0.30, 0.25, 0.20, 0.10, 0.10),
            enc_joint_residual_scale=(1.0, 1.0, 0.75, 0.35, 0.25),
            enable_z_reorder=True,
            z_reorder_hidden_dim=32,
            z_reorder_delta_t_max=0.25,
            z_reorder_sigma_t=0.5,
            z_reorder_xy_coarse_shift=1,
            z_reorder_min_count=8,
            z_reorder_res_clip=10.0,
            debug_nan=False,
            flash_dtype_policy="auto",
            flash_fallback_policy="raise",
            qkv_clip=None,
            memory_tokens=8,
            overlap_stride_ratio=0.5,
            z_reorder_band_radius=4,
            no_reorder_uncertainty_mode="z_stats",
            fusion_type="shared_memory",
            enable_write_vector_gate=False,
            enable_role_write_bias=False,
            role_router_temperature=1.0,
            role_bias_scale=1.0,
            write_gate_scale=0.3,
            enable_selective_write=False,
            selective_write_hidden_dim=32,
            selective_write_init_bias=0.0,
            selective_write_mode="soft",
            selective_write_threshold=0.60,
            selective_write_topk_ratio=0.25,
            selective_write_topk_min_keep=8,
            selective_write_detach_mask=False,
            enable_gate_regularization=False,
            gate_reg_warmup_epochs=0,
            gate_reg_write_weight=0.0,
            gate_reg_read_weight=0.0,
            gate_reg_alpha_weight=0.0,
            gate_reg_write_targets=(0.18, 0.20, 0.24, 0.30, 0.36),
            gate_reg_read_targets=(0.26, 0.28, 0.32, 0.38, 0.42),
            gate_reg_alpha_caps=(0.22, 0.24, 0.28, 0.34, 0.40),
            enable_write_content_stopgrad=False,
            write_content_stopgrad_mode="partial",
            write_content_stopgrad_rho=0.30,
            write_content_stopgrad_stages=(0, 1, 2),
            enable_slot_prototype_write=False,
            slot_write_topk=2,
            slot_write_temperature=1.0,
            slot_write_update_scale=1.0,
            slot_write_load_balance_weight=0.0,
            enable_coba_gaupos_lse=False,
            enable_coba_mcim_bridge=False,
            coba_gaupos_stages=(1, 2, 3, 4),
            coba_neighbor_k=16,
            coba_sigma=0.2,
            coba_hidden_ratio=1.0,
            coba_gate_init=0.05,
            coba_coord_scale=1.0,
            coba_dropout=0.0,
            coba_gpe_reduce="max",
            coba_order_index=0,
            coba_inject_mcim_to_decoder=True,
            coba_mcim_inject_gate_init=0.10,
            coba_use_checkpoint=True,
            coba_point_chunk_size=16384,
    ):
        super().__init__()
        self.num_stages = len(enc_depths)
        self.order = [order] if isinstance(order, str) else order
        self.cls_mode = cls_mode
        self.shuffle_orders = shuffle_orders
        self.num_classes = num_classes

        self.enable_oa_pooling = enable_oa_pooling
        self.enable_flash = enable_flash
        self.dual_stream = dual_stream
        self.dual_fuse_mode = dual_fuse_mode
        self.debug_nan = bool(debug_nan)
        self.flash_dtype_policy = str(flash_dtype_policy).lower().strip()
        self.flash_fallback_policy = str(flash_fallback_policy).lower().strip()
        self.qkv_clip = qkv_clip
        self.learnable_joint_scale = bool(learnable_joint_scale)

        # 2026/3/13/21:15 move joint regularization to per-stage settings so late semantic stages fuse more conservatively.
        if enc_joint_dim is None:
            if joint_dim is None:
                enc_joint_dim = (16, 32, 48, 48, 64)
            elif isinstance(joint_dim, (tuple, list)):
                enc_joint_dim = tuple(int(v) for v in joint_dim)
            else:
                enc_joint_dim = tuple(int(joint_dim) for _ in range(self.num_stages))

        def _normalize_stage_tuple(name, value, default, caster):
            if value is None:
                value = default
            elif isinstance(value, (int, float)) and not isinstance(value, bool):
                value = tuple(caster(value) for _ in range(self.num_stages))
            else:
                value = tuple(caster(v) for v in value)
            if len(value) != self.num_stages:
                raise ValueError(
                    f"{name} length must equal num_stages({self.num_stages}), got {len(value)}"
                )
            return value

        self.enc_joint_dim = _normalize_stage_tuple(
            "enc_joint_dim", enc_joint_dim, (16, 32, 48, 48, 64), int
        )
        self.enc_joint_gate_init = _normalize_stage_tuple(
            "enc_joint_gate_init", enc_joint_gate_init, (0.30, 0.25, 0.20, 0.10, 0.10), float
        )
        self.enc_joint_residual_scale = _normalize_stage_tuple(
            "enc_joint_residual_scale",
            enc_joint_residual_scale,
            (1.0, 1.0, 0.75, 0.35, 0.25),
            float,
        )
        for idx, gate_init in enumerate(self.enc_joint_gate_init):
            if not (0.0 < gate_init < 1.0):
                raise ValueError(
                    f"enc_joint_gate_init[{idx}] must be in (0, 1), got {gate_init}"
                )
        for idx, residual_scale in enumerate(self.enc_joint_residual_scale):
            if not (0.0 <= residual_scale <= 1.0):
                raise ValueError(
                    f"enc_joint_residual_scale[{idx}] must be in [0, 1], got {residual_scale}"
                )

        # new learnable Z-aware local reorder config
        self.enable_z_reorder = enable_z_reorder
        self.z_reorder_hidden_dim = z_reorder_hidden_dim
        self.z_reorder_delta_t_max = z_reorder_delta_t_max
        self.z_reorder_sigma_t = z_reorder_sigma_t
        self.z_reorder_xy_coarse_shift = z_reorder_xy_coarse_shift
        self.z_reorder_min_count = z_reorder_min_count
        self.z_reorder_res_clip = z_reorder_res_clip
        self.memory_tokens = int(memory_tokens)
        self.overlap_stride_ratio = float(overlap_stride_ratio)
        self.z_reorder_band_radius = int(z_reorder_band_radius)
        self.no_reorder_uncertainty_mode = str(no_reorder_uncertainty_mode).lower().strip()

        self.fusion_type = str(fusion_type).lower().strip()
        if self.fusion_type not in {"shared_memory", "cpa"}:
            raise ValueError(
                f"fusion_type must be 'shared_memory' or 'cpa', got {fusion_type!r}"
            )

        # ===== 修复：把 write-gate / role-aware memory 参数挂到 model 实例上 =====
        self.enable_write_vector_gate = bool(enable_write_vector_gate)
        self.enable_role_write_bias = bool(enable_role_write_bias)
        self.role_router_temperature = float(role_router_temperature)
        self.role_bias_scale = float(role_bias_scale)
        self.write_gate_scale = float(write_gate_scale)

        self.enable_selective_write = bool(enable_selective_write)
        self.selective_write_hidden_dim = int(selective_write_hidden_dim)
        self.selective_write_init_bias = float(selective_write_init_bias)

        self.enable_gate_regularization = bool(enable_gate_regularization)
        self.gate_reg_warmup_epochs = int(gate_reg_warmup_epochs)
        self.gate_reg_write_weight = float(gate_reg_write_weight)
        self.gate_reg_read_weight = float(gate_reg_read_weight)
        self.gate_reg_alpha_weight = float(gate_reg_alpha_weight)

        self.gate_reg_write_targets = _normalize_stage_tuple(
            "gate_reg_write_targets",
            gate_reg_write_targets,
            (0.18, 0.20, 0.24, 0.30, 0.36),
            float,
        )
        self.gate_reg_read_targets = _normalize_stage_tuple(
            "gate_reg_read_targets",
            gate_reg_read_targets,
            (0.26, 0.28, 0.32, 0.38, 0.42),
            float,
        )
        self.gate_reg_alpha_caps = _normalize_stage_tuple(
            "gate_reg_alpha_caps",
            gate_reg_alpha_caps,
            (0.22, 0.24, 0.28, 0.34, 0.40),
            float,
        )

        self.enable_write_content_stopgrad = bool(enable_write_content_stopgrad)
        self.write_content_stopgrad_mode = str(write_content_stopgrad_mode).lower().strip()
        self.write_content_stopgrad_rho = float(write_content_stopgrad_rho)
        self.write_content_stopgrad_stages = tuple(sorted(int(v) for v in write_content_stopgrad_stages))
        if self.write_content_stopgrad_mode not in {"full", "partial"}:
            raise ValueError(
                f"write_content_stopgrad_mode must be one of {{'full', 'partial'}}, got {write_content_stopgrad_mode!r}"
            )
        if not (0.0 <= self.write_content_stopgrad_rho <= 1.0):
            raise ValueError(
                f"write_content_stopgrad_rho must be in [0, 1], got {self.write_content_stopgrad_rho}"
            )
        if any((s < 0 or s >= self.num_stages) for s in self.write_content_stopgrad_stages):
            raise ValueError(
                f"write_content_stopgrad_stages must be within [0, {self.num_stages - 1}], got {self.write_content_stopgrad_stages}"
            )

        self.enable_slot_prototype_write = bool(enable_slot_prototype_write)
        self.slot_write_topk = int(slot_write_topk)
        self.slot_write_temperature = float(slot_write_temperature)
        self.slot_write_update_scale = float(slot_write_update_scale)
        self.slot_write_load_balance_weight = float(slot_write_load_balance_weight)

        # CoBa-GMBridge-P0 switches. Disabled by default to preserve base behavior.
        self.enable_coba_gaupos_lse = bool(enable_coba_gaupos_lse)
        self.enable_coba_mcim_bridge = bool(enable_coba_mcim_bridge)
        self.coba_gaupos_stages = tuple(sorted(int(s) for s in coba_gaupos_stages))
        self.coba_neighbor_k = int(coba_neighbor_k)
        self.coba_sigma = float(coba_sigma)
        self.coba_hidden_ratio = float(coba_hidden_ratio)
        self.coba_gate_init = float(coba_gate_init)
        self.coba_coord_scale = float(coba_coord_scale)
        self.coba_dropout = float(coba_dropout)
        self.coba_gpe_reduce = str(coba_gpe_reduce).lower().strip()
        self.coba_order_index = int(coba_order_index)
        self.coba_inject_mcim_to_decoder = bool(coba_inject_mcim_to_decoder)
        self.coba_mcim_inject_gate_init = float(coba_mcim_inject_gate_init)
        self.coba_use_checkpoint = bool(coba_use_checkpoint)
        self.coba_point_chunk_size = int(coba_point_chunk_size)
        if self.coba_gpe_reduce not in {"max", "mean"}:
            raise ValueError(f"coba_gpe_reduce must be 'max' or 'mean', got {coba_gpe_reduce!r}")
        if self.coba_point_chunk_size < 1:
            raise ValueError(
                f"coba_point_chunk_size must be >= 1, got {coba_point_chunk_size}"
            )
        if not (0.0 < self.coba_mcim_inject_gate_init < 1.0):
            raise ValueError(
                "coba_mcim_inject_gate_init must be in (0, 1), got "
                f"{coba_mcim_inject_gate_init}"
            )

        if self.slot_write_topk < 1:
            raise ValueError(f"slot_write_topk must be >= 1, got {self.slot_write_topk}")
        if self.slot_write_temperature <= 0:
            raise ValueError(
                f"slot_write_temperature must be > 0, got {self.slot_write_temperature}"
            )
        if self.slot_write_update_scale < 0:
            raise ValueError(
                f"slot_write_update_scale must be >= 0, got {self.slot_write_update_scale}"
            )
        if self.slot_write_load_balance_weight < 0:
            raise ValueError(
                f"slot_write_load_balance_weight must be >= 0, got {self.slot_write_load_balance_weight}"
            )

        self.selective_write_mode = str(selective_write_mode).lower().strip()
        self.selective_write_threshold = float(selective_write_threshold)
        self.selective_write_topk_ratio = float(selective_write_topk_ratio)
        self.selective_write_topk_min_keep = int(selective_write_topk_min_keep)
        self.selective_write_detach_mask = bool(selective_write_detach_mask)

        if self.selective_write_mode not in {"soft", "threshold", "topk"}:
            raise ValueError(
                f"selective_write_mode must be one of "
                f"{{'soft', 'threshold', 'topk'}}, got {selective_write_mode!r}"
            )
        if not (0.0 <= self.selective_write_threshold <= 1.0):
            raise ValueError(
                f"selective_write_threshold must be in [0, 1], got {self.selective_write_threshold}"
            )
        if not (0.0 < self.selective_write_topk_ratio <= 1.0):
            raise ValueError(
                f"selective_write_topk_ratio must be in (0, 1], got {self.selective_write_topk_ratio}"
            )
        if self.selective_write_topk_min_keep < 1:
            raise ValueError(
                f"selective_write_topk_min_keep must be >= 1, got {self.selective_write_topk_min_keep}"
            )

        if self.role_router_temperature <= 0:
            raise ValueError(
                f"role_router_temperature must be > 0, got {self.role_router_temperature}"
            )

        if pdnorm_bn:
            bn_layer = partial(
                PDNorm,
                norm_layer=partial(
                    nn.BatchNorm1d,
                    eps=1e-3,
                    momentum=0.01,
                    affine=pdnorm_affine,
                ),
                conditions=pdnorm_conditions,
                decouple=pdnorm_decouple,
                adaptive=pdnorm_adaptive,
            )
        else:
            bn_layer = partial(nn.BatchNorm1d, eps=1e-3, momentum=0.01)

        if pdnorm_ln:
            ln_layer = partial(
                PDNorm,
                norm_layer=partial(nn.LayerNorm, elementwise_affine=pdnorm_affine),
                conditions=pdnorm_conditions,
                decouple=pdnorm_decouple,
                adaptive=pdnorm_adaptive,
            )
        else:
            ln_layer = nn.LayerNorm

        act_layer = nn.GELU

        # single-stream fallback
        self.embedding = Embedding(
            in_channels=in_channels,
            embed_channels=enc_channels[0],
            norm_layer=bn_layer,
            act_layer=act_layer,
        )

        # dual-stream stem
        if self.dual_stream:
            self.dual_stem = DualStemEmbedding(
                lidar_in_dim=lidar_in_dim,
                hsi_in_dim=hsi_in_dim,
                embed_channels=enc_channels[0],
                fuse_mode=self.dual_fuse_mode,
                norm_layer=bn_layer,
                act_layer=act_layer,
            )
        else:
            self.dual_stem = None

        # pooling / unpooling
        if self.enable_oa_pooling:
            PoolLayer = OAPooling
            UnpoolLayer = OAUnpooling
        else:
            PoolLayer = SerializedPooling
            UnpoolLayer = SerializedUnpooling

        # encoder
        enc_drop_path = [x.item() for x in torch.linspace(0, drop_path, sum(enc_depths))]
        self.enc = PointSequential()
        for s in range(self.num_stages):
            enc_drop_path_ = enc_drop_path[sum(enc_depths[:s]): sum(enc_depths[: s + 1])]
            enc = PointSequential()

            if s > 0:
                if self.dual_stream:
                    if self.enable_oa_pooling:
                        enc.add(
                            DualOAPooling(
                                in_channels=enc_channels[s - 1],
                                out_channels=enc_channels[s],
                                stride=stride[s - 1],
                                norm_layer=bn_layer,
                                act_layer=act_layer,
                                shuffle_orders=shuffle_orders,
                                traceable=True,
                                fuse_mode=self.dual_fuse_mode,
                            ),
                            name="down",
                        )
                    else:
                        enc.add(
                            DualSerializedPooling(
                                in_channels=enc_channels[s - 1],
                                out_channels=enc_channels[s],
                                stride=stride[s - 1],
                                norm_layer=bn_layer,
                                act_layer=act_layer,
                                reduce="max",
                                shuffle_orders=shuffle_orders,
                                traceable=True,
                                fuse_mode=self.dual_fuse_mode,
                            ),
                            name="down",
                        )
                else:
                    enc.add(
                        PoolLayer(
                            in_channels=enc_channels[s - 1],
                            out_channels=enc_channels[s],
                            stride=stride[s - 1],
                            norm_layer=bn_layer,
                            act_layer=act_layer,
                        ),
                        name="down",
                    )

            if (
                s > 0
                and self.enable_coba_gaupos_lse
                and s in self.coba_gaupos_stages
            ):
                enc.add(
                    CobaGauPosLSE(
                        channels=enc_channels[s],
                        neighbor_k=self.coba_neighbor_k,
                        sigma=self.coba_sigma,
                        hidden_ratio=self.coba_hidden_ratio,
                        gate_init=self.coba_gate_init,
                        coord_scale=self.coba_coord_scale,
                        dropout=self.coba_dropout,
                        gpe_reduce=self.coba_gpe_reduce,
                        dual_stream=self.dual_stream,
                        fuse_mode=self.dual_fuse_mode,
                        order_index=self.coba_order_index,
                        stage_name=f"enc{s}",
                        use_checkpoint=self.coba_use_checkpoint,
                        point_chunk_size=self.coba_point_chunk_size,
                    ),
                    name=f"coba_gaupos{s}",
                )

            for i in range(enc_depths[s]):
                if self.dual_stream:
                    stage_joint_dim = self.enc_joint_dim[s]
                    stage_joint_gate_init = self.enc_joint_gate_init[s]
                    stage_joint_residual_scale = self.enc_joint_residual_scale[s]
                    block = DualJointBlock(
                        channels=(enc_channels[s], enc_channels[s]),
                        num_heads=enc_num_head[s],
                        patch_size=enc_patch_size[s],
                        mlp_ratio=mlp_ratio,
                        qkv_bias=qkv_bias,
                        attn_drop=attn_drop,
                        proj_drop=proj_drop,
                        drop_path=enc_drop_path_[i],
                        norm_layer=ln_layer,
                        act_layer=act_layer,
                        pre_norm=pre_norm,
                        order_index=i % len(self.order),
                        cpe_indice_key=f"stage{s}",
                        enable_flash=self.enable_flash,
                        upcast_attention=upcast_attention,
                        upcast_softmax=upcast_softmax,
                        fuse_mode=self.dual_fuse_mode,
                        joint_dim=stage_joint_dim,
                        learnable_joint_scale=self.learnable_joint_scale,
                        joint_gate_init=stage_joint_gate_init,
                        joint_residual_scale=stage_joint_residual_scale,
                        use_modality_embed=use_joint_modality_embed,
                        enable_z_reorder=self.enable_z_reorder,
                        z_reorder_hidden_dim=self.z_reorder_hidden_dim,
                        z_reorder_delta_t_max=self.z_reorder_delta_t_max,
                        z_reorder_sigma_t=self.z_reorder_sigma_t,
                        z_reorder_xy_coarse_shift=self.z_reorder_xy_coarse_shift,
                        z_reorder_min_count=self.z_reorder_min_count,
                        z_reorder_res_clip=self.z_reorder_res_clip,
                        debug_nan=self.debug_nan,
                        flash_dtype_policy=self.flash_dtype_policy,
                        flash_fallback_policy=self.flash_fallback_policy,
                        qkv_clip=self.qkv_clip,
                        memory_tokens=self.memory_tokens,
                        overlap_stride_ratio=self.overlap_stride_ratio,
                        z_reorder_band_radius=self.z_reorder_band_radius,
                        no_reorder_uncertainty_mode=self.no_reorder_uncertainty_mode,
                        fusion_type=self.fusion_type,
                        enable_write_vector_gate=self.enable_write_vector_gate,
                        enable_role_write_bias=self.enable_role_write_bias,
                        role_router_temperature=self.role_router_temperature,
                        role_bias_scale=self.role_bias_scale,
                        write_gate_scale=self.write_gate_scale,
                        enable_selective_write=self.enable_selective_write,
                        selective_write_hidden_dim=self.selective_write_hidden_dim,
                        selective_write_init_bias=self.selective_write_init_bias,
                        selective_write_mode=self.selective_write_mode,
                        selective_write_threshold=self.selective_write_threshold,
                        selective_write_topk_ratio=self.selective_write_topk_ratio,
                        selective_write_topk_min_keep=self.selective_write_topk_min_keep,
                        selective_write_detach_mask=self.selective_write_detach_mask,
                        stage_index=s,
                        enable_gate_regularization=self.enable_gate_regularization,
                        gate_reg_warmup_epochs=self.gate_reg_warmup_epochs,
                        gate_reg_write_weight=self.gate_reg_write_weight,
                        gate_reg_read_weight=self.gate_reg_read_weight,
                        gate_reg_alpha_weight=self.gate_reg_alpha_weight,
                        gate_reg_write_targets=self.gate_reg_write_targets,
                        gate_reg_read_targets=self.gate_reg_read_targets,
                        gate_reg_alpha_caps=self.gate_reg_alpha_caps,
                        enable_write_content_stopgrad=self.enable_write_content_stopgrad,
                        write_content_stopgrad_mode=self.write_content_stopgrad_mode,
                        write_content_stopgrad_rho=self.write_content_stopgrad_rho,
                        write_content_stopgrad_stages=self.write_content_stopgrad_stages,
                        enable_slot_prototype_write=self.enable_slot_prototype_write,
                        slot_write_topk=self.slot_write_topk,
                        slot_write_temperature=self.slot_write_temperature,
                        slot_write_update_scale=self.slot_write_update_scale,
                        slot_write_load_balance_weight=self.slot_write_load_balance_weight,
                    )
                else:
                    block = Block(
                        channels=enc_channels[s],
                        num_heads=enc_num_head[s],
                        patch_size=enc_patch_size[s],
                        mlp_ratio=mlp_ratio,
                        qkv_bias=qkv_bias,
                        qk_scale=qk_scale,
                        attn_drop=attn_drop,
                        proj_drop=proj_drop,
                        drop_path=enc_drop_path_[i],
                        norm_layer=ln_layer,
                        act_layer=act_layer,
                        pre_norm=pre_norm,
                        order_index=i % len(self.order),
                        cpe_indice_key=f"stage{s}",
                        enable_rpe=enable_rpe,
                        enable_flash=enable_flash,
                        upcast_attention=upcast_attention,
                        upcast_softmax=upcast_softmax,
                        debug_nan=self.debug_nan,
                        flash_dtype_policy=self.flash_dtype_policy,
                        flash_fallback_policy=self.flash_fallback_policy,
                        qkv_clip=self.qkv_clip,
                    )
                enc.add(block, name=f"block{i}")

            if len(enc) != 0:
                self.enc.add(module=enc, name=f"enc{s}")

        # decoder keeps single-stream
        if not self.cls_mode:
            dec_drop_path = [x.item() for x in torch.linspace(0, drop_path, sum(dec_depths))]
            self.dec = PointSequential()
            dec_channels = list(dec_channels) + [enc_channels[-1]]

            for s in reversed(range(self.num_stages - 1)):
                dec_drop_path_ = dec_drop_path[sum(dec_depths[:s]): sum(dec_depths[: s + 1])]
                dec_drop_path_.reverse()
                dec = PointSequential()

                dec.add(
                    UnpoolLayer(
                        in_channels=dec_channels[s + 1],
                        skip_channels=enc_channels[s],
                        out_channels=dec_channels[s],
                        norm_layer=bn_layer,
                        act_layer=act_layer,
                        dual_skip_channels=(2 * max(8, enc_channels[s] // 4)) if self.dual_stream else 0,
                        mcim_skip_channels=enc_channels[s] if (self.enable_coba_mcim_bridge and self.coba_inject_mcim_to_decoder) else 0,
                        mcim_inject_gate_init=self.coba_mcim_inject_gate_init,
                    ),
                    name="up",
                )

                for i in range(dec_depths[s]):
                    dec.add(
                        Block(
                            channels=dec_channels[s],
                            num_heads=dec_num_head[s],
                            patch_size=dec_patch_size[s],
                            mlp_ratio=mlp_ratio,
                            qkv_bias=qkv_bias,
                            qk_scale=qk_scale,
                            attn_drop=attn_drop,
                            proj_drop=proj_drop,
                            drop_path=dec_drop_path_[i],
                            norm_layer=ln_layer,
                            act_layer=act_layer,
                            pre_norm=pre_norm,
                            order_index=i % len(self.order),
                            cpe_indice_key=f"stage{s}",
                            enable_rpe=enable_rpe,
                            enable_flash=enable_flash,
                            upcast_attention=upcast_attention,
                            upcast_softmax=upcast_softmax,
                            debug_nan=self.debug_nan,
                            flash_dtype_policy=self.flash_dtype_policy,
                            flash_fallback_policy=self.flash_fallback_policy,
                            qkv_clip=self.qkv_clip,
                        ),
                        name=f"block{i}",
                    )
                self.dec.add(module=dec, name=f"dec{s}")

            head_in_channels = dec_channels[0]
        else:
            self.dec = None
            head_in_channels = enc_channels[-1]

        if self.enable_coba_mcim_bridge:
            self.coba_mcim_bridge = CobaMCIMBridge(
                channels=tuple(enc_channels[:4]),
                neighbor_k=self.coba_neighbor_k,
                sigma=self.coba_sigma,
                hidden_ratio=self.coba_hidden_ratio,
                gate_init=self.coba_gate_init,
                coord_scale=self.coba_coord_scale,
                dropout=self.coba_dropout,
                gpe_reduce=self.coba_gpe_reduce,
                order_index=self.coba_order_index,
                use_checkpoint=self.coba_use_checkpoint,
                point_chunk_size=self.coba_point_chunk_size,
            )
        else:
            self.coba_mcim_bridge = None

        if num_classes is None:
            raise ValueError("num_classes must not be None")

        self.seg_head = nn.Linear(head_in_channels, num_classes)


    @staticmethod
    def _decoder_skip_chain_from_bottleneck(point: Point):
        """Return decoder skip points in shallow-to-deep order: [skip0, skip1, skip2, skip3]."""
        skips = []
        cur = point
        while "pooling_parent" in cur.keys():
            parent = cur.pooling_parent
            skips.append(parent)
            cur = parent
        skips.reverse()
        return skips

    def _apply_coba_mcim_bridge(self, point: Point):
        if self.coba_mcim_bridge is None:
            return
        skips = self._decoder_skip_chain_from_bottleneck(point)
        if len(skips) < 4:
            raise RuntimeError(f"CoBa MCIM bridge expected 4 decoder skip points, got {len(skips)}")
        self.coba_mcim_bridge(skips[:4])


    def forward(self, data_dict):
        point = Point(data_dict)

        # ---- NO original Adaptive Z anymore ----
        # just use original PTv3 serialization as base order
        point.serialization(order=self.order, shuffle_orders=self.shuffle_orders)
        point.sparsify()

        # input stem
        if self.dual_stream:
            point = self.dual_stem(point)
        else:
            point = self.embedding(point)

        # encoder
        point = self.enc(point)

        # CoBa MCIM bridge injects enhanced skip/context before decoder unpooling.
        if (not self.cls_mode) and self.enable_coba_mcim_bridge:
            self._apply_coba_mcim_bridge(point)

        # decoder
        if not self.cls_mode:
            point = self.dec(point)
            feat = point.feat
            logits = self.seg_head(feat)
            return logits

        feat = point.feat
        logits = self.seg_head(feat)
        return logits
