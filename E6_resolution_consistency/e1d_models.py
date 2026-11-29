"""E1b models: SANO whose structure encoder reads pooled features of the layer input v_l = F_theta(a).

The shared sano package is NOT modified (E1 depends on it). FeatAdaptiveLayer subclasses
AdaptiveIntegralLayer and changes exactly one thing: eta_l = tanh(MLP(AdaptiveAvgPool(v_l))) instead of
eta_l = tanh(MLP(mean(a))). Warp family, warp_scale cap, basis, functionals and spectral branch are unchanged.
"""
from __future__ import annotations

import math

import torch
from torch import nn

import common  # noqa: F401  (sets sys.path to the sano package)
from sano.full_sano import AdaptiveIntegralLayer, FullSANO
from sano.models import build_model, coords


class FeatAdaptiveLayer(AdaptiveIntegralLayer):
    def __init__(self, dim, width, rank=12, modes=12, warp=True, periodic=False, warp_scale=0.04,
                 enc_pool=4, enc_hidden=64):
        super().__init__(dim, width, rank, modes, warp, periodic, warp_scale)
        pool = nn.AdaptiveAvgPool2d if dim == 2 else nn.AdaptiveAvgPool1d
        self.structure_encoder = nn.Sequential(pool(enc_pool), nn.Flatten(),
                                               nn.Linear(width * enc_pool ** dim, enc_hidden), nn.GELU(),
                                               nn.Linear(enc_hidden, dim))
        self.last_eta = None

    def warped_coords(self, a, h=None):
        grid = coords(a)
        eta = torch.tanh(self.structure_encoder(h))
        if not self.warp:
            eta = eta * 0.0
        self.last_eta = eta.detach()
        if self.periodic:
            envelope = torch.prod(torch.sin(math.pi * grid) ** 2, dim=1, keepdim=True)
        else:
            envelope = torch.prod(4 * grid * (1 - grid), dim=1, keepdim=True)
        shift = self.warp_scale * envelope * eta.view(a.shape[0], self.dim, *([1] * self.dim))
        self.last_warp = shift
        return grid + shift

    def forward(self, v, a):
        if v.shape[0] != a.shape[0] or v.shape[2:] != a.shape[2:]:
            raise ValueError('v and a must share batch and spatial dimensions')
        grid = coords(a)
        integrands = self.input_modes(torch.cat((v, a, grid), dim=1))
        moments = integrands.mean(dim=tuple(range(2, integrands.ndim)))
        basis = self.spatial_basis(self.warped_coords(a, v))
        coeff = moments.view(v.shape[0], self.rank, *([1] * self.dim)) * basis
        correction = torch.einsum('cr,br...->bc...', self.output_mixing, coeff)
        return self.spectral(v) + self.local(v) + correction / math.sqrt(self.rank)


def build(name, mc):
    """fno_bc | sano_feat | sano_feat_no_warp, from the config's models block."""
    w = mc["width"][name]
    if name == "fno_bc":
        return build_model("fno_bc", dim=2, width=w, modes=mc["modes"], layers=mc["layers"])
    if name in ("sano_feat", "sano_feat_no_warp"):
        m = FullSANO(dim=2, width=w, modes=mc["modes"], layers=mc["layers"], rank=mc["rank"],
                     warp=(name == "sano_feat"), periodic=False, warp_scale=mc["warp_scale"])
        m.blocks = nn.ModuleList([FeatAdaptiveLayer(2, w, mc["rank"], mc["modes"], name == "sano_feat", False,
                                                    mc["warp_scale"], mc["enc_pool"], mc["enc_hidden"])
                                  for _ in range(mc["layers"])])
        return m
    raise ValueError(name)


# ---------------------------------------------------------------------------------------------------------
# E1d: the certified p = 8 warp family of E1c (F8) inside the layer.
#   d(x) = sum_k eta_k b(x) q_k(x) e_{c_k},  b = x1(1-x1)x2(1-x2),
#   q_k in {1, cos(pi x1), cos(pi x2), cos(pi x1) cos(pi x2)},  c_k in {1, 2}.
#   Certified: eta = raw * min(1, kappa / sum_k |raw_k| L_k), L_k = max |grad(b q_k)| (257^2 grid, as in E1c),
#   so ||Dd||_2 <= kappa < 1 for every encoder output.
# ---------------------------------------------------------------------------------------------------------
import numpy as np


def f8_lipschitz_constants():
    tf = np.linspace(0, 1, 257)
    f1, f2 = np.meshgrid(tf, tf, indexing="ij")
    bnp = f1 * (1 - f1) * f2 * (1 - f2)
    qnp = [np.ones_like(f1), np.cos(np.pi * f1), np.cos(np.pi * f2), np.cos(np.pi * f1) * np.cos(np.pi * f2)]
    L = []
    for _c in (0, 1):
        for qn in qnp:
            g1, g2 = np.gradient(bnp * qn, tf, tf)
            L.append(float(np.sqrt(g1 ** 2 + g2 ** 2).max()))
    return L


class F8AdaptiveLayer(FeatAdaptiveLayer):
    def __init__(self, dim, width, rank=12, modes=12, warp=True, periodic=False, kappa=0.85,
                 enc_pool=4, enc_hidden=64):
        if dim != 2 or periodic:
            raise ValueError("F8 family implemented for the 2D Dirichlet square only")
        super().__init__(dim, width, rank, modes, warp, periodic, 0.04, enc_pool, enc_hidden)
        self.structure_encoder[-1] = nn.Linear(enc_hidden, 8)
        nn.init.normal_(self.structure_encoder[-1].weight, std=1e-3)   # start near the identity warp
        nn.init.zeros_(self.structure_encoder[-1].bias)
        self.kappa = kappa
        self.register_buffer("L", torch.tensor(f8_lipschitz_constants(), dtype=torch.float32))

    def warped_coords(self, a, h=None):
        grid = coords(a)                                               # [B, 2, H, W]
        raw = self.structure_encoder(h)                                # [B, 8]
        tot = (raw.abs() * self.L).sum(-1, keepdim=True)
        eta = raw * torch.clamp(self.kappa / (tot + 1e-12), max=1.0)
        if not self.warp:
            eta = eta * 0.0
        self.last_eta = eta.detach()
        x1, x2 = grid[:, 0], grid[:, 1]
        b = x1 * (1 - x1) * x2 * (1 - x2)
        q = torch.stack([torch.ones_like(x1), torch.cos(math.pi * x1), torch.cos(math.pi * x2),
                         torch.cos(math.pi * x1) * torch.cos(math.pi * x2)], 1) * b[:, None]   # [B, 4, H, W]
        d1 = (eta[:, :4, None, None] * q).sum(1)
        d2 = (eta[:, 4:, None, None] * q).sum(1)
        shift = torch.stack([d1, d2], 1)
        self.last_warp = shift.detach()
        return grid + shift


def build_f8(name, mc):
    """fno_bc | sano_f8 | sano_f8_no_warp."""
    if name == "fno_bc":
        return build(name, mc)
    w = mc["width"][name]
    m = FullSANO(dim=2, width=w, modes=mc["modes"], layers=mc["layers"], rank=mc["rank"],
                 warp=(name == "sano_f8"), periodic=False)
    m.blocks = nn.ModuleList([F8AdaptiveLayer(2, w, mc["rank"], mc["modes"], name == "sano_f8", False,
                                              mc["kappa"], mc["enc_pool"], mc["enc_hidden"])
                              for _ in range(mc["layers"])])
    return m
