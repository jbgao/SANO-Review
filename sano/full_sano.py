"""Full input-conditioned integral-layer SANO (research implementation).

K_ad(a)v(x) = sum_j A_j(Psi_eta(a)(x)) * integral B_j(y;a,v) dy.
A_j are fixed orthonormal-style spatial modes with learned channel mixing;
B_j are learned pointwise functions of the input coefficient and feature field.
The warp is a small, analytically bounded, boundary-fixed (or periodic) map.
"""
import math
import torch
from torch import nn
import torch.nn.functional as F
from .models import SpectralConv1d, SpectralConv2d, coords


def mode_frequencies(dim, rank):
    if dim == 1:
        return [(k,) for k in range(1, rank + 1)]
    side = math.ceil(math.sqrt(rank))
    return [(i, j) for i in range(1, side + 1) for j in range(1, side + 1)][:rank]


class AdaptiveIntegralLayer(nn.Module):
    """Input-conditioned separable integral kernel with a controlled spatial warp.

    Inputs: v [B,C,*grid], a [B,1,*grid]. Both must share a grid.
    Integral is approximated by uniform quadrature (mean), with no dense NxN kernel.
    Warp: Psi(x) = x + d(x); ||Dd||_2 < 1 for every network output.
    """
    def __init__(self, dim, width, rank=12, modes=12, warp=True,
                 periodic=False, warp_scale=0.04):
        super().__init__()
        if dim not in (1, 2):
            raise ValueError('dim must be 1 or 2')
        if not (0 <= warp_scale <= 0.04):
            raise ValueError('warp_scale must be between 0 and 0.04 for the certified map')
        self.dim, self.width, self.rank = dim, width, rank
        self.warp, self.periodic, self.warp_scale = warp, periodic, warp_scale
        point = nn.Conv2d if dim == 2 else nn.Conv1d
        pool = nn.AdaptiveAvgPool2d if dim == 2 else nn.AdaptiveAvgPool1d
        self.spectral = (SpectralConv2d if dim == 2 else SpectralConv1d)(width, modes)
        self.local = point(width, width, 1)
        # B_j(y;a,v): coefficient-conditioned input functionals, learned end-to-end.
        self.input_modes = nn.Sequential(point(width + 1 + dim, width, 1), nn.GELU(),
                                         point(width, rank, 1))
        # A_j(x): fixed spatial basis followed by learned output-channel mixing.
        self.output_mixing = nn.Parameter(torch.randn(width, rank) / math.sqrt(rank))
        # Structure encoder is conditioned on a, not the target solution.
        self.structure_encoder = nn.Sequential(pool(1), nn.Flatten(),
                                               nn.Linear(1, 32), nn.GELU(),
                                               nn.Linear(32, dim))
        self.register_buffer('frequencies', torch.tensor(mode_frequencies(dim, rank), dtype=torch.float32))
        self.last_warp = None

    def warped_coords(self, a):
        grid = coords(a)
        eta = torch.tanh(self.structure_encoder(a))
        if not self.warp:
            eta = eta * 0.0
        # Dirichlet: d=0 on boundary. Periodic: d=0 on grid seams and
        # has periodic derivatives. Both are smooth in the interior.
        # The envelope derivative is bounded by 4 per coordinate in 1D/2D.
        if self.periodic:
            envelope = torch.prod(torch.sin(math.pi * grid) ** 2, dim=1, keepdim=True)
        else:
            envelope = torch.prod(4 * grid * (1 - grid), dim=1, keepdim=True)
        # For d <= 2, ||Dd||_2 <= 4*dim*warp_scale <= 0.32 < 1.
        shift = self.warp_scale * envelope * eta.view(a.shape[0], self.dim, *([1] * self.dim))
        result = grid + shift
        self.last_warp = shift
        return result

    def spatial_basis(self, warped):
        b = warped.shape[0]
        spatial = warped.shape[2:]
        basis = torch.ones((b, self.rank, *spatial), device=warped.device, dtype=warped.dtype)
        for d in range(self.dim):
            freq = self.frequencies[:, d].to(dtype=warped.dtype).view(1, self.rank, *([1] * self.dim))
            phase = (2 if self.periodic else 1) * math.pi * freq * warped[:, d:d+1]
            basis = basis * (torch.cos(phase) if self.periodic else torch.sin(phase))
        return basis

    def forward(self, v, a):
        if v.shape[0] != a.shape[0] or v.shape[2:] != a.shape[2:]:
            raise ValueError('v and a must share batch and spatial dimensions')
        grid = coords(a)
        integrands = self.input_modes(torch.cat((v, a, grid), dim=1))
        axes = tuple(range(2, integrands.ndim))
        # Mean quadrature is resolution-normalized. Endpoint weighting can be
        # substituted for more accurate nonperiodic integration.
        moments = integrands.mean(dim=axes)  # [B,rank]
        basis = self.spatial_basis(self.warped_coords(a))  # [B,rank,*grid]
        coeff = moments.view(v.shape[0], self.rank, *([1] * self.dim)) * basis
        correction = torch.einsum('cr,br...->bc...', self.output_mixing, coeff)
        return self.spectral(v) + self.local(v) + correction / math.sqrt(self.rank)


class FullSANO(nn.Module):
    """Stacked SANO integral layers with a Dirichlet-compatible output head."""
    def __init__(self, dim=2, width=32, modes=12, layers=4, rank=12,
                 warp=True, periodic=False, warp_scale=0.04):
        super().__init__()
        self.dim, self.periodic = dim, periodic
        point = nn.Conv2d if dim == 2 else nn.Conv1d
        self.lift = point(1 + dim, width, 1)
        self.blocks = nn.ModuleList([
            AdaptiveIntegralLayer(dim, width, rank, modes, warp, periodic, warp_scale)
            for _ in range(layers)
        ])
        self.head = nn.Sequential(point(width, width, 1), nn.GELU(), point(width, 1, 1))

    def forward(self, a):
        v = self.lift(torch.cat((a, coords(a)), dim=1))
        for i, block in enumerate(self.blocks):
            v = block(v, a)
            if i + 1 < len(self.blocks):
                v = F.gelu(v)
        out = self.head(v)
        if not self.periodic:
            grid = coords(a)
            envelope = torch.prod(4 * grid * (1-grid), dim=1, keepdim=True)
            out = out * envelope
        return out
