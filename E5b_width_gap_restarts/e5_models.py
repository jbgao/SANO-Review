"""Models for E5: two linear-reconstruction decoders, the rank-1 SANO adaptive term, and 1D FNOs."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def mlp(sizes, act=nn.GELU):
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(act())
    return nn.Sequential(*layers)


class PCANet(nn.Module):
    """Linear reconstruction: u_hat = mean + sum_k c_k(a) v_k, v_k the top-r PCs of the training outputs."""

    def __init__(self, N, r, hidden, u_train):
        super().__init__()
        mu = u_train.mean(0)
        _, _, Vt = torch.linalg.svd(u_train - mu, full_matrices=False)
        self.register_buffer("mu", mu)
        self.register_buffer("V", Vt[:r].T.contiguous())      # (N, r)
        self.net = mlp([N, hidden, hidden, r])

    def forward(self, a):
        return self.mu + self.net(a) @ self.V.T


class DeepONet(nn.Module):
    """Linear reconstruction with a learned basis: u_hat(x) = sum_k b_k(a) t_k(x) + b0."""

    def __init__(self, N, r, hidden, trunk_hidden, x):
        super().__init__()
        self.register_buffer("x", x.view(-1, 1))
        self.branch = mlp([N, hidden, hidden, r])
        self.trunk = mlp([1, trunk_hidden, trunk_hidden, r])
        self.b0 = nn.Parameter(torch.zeros(1))

    def forward(self, a):
        return self.branch(a) @ self.trunk(self.x).T + self.b0


class SANOr1(nn.Module):
    """Rank-1 adaptive term of the paper: u_hat(x) = c(a) * phi(Psi_eta(a)(x)), Psi_eta = x + eta * chi(x).
    phi is a learned mode on a uniform grid (linear interpolation); |eta| <= eta_max keeps |Psi' - 1| <= kappa."""

    def __init__(self, N, hidden, mode_grid, x, chi, eta_max):
        super().__init__()
        self.register_buffer("x", x)
        self.register_buffer("chi", chi)
        self.eta_max = float(eta_max)
        self.enc = mlp([N, hidden, hidden, 2])
        self.mode = nn.Parameter(0.01 * torch.randn(mode_grid))
        self.M = mode_grid

    def phi(self, y):
        t = y.clamp(0.0, 1.0) * self.M - 0.5                 # mode values sit at cell centres (m + 0.5) / M
        i0 = t.floor().clamp(0, self.M - 1)
        w = (t - i0).clamp(0.0, 1.0)
        i0 = i0.long()
        i1 = (i0 + 1).clamp(max=self.M - 1)
        return (1 - w) * self.mode[i0] + w * self.mode[i1]

    def forward(self, a, return_eta=False):
        z = self.enc(a)
        c = z[:, :1]
        eta = self.eta_max * torch.tanh(z[:, 1:2])
        y = self.x[None, :] + eta * self.chi[None, :]
        out = c * self.phi(y)
        return (out, eta.squeeze(1)) if return_eta else out


class SpectralConv1d(nn.Module):
    def __init__(self, width, modes):
        super().__init__()
        self.modes = modes
        scale = 1.0 / (width * width)
        self.w = nn.Parameter(scale * torch.randn(width, width, modes, dtype=torch.cfloat))

    def forward(self, v):                                    # v: (B, W, N)
        vh = torch.fft.rfft(v)
        out = torch.zeros(v.shape[0], v.shape[1], vh.shape[-1], dtype=torch.cfloat, device=v.device)
        m = min(self.modes, vh.shape[-1])
        out[:, :, :m] = torch.einsum("bin,ion->bon", vh[:, :, :m], self.w[:, :, :m])
        return torch.fft.irfft(out, n=v.shape[-1])


class FNO1d(nn.Module):
    """1D FNO; with_coord appends x as an input channel (the class FNO_coord of Section 4.5)."""

    def __init__(self, width, modes, layers, pad, x, with_coord):
        super().__init__()
        self.register_buffer("x", x)
        self.with_coord = with_coord
        self.pad = pad
        self.lift = nn.Linear(2 if with_coord else 1, width)
        self.spec = nn.ModuleList([SpectralConv1d(width, modes) for _ in range(layers)])
        self.pw = nn.ModuleList([nn.Conv1d(width, width, 1) for _ in range(layers)])
        self.proj = mlp([width, 128, 1])

    def forward(self, a):
        feats = [a[..., None]]
        if self.with_coord:
            feats.append(self.x[None, :, None].expand(a.shape[0], -1, 1))
        v = self.lift(torch.cat(feats, -1)).permute(0, 2, 1)   # (B, W, N)
        v = F.pad(v, (0, self.pad))
        for k, (sc, pw) in enumerate(zip(self.spec, self.pw)):
            v = sc(v) + pw(v)
            if k < len(self.spec) - 1:
                v = F.gelu(v)
        v = v[..., : a.shape[1]].permute(0, 2, 1)
        return self.proj(v).squeeze(-1)


def build(model, r, cfg, data, device):
    mc = cfg["models"]
    N = cfg["data"]["N"]
    x = torch.tensor(data["x"], device=device)
    u_train = torch.tensor(data["u_train"], device=device)
    if model == "pca_net":
        return PCANet(N, r, mc["mlp_hidden"], u_train)
    if model == "deeponet":
        return DeepONet(N, r, mc["mlp_hidden"], mc["trunk_hidden"], x)
    if model == "sano_r1":
        from common import chi_np, eta_max
        chi = torch.tensor(chi_np(data["x"], cfg["warp"]), dtype=torch.float32, device=device)
        return SANOr1(N, mc["mlp_hidden"], mc["mode_grid"], x, chi, eta_max(cfg["warp"]))
    if model in ("fno_coord", "fno_nocoord"):
        return FNO1d(mc["fno_width"], mc["fno_modes"], mc["fno_layers"], mc["fno_pad"], x, model == "fno_coord")
    raise ValueError(model)
