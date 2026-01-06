from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
from torch_scatter import scatter


MAX_ATOMIC_NUM = 100


class SinusoidalTimeEmbeddings(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = int(dim)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        device = t.device
        half = self.dim // 2
        scale = math.log(10000.0) / max(half - 1, 1)
        freqs = torch.exp(torch.arange(half, device=device) * -scale)
        args = t[:, None] * freqs[None, :]
        emb = torch.cat((args.sin(), args.cos()), dim=-1)
        if emb.size(-1) < self.dim:
            emb = torch.cat((emb, torch.zeros((emb.size(0), self.dim - emb.size(-1)), device=device)), dim=-1)
        return emb


class AdaLayerNorm(nn.Module):
    def __init__(self, hidden_dim: int, cond_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        self.to_affine = nn.Linear(cond_dim, hidden_dim * 2)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        scale, shift = self.to_affine(cond).chunk(2, dim=-1)
        return h * (1.0 + scale) + shift


class RBF(nn.Module):
    def __init__(self, num_centers: int = 32, r_max: float = 10.0):
        super().__init__()
        self.num_centers = int(num_centers)
        self.r_max = float(r_max)
        centers = torch.linspace(0.0, self.r_max, self.num_centers)
        widths = torch.full_like(centers, (self.r_max / self.num_centers))
        self.register_buffer("centers", centers, persistent=False)
        self.register_buffer("widths", widths, persistent=False)

    def forward(self, d: torch.Tensor) -> torch.Tensor:
        x = d[..., None]
        return torch.exp(-0.5 * ((x - self.centers) / self.widths).pow(2))


def _center_per_graph(x: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
    mean = scatter(x, batch, dim=0, reduce="mean")
    return x - mean[batch]


class EdgeCoordBlock(nn.Module):
    def __init__(self, hidden_dim: int, cond_dim: int, rbf_dim: int):
        super().__init__()
        self.adaln = AdaLayerNorm(hidden_dim, cond_dim)
        self.edge_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2 + rbf_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.node_mlp = nn.Sequential(
            nn.Linear(hidden_dim + hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.edge_w = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, h, x, edge_index, cond_nodes):
        i, j = edge_index[0], edge_index[1]
        rij = x[i] - x[j]
        d = torch.linalg.norm(rij, dim=-1).clamp(min=1e-12)

        h_in = h
        h = self.adaln(h, cond_nodes)

        rbf = self.rbf(d) if hasattr(self, "rbf") else None
        if rbf is None:
            raise RuntimeError("rbf not attached")

        e = self.edge_mlp(torch.cat((h[i], h[j], rbf), dim=-1))
        m = scatter(e, i, dim=0, reduce="mean", dim_size=h.size(0))
        h = h_in + self.node_mlp(torch.cat((h_in, m), dim=-1))

        w = self.edge_w(e).squeeze(-1)
        v = scatter(rij * w[:, None], i, dim=0, reduce="mean", dim_size=h.size(0))
        return h, v


class ClusterDenoiser(nn.Module):
    def __init__(
        self,
        hidden_dim: int = 256,
        num_layers: int = 6,
        time_dim: int = 128,
        ccs_dim: int = 64,
        rbf_dim: int = 32,
        r_max: float = 10.0,
    ):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.time_dim = int(time_dim)
        self.ccs_dim = int(ccs_dim)
        self.cond_dim = self.time_dim + self.ccs_dim

        self.time_emb = SinusoidalTimeEmbeddings(self.time_dim)
        self.ccs_emb = nn.Sequential(
            nn.Linear(1, self.ccs_dim),
            nn.SiLU(),
            nn.Linear(self.ccs_dim, self.ccs_dim),
        )

        self.atom_emb = nn.Embedding(MAX_ATOMIC_NUM + 1, self.hidden_dim)
        self.rbf = RBF(num_centers=rbf_dim, r_max=r_max)

        self.layers = nn.ModuleList([EdgeCoordBlock(self.hidden_dim, self.cond_dim, rbf_dim) for _ in range(num_layers)])
        for layer in self.layers:
            layer.rbf = self.rbf

        self.out_scale = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, 1),
        )

    def build_cond(self, t: torch.Tensor, ccs: torch.Tensor) -> torch.Tensor:
        if ccs.dim() == 1:
            ccs = ccs[:, None]
        return torch.cat((self.time_emb(t), self.ccs_emb(ccs)), dim=-1)

    def forward(
        self,
        x_t: torch.Tensor,
        atom_types: torch.Tensor,
        edge_index: torch.Tensor,
        batch: torch.Tensor,
        t: torch.Tensor,
        ccs: torch.Tensor,
    ) -> torch.Tensor:
        x_t = _center_per_graph(x_t, batch)

        cond_g = self.build_cond(t, ccs)
        cond_nodes = cond_g[batch]

        z = atom_types.clamp(min=0, max=MAX_ATOMIC_NUM)
        h = self.atom_emb(z.long())

        v_sum = torch.zeros_like(x_t)
        for layer in self.layers:
            h, v = layer(h, x_t, edge_index, cond_nodes)
            v_sum = v_sum + v

        s = self.out_scale(h)
        eps = v_sum * s
        eps = _center_per_graph(eps, batch)
        return eps
