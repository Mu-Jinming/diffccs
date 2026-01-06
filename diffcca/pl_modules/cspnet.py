import math

import torch
import torch.nn as nn
from torch_scatter import scatter
from torch_geometric.utils import dense_to_sparse

from diffcca.common.data_utils import radius_graph_pbc, repeat_blocks

MAX_ATOMIC_NUM = 100


class SinusoidsEmbedding(nn.Module):
    def __init__(self, n_frequencies: int = 10, n_space: int = 3):
        super().__init__()
        self.n_frequencies = n_frequencies
        self.n_space = n_space
        self.dim = n_frequencies * 2 * n_space
        freqs = 2 * math.pi * torch.arange(n_frequencies)
        self.register_buffer("frequencies", freqs, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = x.unsqueeze(-1) * self.frequencies.to(x.device)[None, None, :]
        emb = emb.reshape(-1, self.n_frequencies * self.n_space)
        return torch.cat((emb.sin(), emb.cos()), dim=-1)


class CSPLayer(nn.Module):
    def __init__(self, hidden_dim=128, act_fn=nn.SiLU(), dis_emb=None, ln=False, ip=True):
        super().__init__()
        self.dis_emb = dis_emb
        self.dis_dim = dis_emb.dim if dis_emb is not None else 3

        self.ip = True
        self.ln = ln
        if ln:
            self.layer_norm = nn.LayerNorm(hidden_dim)

        self.edge_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2 + 9 + self.dis_dim, hidden_dim),
            act_fn,
            nn.Linear(hidden_dim, hidden_dim),
            act_fn,
        )
        self.node_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            act_fn,
            nn.Linear(hidden_dim, hidden_dim),
            act_fn,
        )

    def edge_model(self, node_features, frac_coords, lattices, edge_index, edge2graph, frac_diff=None):
        src, dst = edge_index[0], edge_index[1]
        hi, hj = node_features[src], node_features[dst]

        if frac_diff is None:
            frac_diff = (frac_coords[dst] - frac_coords[src]) % 1.0
        if self.dis_emb is not None:
            frac_diff = self.dis_emb(frac_diff)

        lattice_ips = lattices @ lattices.transpose(-1, -2) if self.ip else lattices
        lattice_edges = lattice_ips.reshape(-1, 9)[edge2graph]

        return self.edge_mlp(torch.cat((hi, hj, lattice_edges, frac_diff), dim=1))

    def node_model(self, node_features, edge_features, edge_index):
        agg = scatter(
            edge_features,
            edge_index[0],
            dim=0,
            reduce="mean",
            dim_size=node_features.size(0),
        )
        return self.node_mlp(torch.cat((node_features, agg), dim=1))

    def forward(self, node_features, frac_coords, lattices, edge_index, edge2graph, frac_diff=None):
        residual = node_features
        x = self.layer_norm(residual) if self.ln else residual
        e = self.edge_model(x, frac_coords, lattices, edge_index, edge2graph, frac_diff)
        return residual + self.node_model(x, e, edge_index)


class CSPNet(nn.Module):
    def __init__(
        self,
        hidden_dim=128,
        latent_dim=256,
        num_layers=4,
        max_atoms=100,
        act_fn="silu",
        dis_emb="sin",
        num_freqs=10,
        edge_style="fc",
        cutoff=6.0,
        max_neighbors=20,
        ln=False,
        ip=True,
        smooth=False,
        pred_type=False,
        pred_scalar=False,
    ):
        super().__init__()
        self.ip = ip
        self.smooth = smooth
        self.edge_style = edge_style
        self.cutoff = cutoff
        self.max_neighbors = max_neighbors
        self.pred_type = pred_type
        self.pred_scalar = pred_scalar
        self.ln = ln

        self.node_embedding = nn.Linear(max_atoms, hidden_dim) if smooth else nn.Embedding(max_atoms, hidden_dim)
        self.atom_latent_emb = nn.Linear(hidden_dim + latent_dim, hidden_dim)

        if act_fn == "silu":
            self.act_fn = nn.SiLU()
        if dis_emb == "sin":
            self.dis_emb = SinusoidsEmbedding(n_frequencies=num_freqs)
        elif dis_emb == "none":
            self.dis_emb = None

        for i in range(num_layers):
            self.add_module(f"csp_layer_{i}", CSPLayer(hidden_dim, self.act_fn, self.dis_emb, ln=ln, ip=ip))
        self.num_layers = num_layers
        self.layers = [getattr(self, f"csp_layer_{i}") for i in range(num_layers)]

        self.coord_out = nn.Linear(hidden_dim, 3, bias=False)
        self.lattice_out = nn.Linear(hidden_dim, 9, bias=False)

        if ln:
            self.final_layer_norm = nn.LayerNorm(hidden_dim)
        if pred_type:
            self.type_out = nn.Linear(hidden_dim, MAX_ATOMIC_NUM)
        if pred_scalar:
            self.scalar_out = nn.Linear(hidden_dim, 1)

    @staticmethod
    def select_symmetric_edges(tensor, mask, reorder_idx, inverse_neg):
        directed = tensor[mask]
        signed = (1 - 2 * inverse_neg) * directed
        return torch.cat((directed, signed), dim=0)[reorder_idx]

    def reorder_symmetric_edges(self, edge_index, cell_offsets, neighbors, edge_vector):
        src, dst = edge_index[0], edge_index[1]

        mask_sep = src < dst
        same = src == dst
        cell = cell_offsets
        cell_earlier = (cell[:, 0] < 0) | ((cell[:, 0] == 0) & (cell[:, 1] < 0)) | (
            (cell[:, 0] == 0) & (cell[:, 1] == 0) & (cell[:, 2] < 0)
        )
        mask = mask_sep | (same & cell_earlier)

        edge_index_dir = edge_index[mask[None, :].expand(2, -1)].view(2, -1)
        edge_index_cat = torch.cat((edge_index_dir, edge_index_dir.flip(0)), dim=1)

        batch_edge = torch.repeat_interleave(
            torch.arange(neighbors.size(0), device=edge_index.device),
            neighbors,
        )[mask]
        neighbors_new = 2 * torch.bincount(batch_edge, minlength=neighbors.size(0))

        reorder_idx = repeat_blocks(
            neighbors_new // 2,
            repeats=2,
            continuous_indexing=True,
            repeat_inc=edge_index_dir.size(1),
        )

        edge_index_new = edge_index_cat[:, reorder_idx]
        cell_offsets_new = self.select_symmetric_edges(cell_offsets, mask, reorder_idx, True)
        edge_vector_new = self.select_symmetric_edges(edge_vector, mask, reorder_idx, True)

        return edge_index_new, cell_offsets_new, neighbors_new, edge_vector_new

    def gen_edges(self, num_atoms, frac_coords, lattices, node2graph):
        if self.edge_style == "fc":
            blocks = (torch.ones((n, n), device=num_atoms.device) for n in num_atoms.tolist())
            fc_graph = torch.block_diag(*blocks)
            edge_index, _ = dense_to_sparse(fc_graph)
            frac_diff = (frac_coords[edge_index[1]] - frac_coords[edge_index[0]]) % 1.0
            return edge_index, frac_diff

        if self.edge_style == "knn":
            lattice_nodes = lattices[node2graph]
            cart_coords = torch.einsum("bi,bij->bj", frac_coords, lattice_nodes)

            edge_index, to_jimages, num_bonds = radius_graph_pbc(
                cart_coords,
                None,
                None,
                num_atoms,
                self.cutoff,
                self.max_neighbors,
                device=num_atoms.device,
                lattices=lattices,
            )

            j, i = edge_index
            edge_vec = (frac_coords[j] - frac_coords[i]) + to_jimages.float()

            edge_index_new, _, _, edge_vec_new = self.reorder_symmetric_edges(
                edge_index, to_jimages, num_bonds, edge_vec
            )
            return edge_index_new, -edge_vec_new

        raise ValueError(f"Unknown edge_style: {self.edge_style}")

    def forward(self, t, atom_types, frac_coords, lattices, num_atoms, node2graph):
        edges, frac_diff = self.gen_edges(num_atoms, frac_coords, lattices, node2graph)
        edge2graph = node2graph[edges[0]]

        x = self.node_embedding(atom_types) if self.smooth else self.node_embedding(atom_types - 1)
        t_per_atom = t.repeat_interleave(num_atoms, dim=0)
        x = self.atom_latent_emb(torch.cat((x, t_per_atom), dim=1))

        for layer in self.layers:
            x = layer(x, frac_coords, lattices, edges, edge2graph, frac_diff=frac_diff)

        if self.ln:
            x = self.final_layer_norm(x)

        coord_out = self.coord_out(x)
        graph_features = scatter(x, node2graph, dim=0, reduce="mean")

        if self.pred_scalar:
            return self.scalar_out(graph_features)

        lattice_out = self.lattice_out(graph_features).view(-1, 3, 3)
        if self.ip:
            lattice_out = torch.einsum("bij,bjk->bik", lattice_out, lattices)

        if self.pred_type:
            return lattice_out, coord_out, self.type_out(x)

        return lattice_out, coord_out
