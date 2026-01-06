from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data

try:
    from rdkit import Chem
except Exception:
    Chem = None

try:
    from torch_geometric.nn import knn_graph
except Exception as e:
    knn_graph = None
    _PYG_KNN_IMPORT_ERR = e


def _require_rdkit():
    if Chem is None:
        raise ImportError("RDKit is required for reading SDF files.")


def _require_pyg_knn():
    if knn_graph is None:
        raise ImportError(
            "PyTorch Geometric knn_graph is required for kNN edges. "
            f"Original error: {_PYG_KNN_IMPORT_ERR}"
        )


def _read_mol(sdf_path: Path):
    _require_rdkit()
    mol = Chem.MolFromMolFile(str(sdf_path), removeHs=False, sanitize=False)
    if mol is None or mol.GetNumConformers() == 0:
        raise ValueError(f"Invalid SDF or missing conformer: {sdf_path}")
    return mol


def _mol_to_coords_z(mol) -> tuple[np.ndarray, np.ndarray]:
    conf = mol.GetConformer(0)
    n = mol.GetNumAtoms()
    coords = np.empty((n, 3), dtype=np.float32)
    zs = np.empty((n,), dtype=np.int64)
    for i, atom in enumerate(mol.GetAtoms()):
        p = conf.GetAtomPosition(i)
        coords[i] = (p.x, p.y, p.z)
        zs[i] = atom.GetAtomicNum()
    return coords, zs


def _mol_to_bond_edges(mol) -> np.ndarray:
    rows = []
    cols = []
    for b in mol.GetBonds():
        a = int(b.GetBeginAtomIdx())
        c = int(b.GetEndAtomIdx())
        rows.extend([a, c])
        cols.extend([c, a])
    if not rows:
        return np.zeros((2, 0), dtype=np.int64)
    return np.asarray([rows, cols], dtype=np.int64)


def _coalesce_edges(edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    if edge_index is None:
        return torch.empty((2, 0), dtype=torch.long)
    if edge_index.numel() == 0:
        return edge_index.view(2, 0).long()
    if edge_index.dim() == 1:
        if edge_index.numel() % 2 != 0:
            return torch.empty((2, 0), dtype=torch.long)
        edge_index = edge_index.view(2, -1)
    if edge_index.size(0) != 2 and edge_index.size(1) == 2:
        edge_index = edge_index.t().contiguous()
    edge_index = edge_index.long()
    if edge_index.numel() == 0:
        return edge_index.new_empty((2, 0))
    mask = edge_index[0] != edge_index[1]
    edge_index = edge_index[:, mask]
    if edge_index.numel() == 0:
        return edge_index.new_empty((2, 0))
    idx = edge_index[0] * int(num_nodes) + edge_index[1]
    uniq = torch.unique(idx, sorted=True)
    row = torch.div(uniq, int(num_nodes), rounding_mode="floor")
    col = uniq % int(num_nodes)
    return torch.stack([row, col], dim=0).long()


def _merge_edges(bond_edge_index: torch.Tensor, knn_edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    bond_edge_index = bond_edge_index.long() if bond_edge_index is not None else torch.empty((2, 0), dtype=torch.long)
    knn_edge_index = knn_edge_index.long() if knn_edge_index is not None else torch.empty((2, 0), dtype=torch.long)
    if bond_edge_index.numel() == 0 and knn_edge_index.numel() == 0:
        return torch.empty((2, 0), dtype=torch.long)
    if bond_edge_index.dim() == 1:
        bond_edge_index = bond_edge_index.view(2, -1)
    if knn_edge_index.dim() == 1:
        knn_edge_index = knn_edge_index.view(2, -1)
    edge_index = torch.cat([bond_edge_index, knn_edge_index], dim=1)
    return _coalesce_edges(edge_index, num_nodes=num_nodes)


class CCSClusterDataset(Dataset):
    def __init__(
        self,
        csv_path: str | Path,
        sdf_dir: str | Path,
        id_col: str = "ID",
        smiles_col: str = "SMI",
        ccs_col: str = "CCS",
        sdf_col: str = "Structure file",
        drop_missing_files: bool = True,
        center_coords: bool = True,
        add_knn_edges: bool = True,
        knn_k: int = 64,
        **kwargs: Any,
    ):
        super().__init__()
        self.csv_path = Path(csv_path)
        self.sdf_dir = Path(sdf_dir)
        self.id_col = id_col
        self.smiles_col = smiles_col
        self.ccs_col = ccs_col
        self.sdf_col = sdf_col
        self.center_coords = bool(center_coords)
        self.add_knn_edges = bool(add_knn_edges)
        self.knn_k = int(knn_k)
        if self.add_knn_edges:
            _require_pyg_knn()
        df = pd.read_csv(self.csv_path)
        df = df.dropna(subset=[ccs_col, sdf_col]).reset_index(drop=True)
        if drop_missing_files:
            sdf_paths = (self.sdf_dir / df[sdf_col].astype(str)).map(lambda p: Path(p))
            keep = [p.exists() for p in sdf_paths]
            df = df.loc[keep].reset_index(drop=True)
        self.df = df

    def __len__(self) -> int:
        return len(self.df)

    def _row(self, idx: int):
        return self.df.iloc[idx]

    def __getitem__(self, idx: int) -> Data:
        row = self._row(idx)
        sdf_name = str(row[self.sdf_col])
        sdf_path = self.sdf_dir / sdf_name
        mol = _read_mol(sdf_path)
        coords, zs = _mol_to_coords_z(mol)
        n = int(coords.shape[0])
        if self.center_coords and n > 0:
            coords = coords - coords.mean(axis=0, keepdims=True)
        bond_edge_index = torch.from_numpy(_mol_to_bond_edges(mol)).long()
        if self.add_knn_edges and n > 1:
            x = torch.from_numpy(coords)
            k = min(self.knn_k, n - 1)
            e = knn_graph(x, k=k, loop=False)
            rev = e.flip(0)
            knn_edge_index = torch.cat([e, rev], dim=1).long()
        else:
            knn_edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_index = _merge_edges(bond_edge_index, knn_edge_index, num_nodes=n)
        ccs_val = float(row[self.ccs_col])
        data = Data(
            cart_coords=torch.from_numpy(coords),
            atom_types=torch.from_numpy(zs).long(),
            edge_index=edge_index,
            num_atoms=n,
            num_nodes=n,
        )
        data.ccs = torch.tensor([ccs_val], dtype=torch.float32)
        data.mol_id = str(row.get(self.id_col, ""))
        data.smiles = str(row.get(self.smiles_col, ""))
        data.num_edges = int(edge_index.size(1))
        return data
