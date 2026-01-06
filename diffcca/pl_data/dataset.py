import os
from typing import Any

import hydra
import pandas as pd
import torch
from omegaconf import DictConfig, ValueNode
from torch.utils.data import Dataset
from torch_geometric.data import Data

from diffcca.common.data_utils import (
    add_scaled_lattice_prop,
    preprocess,
    preprocess_tensors,
)
from diffcca.common.utils import PROJECT_ROOT


class CrystDataset(Dataset):
    def __init__(
        self,
        name: ValueNode,
        path: ValueNode,
        prop: ValueNode,
        niggli: ValueNode,
        primitive: ValueNode,
        graph_method: ValueNode,
        preprocess_workers: ValueNode,
        lattice_scale_method: ValueNode,
        save_path: ValueNode,
        tolerance: ValueNode,
        use_space_group: ValueNode,
        use_pos_index: ValueNode,
        **kwargs: Any,
    ):
        super().__init__()
        self.name = name
        self.path = path
        self.df = pd.read_csv(path)

        self.prop = prop
        self.niggli = niggli
        self.primitive = primitive
        self.graph_method = graph_method
        self.lattice_scale_method = lattice_scale_method

        self.use_space_group = use_space_group
        self.use_pos_index = use_pos_index
        self.tolerance = tolerance

        self._preprocess(save_path, preprocess_workers, prop)
        add_scaled_lattice_prop(self.cached_data, lattice_scale_method)

        self.lattice_scaler = None
        self.scaler = None

    def _preprocess(self, save_path, preprocess_workers, prop) -> None:
        if os.path.exists(save_path):
            self.cached_data = torch.load(save_path)
            return

        cached_data = preprocess(
            self.path,
            preprocess_workers,
            niggli=self.niggli,
            primitive=self.primitive,
            graph_method=self.graph_method,
            prop_list=[prop],
            use_space_group=self.use_space_group,
            tol=self.tolerance,
        )
        torch.save(cached_data, save_path)
        self.cached_data = cached_data

    def __len__(self) -> int:
        return len(self.cached_data)

    def __getitem__(self, index: int) -> Data:
        d = self.cached_data[index]

        y = self.scaler.transform(d[self.prop]).view(1, -1)
        (
            frac_coords,
            atom_types,
            lengths,
            angles,
            edge_indices,
            to_jimages,
            num_atoms,
        ) = d["graph_arrays"]

        data = Data(
            frac_coords=torch.as_tensor(frac_coords, dtype=torch.float32),
            atom_types=torch.as_tensor(atom_types, dtype=torch.long),
            lengths=torch.as_tensor(lengths, dtype=torch.float32).view(1, -1),
            angles=torch.as_tensor(angles, dtype=torch.float32).view(1, -1),
            edge_index=torch.as_tensor(edge_indices.T, dtype=torch.long).contiguous(),
            to_jimages=torch.as_tensor(to_jimages, dtype=torch.long),
            num_atoms=num_atoms,
            num_bonds=edge_indices.shape[0],
            num_nodes=num_atoms,
            y=y,
        )

        if self.use_space_group:
            data.spacegroup = torch.as_tensor([d["spacegroup"]], dtype=torch.long)
            data.ops = torch.as_tensor(d["wyckoff_ops"], dtype=torch.float32)
            data.anchor_index = torch.as_tensor(d["anchors"], dtype=torch.long)

        if self.use_pos_index:
            pos_counts = {}
            idxs = []
            for a in atom_types:
                c = pos_counts.get(a, 0)
                idxs.append(c)
                pos_counts[a] = c + 1
            data.index = torch.as_tensor(idxs, dtype=torch.long)

        return data

    def __repr__(self) -> str:
        return f"CrystDataset({self.name=}, {self.path=})"


class TensorCrystDataset(Dataset):
    def __init__(
        self,
        crystal_array_list,
        niggli,
        primitive,
        graph_method,
        preprocess_workers,
        lattice_scale_method,
        **kwargs: Any,
    ):
        super().__init__()
        self.niggli = niggli
        self.primitive = primitive
        self.graph_method = graph_method
        self.lattice_scale_method = lattice_scale_method

        self.cached_data = preprocess_tensors(
            crystal_array_list,
            niggli=self.niggli,
            primitive=self.primitive,
            graph_method=self.graph_method,
        )
        add_scaled_lattice_prop(self.cached_data, lattice_scale_method)

        self.lattice_scaler = None
        self.scaler = None

    def __len__(self) -> int:
        return len(self.cached_data)

    def __getitem__(self, index: int) -> Data:
        d = self.cached_data[index]
        (
            frac_coords,
            atom_types,
            lengths,
            angles,
            edge_indices,
            to_jimages,
            num_atoms,
        ) = d["graph_arrays"]

        return Data(
            frac_coords=torch.as_tensor(frac_coords, dtype=torch.float32),
            atom_types=torch.as_tensor(atom_types, dtype=torch.long),
            lengths=torch.as_tensor(lengths, dtype=torch.float32).view(1, -1),
            angles=torch.as_tensor(angles, dtype=torch.float32).view(1, -1),
            edge_index=torch.as_tensor(edge_indices.T, dtype=torch.long).contiguous(),
            to_jimages=torch.as_tensor(to_jimages, dtype=torch.long),
            num_atoms=num_atoms,
            num_bonds=edge_indices.shape[0],
            num_nodes=num_atoms,
        )

    def __repr__(self) -> str:
        return f"TensorCrystDataset(len: {len(self.cached_data)})"


@hydra.main(config_path=str(PROJECT_ROOT / "conf"), config_name="default")
def main(cfg: DictConfig):
    from torch_geometric.data import Batch
    from diffcca.common.data_utils import get_scaler_from_data_list

    dataset: CrystDataset = hydra.utils.instantiate(
        cfg.data.datamodule.datasets.train, _recursive_=False
    )

    dataset.lattice_scaler = get_scaler_from_data_list(dataset.cached_data, key="scaled_lattice")
    dataset.scaler = get_scaler_from_data_list(dataset.cached_data, key=dataset.prop)

    batch = Batch.from_data_list([dataset[i] for i in range(len(dataset))])
    return batch


if __name__ == "__main__":
    main()
