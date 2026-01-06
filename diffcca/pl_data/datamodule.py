import random
from pathlib import Path
from typing import Optional, Sequence

import hydra
import numpy as np
import pytorch_lightning as pl
import torch
from omegaconf import DictConfig
from torch.utils.data import Dataset
from torch_geometric.data import DataLoader

from diffcca.common.data_utils import get_scaler_from_data_list
from diffcca.common.utils import PROJECT_ROOT


def worker_init_fn(worker_id: int) -> None:
    seed = torch.initial_seed()
    ss = np.random.SeedSequence([seed])
    np.random.seed(ss.generate_state(4))
    random.seed(seed)


class CrystDataModule(pl.LightningDataModule):
    def __init__(
        self,
        datasets: DictConfig,
        num_workers: DictConfig,
        batch_size: DictConfig,
        scaler_path=None,
    ):
        super().__init__()
        self.datasets = datasets
        self.num_workers = num_workers
        self.batch_size = batch_size

        self.train_dataset: Optional[Dataset] = None
        self.val_datasets: Optional[Sequence[Dataset]] = None
        self.test_datasets: Optional[Sequence[Dataset]] = None

        self.get_scaler(scaler_path)

    def prepare_data(self) -> None:
        return None

    def get_scaler(self, scaler_path) -> None:
        def compute_from_train():
            train_ds = hydra.utils.instantiate(self.datasets.train)
            lattice = get_scaler_from_data_list(train_ds.cached_data, key="scaled_lattice")
            prop = get_scaler_from_data_list(train_ds.cached_data, key=train_ds.prop)
            return lattice, prop

        if scaler_path is None:
            self.lattice_scaler, self.scaler = compute_from_train()
            return

        base = Path(scaler_path)
        try:
            self.lattice_scaler = torch.load(base / "lattice_scaler.pt")
            self.scaler = torch.load(base / "prop_scaler.pt")
        except Exception:
            self.lattice_scaler, self.scaler = compute_from_train()

    def setup(self, stage: Optional[str] = None) -> None:
        if stage in (None, "fit"):
            train_ds = hydra.utils.instantiate(self.datasets.train)
            val_ds = [hydra.utils.instantiate(cfg) for cfg in self.datasets.val]

            self.train_dataset = train_ds
            self.val_datasets = val_ds

            for ds in (train_ds, *val_ds):
                ds.lattice_scaler = self.lattice_scaler
                ds.scaler = self.scaler

        if stage in (None, "test"):
            test_ds = [hydra.utils.instantiate(cfg) for cfg in self.datasets.test]
            self.test_datasets = test_ds

            for ds in test_ds:
                ds.lattice_scaler = self.lattice_scaler
                ds.scaler = self.scaler

    def train_dataloader(self, shuffle: bool = True) -> DataLoader:
        return DataLoader(
            self.train_dataset,
            shuffle=shuffle,
            batch_size=self.batch_size.train,
            num_workers=self.num_workers.train,
            worker_init_fn=worker_init_fn,
        )

    def val_dataloader(self) -> Sequence[DataLoader]:
        return [
            DataLoader(
                ds,
                shuffle=False,
                batch_size=self.batch_size.val,
                num_workers=self.num_workers.val,
                worker_init_fn=worker_init_fn,
            )
            for ds in self.val_datasets
        ]

    def test_dataloader(self) -> Sequence[DataLoader]:
        return [
            DataLoader(
                ds,
                shuffle=False,
                batch_size=self.batch_size.test,
                num_workers=self.num_workers.test,
                worker_init_fn=worker_init_fn,
            )
            for ds in self.test_datasets
        ]

    def __repr__(self) -> str:
        cls = self.__class__.__name__
        return f"{cls}({self.datasets=}, {self.num_workers=}, {self.batch_size=})"


@hydra.main(config_path=str(PROJECT_ROOT / "conf"), config_name="default")
def main(cfg: DictConfig) -> None:
    datamodule: pl.LightningDataModule = hydra.utils.instantiate(
        cfg.data.datamodule, _recursive_=False
    )
    datamodule.setup("fit")


if __name__ == "__main__":
    main()
