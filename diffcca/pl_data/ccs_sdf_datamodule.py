from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np
import pytorch_lightning as pl
import torch
from omegaconf import DictConfig
from torch.utils.data import Dataset, Subset
from torch_geometric.data import DataLoader

from diffcca.common.data_utils import StandardScaler
from diffcca.pl_data.ccs_sdf_dataset import CCSClusterDataset
from diffcca.pl_data.datamodule import worker_init_fn


@dataclass(frozen=True)
class SplitConfig:
    seed: int = 0
    train_ratio: float = 0.9
    val_ratio: float = 0.05
    test_ratio: float = 0.05


def _split_indices(n: int, split: SplitConfig) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    ratios = np.array([split.train_ratio, split.val_ratio, split.test_ratio], dtype=np.float64)
    ratios = ratios / ratios.sum()
    rng = np.random.default_rng(split.seed)
    idx = np.arange(n)
    rng.shuffle(idx)
    n_train = int(round(ratios[0] * n))
    n_val = int(round(ratios[1] * n))
    train = idx[:n_train]
    val = idx[n_train : n_train + n_val]
    test = idx[n_train + n_val :]
    return train, val, test


class CCSClusterDataModule(pl.LightningDataModule):
    def __init__(
        self,
        csv_path: str,
        sdf_dir: str,
        batch_size: DictConfig,
        num_workers: DictConfig,
        split_seed: int = 0,
        train_ratio: float = 0.9,
        val_ratio: float = 0.05,
        test_ratio: float = 0.05,
        **dataset_kwargs,
    ):
        super().__init__()
        self.csv_path = csv_path
        self.sdf_dir = sdf_dir
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.split = SplitConfig(
            seed=int(split_seed),
            train_ratio=float(train_ratio),
            val_ratio=float(val_ratio),
            test_ratio=float(test_ratio),
        )
        self.dataset_kwargs = dataset_kwargs

        self.dataset: Optional[CCSClusterDataset] = None
        self.train_dataset: Optional[Dataset] = None
        self.val_dataset: Optional[Dataset] = None
        self.test_dataset: Optional[Dataset] = None

        self.ccs_scaler: Optional[StandardScaler] = None

    def prepare_data(self) -> None:
        return None

    def setup(self, stage: Optional[str] = None) -> None:
        if self.dataset is None:
            self.dataset = CCSClusterDataset(self.csv_path, self.sdf_dir, **self.dataset_kwargs)

            train_idx, val_idx, test_idx = _split_indices(len(self.dataset), self.split)
            self.train_dataset = Subset(self.dataset, train_idx.tolist())
            self.val_dataset = Subset(self.dataset, val_idx.tolist())
            self.test_dataset = Subset(self.dataset, test_idx.tolist())

            train_ccs = self.dataset.df.iloc[train_idx][self.dataset.ccs_col].astype(float).to_numpy()
            mean = np.array([train_ccs.mean()], dtype=np.float32)
            std = np.array([train_ccs.std() + 1e-12], dtype=np.float32)
            self.ccs_scaler = StandardScaler(means=mean, stds=std, replace_nan_token=0.0)

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_dataset,
            shuffle=True,
            batch_size=self.batch_size.train,
            num_workers=self.num_workers.train,
            worker_init_fn=worker_init_fn,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_dataset,
            shuffle=False,
            batch_size=self.batch_size.val,
            num_workers=self.num_workers.val,
            worker_init_fn=worker_init_fn,
        )

    def test_dataloader(self) -> DataLoader:
        return DataLoader(
            self.test_dataset,
            shuffle=False,
            batch_size=self.batch_size.test,
            num_workers=self.num_workers.test,
            worker_init_fn=worker_init_fn,
        )
