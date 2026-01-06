import itertools
import os
from pathlib import Path

import hydra
import numpy as np
import smact
import torch
from hydra import initialize_config_dir
from hydra.experimental import compose
from scipy.spatial.distance import cdist, pdist
from smact.screening import pauling_test
from torch_geometric.data import DataLoader

from diffcca.common.constants import CompScalerMeans, CompScalerStds
from diffcca.common.data_utils import StandardScaler, chemical_symbols
from diffcca.pl_data.datamodule import worker_init_fn
from diffcca.pl_data.dataset import TensorCrystDataset

CompScaler = StandardScaler(
    means=np.asarray(CompScalerMeans),
    stds=np.asarray(CompScalerStds),
    replace_nan_token=0.0,
)


recommand_step_lr = {
    "csp": {"perov_5": 5e-7, "carbon_24": 5e-6, "mp_20": 1e-5, "mpts_52": 1e-5},
    "csp_multi": {"perov_5": 5e-7, "carbon_24": 5e-7, "mp_20": 1e-5, "mpts_52": 1e-5},
    "gen": {"perov_5": 1e-6, "carbon_24": 1e-5, "mp_20": 5e-6},
}


def load_config(model_path: Path):
    with initialize_config_dir(str(model_path)):
        return compose(config_name="hparams")


def _pick_checkpoint(model_path: Path):
    ckpts = list(model_path.glob("*.ckpt"))
    if not ckpts:
        return None
    last = next((p for p in ckpts if "last" in p.name), None)
    if last is not None:
        return str(last)

    def epoch_of(p: Path) -> int:
        try:
            return int(p.name.split("-")[0].split("=")[1])
        except Exception:
            return -1

    return str(max(ckpts, key=epoch_of))


def load_model(model_path, load_data=False, testing=True):
    model_path = Path(model_path)
    with initialize_config_dir(str(model_path)):
        cfg = compose(config_name="hparams")

        model = hydra.utils.instantiate(
            cfg.model,
            optim=cfg.optim,
            data=cfg.data,
            logging=cfg.logging,
            _recursive_=False,
        )

        ckpt = _pick_checkpoint(model_path)
        hparams_file = os.path.join(model_path, "hparams.yaml")
        model = model.load_from_checkpoint(ckpt, hparams_file=hparams_file, strict=False)

        try:
            model.lattice_scaler = torch.load(model_path / "lattice_scaler.pt")
            model.scaler = torch.load(model_path / "prop_scaler.pt")
        except Exception:
            pass

        try:
            model.ccs_scaler = torch.load(model_path / "ccs_scaler.pt")
        except Exception:
            pass

        if not load_data:
            return model, None, cfg

        datamodule = hydra.utils.instantiate(cfg.data.datamodule, _recursive_=False, scaler_path=model_path) \
            if "scaler_path" in cfg.data.datamodule else hydra.utils.instantiate(cfg.data.datamodule, _recursive_=False)

        if testing:
            datamodule.setup("test")
            test_loader = datamodule.test_dataloader() if not isinstance(datamodule.test_dataloader(), list) else datamodule.test_dataloader()[0]
        else:
            datamodule.setup()
            train_loader = datamodule.train_dataloader(shuffle=False)
            val_loader = datamodule.val_dataloader() if not isinstance(datamodule.val_dataloader(), list) else datamodule.val_dataloader()[0]
            test_loader = (train_loader, val_loader)

        return model, test_loader, cfg


def get_fp_pdist(fp_array):
    arr = np.asarray(fp_array) if isinstance(fp_array, list) else fp_array
    return pdist(arr).mean()


def filter_fps(struc_fps, comp_fps):
    keep = [(s, c) for s, c in zip(struc_fps, comp_fps) if s is not None and c is not None]
    if not keep:
        return [], []
    s, c = zip(*keep)
    return list(s), list(c)


def compute_cov(crys, gt_crys, struc_cutoff, comp_cutoff, num_gen_crystals=None):
    struc_fps = [c.struct_fp for c in crys]
    comp_fps = [c.comp_fp for c in crys]
    gt_struc_fps = [c.struct_fp for c in gt_crys]
    gt_comp_fps = [c.comp_fp for c in gt_crys]

    if num_gen_crystals is None:
        num_gen_crystals = len(struc_fps)

    struc_fps, comp_fps = filter_fps(struc_fps, comp_fps)

    comp_fps = np.asarray(CompScaler.transform(comp_fps))
    gt_comp_fps = np.asarray(CompScaler.transform(gt_comp_fps))
    struc_fps = np.asarray(struc_fps)
    gt_struc_fps = np.asarray(gt_struc_fps)

    struc_dist = cdist(struc_fps, gt_struc_fps)
    comp_dist = cdist(comp_fps, gt_comp_fps)

    struc_recall_dist = struc_dist.min(axis=0)
    struc_precision_dist = struc_dist.min(axis=1)
    comp_recall_dist = comp_dist.min(axis=0)
    comp_precision_dist = comp_dist.min(axis=1)

    cov_recall = np.mean((struc_recall_dist <= struc_cutoff) & (comp_recall_dist <= comp_cutoff))
    cov_precision = (
        np.sum((struc_precision_dist <= struc_cutoff) & (comp_precision_dist <= comp_cutoff))
        / num_gen_crystals
    )

    metrics_dict = {
        "cov_recall": float(cov_recall),
        "cov_precision": float(cov_precision),
        "amsd_recall": float(np.mean(struc_recall_dist)),
        "amsd_precision": float(np.mean(struc_precision_dist)),
        "amcd_recall": float(np.mean(comp_recall_dist)),
        "amcd_precision": float(np.mean(comp_precision_dist)),
    }

    combined_dist_dict = {
        "struc_recall_dist": struc_recall_dist.tolist(),
        "struc_precision_dist": struc_precision_dist.tolist(),
        "comp_recall_dist": comp_recall_dist.tolist(),
        "comp_precision_dist": comp_precision_dist.tolist(),
    }

    return metrics_dict, combined_dist_dict
