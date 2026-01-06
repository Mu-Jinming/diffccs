from pathlib import Path
from typing import List

import hydra
import numpy as np
import omegaconf
import pytorch_lightning as pl
import torch
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning import Callback, seed_everything
from pytorch_lightning.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger

import wandb
from diffcca.common.utils import PROJECT_ROOT, log_hyperparameters


def build_callbacks(cfg: DictConfig) -> List[Callback]:
    callbacks: List[Callback] = []

    if "lr_monitor" in cfg.logging:
        callbacks.append(
            LearningRateMonitor(
                logging_interval=cfg.logging.lr_monitor.logging_interval,
                log_momentum=cfg.logging.lr_monitor.log_momentum,
            )
        )

    if "early_stopping" in cfg.train:
        callbacks.append(
            EarlyStopping(
                monitor=cfg.train.monitor_metric,
                mode=cfg.train.monitor_metric_mode,
                patience=cfg.train.early_stopping.patience,
                verbose=cfg.train.early_stopping.verbose,
            )
        )

    if "model_checkpoints" in cfg.train:
        callbacks.append(
            ModelCheckpoint(
                dirpath=Path(HydraConfig.get().run.dir),
                monitor=cfg.train.monitor_metric,
                mode=cfg.train.monitor_metric_mode,
                save_top_k=cfg.train.model_checkpoints.save_top_k,
                verbose=cfg.train.model_checkpoints.verbose,
                save_last=cfg.train.model_checkpoints.save_last,
            )
        )

    return callbacks


def _latest_checkpoint(hydra_dir: Path):
    ckpts = list(hydra_dir.glob("*.ckpt"))
    if not ckpts:
        return None

    def epoch_of(p: Path) -> int:
        try:
            return int(p.name.split("-")[0].split("=")[1])
        except Exception:
            return -1

    return str(max(ckpts, key=epoch_of))


def run(cfg: DictConfig) -> None:
    if cfg.train.deterministic:
        seed_everything(cfg.train.random_seed)

    if cfg.train.pl_trainer.fast_dev_run:
        cfg.train.pl_trainer.gpus = 0
        cfg.data.datamodule.num_workers.train = 0
        cfg.data.datamodule.num_workers.val = 0
        cfg.data.datamodule.num_workers.test = 0
        cfg.logging.wandb.mode = "online"

    hydra_dir = Path(HydraConfig.get().run.dir)
    hydra_dir.mkdir(parents=True, exist_ok=True)

    datamodule: pl.LightningDataModule = hydra.utils.instantiate(cfg.data.datamodule, _recursive_=False)

    model: pl.LightningModule = hydra.utils.instantiate(
        cfg.model,
        optim=cfg.optim,
        data=cfg.data,
        logging=cfg.logging,
        _recursive_=False,
    )

    if hasattr(datamodule, "lattice_scaler") and getattr(datamodule, "scaler", None) is not None:
        model.lattice_scaler = datamodule.lattice_scaler.copy()
        model.scaler = datamodule.scaler.copy()
        torch.save(datamodule.lattice_scaler, hydra_dir / "lattice_scaler.pt")
        torch.save(datamodule.scaler, hydra_dir / "prop_scaler.pt")

    if hasattr(datamodule, "ccs_scaler") and getattr(datamodule, "ccs_scaler", None) is not None:
        model.ccs_scaler = datamodule.ccs_scaler.copy()
        torch.save(datamodule.ccs_scaler, hydra_dir / "ccs_scaler.pt")

    callbacks: List[Callback] = build_callbacks(cfg=cfg)

    wandb_logger = None
    if "wandb" in cfg.logging:
        wandb_logger = WandbLogger(
            **cfg.logging.wandb,
            settings=wandb.Settings(start_method="fork"),
            tags=cfg.core.tags,
        )
        wandb_logger.watch(
            model,
            log=cfg.logging.wandb_watch.log,
            log_freq=cfg.logging.wandb_watch.log_freq,
        )

    (hydra_dir / "hparams.yaml").write_text(OmegaConf.to_yaml(cfg))

    ckpt = _latest_checkpoint(hydra_dir)

    trainer = pl.Trainer(
        default_root_dir=hydra_dir,
        logger=wandb_logger,
        callbacks=callbacks,
        deterministic=cfg.train.deterministic,
        check_val_every_n_epoch=cfg.logging.val_check_interval,
        # progress_bar_refresh_rate=cfg.logging.progress_bar_refresh_rate,
        resume_from_checkpoint=ckpt,
        **cfg.train.pl_trainer,
    )

    log_hyperparameters(trainer=trainer, model=model, cfg=cfg)

    trainer.fit(model=model, datamodule=datamodule)
    trainer.test(datamodule=datamodule)

    if wandb_logger is not None:
        wandb_logger.experiment.finish()


@hydra.main(config_path=str(PROJECT_ROOT / "conf"), config_name="default")
def main(cfg: omegaconf.DictConfig):
    run(cfg)


if __name__ == "__main__":
    main()
