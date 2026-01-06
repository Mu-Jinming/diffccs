from typing import Any, Dict

import hydra
import omegaconf
import pytorch_lightning as pl
import torch
import torch.nn as nn
from torch.nn import functional as F

from diffcca.common.data_utils import lengths_angles_to_volume, mard
from diffcca.common.utils import PROJECT_ROOT

MAX_ATOMIC_NUM = 100


def build_mlp(in_dim: int, hidden_dim: int, fc_num_layers: int, out_dim: int) -> nn.Sequential:
    layers = [nn.Linear(in_dim, hidden_dim), nn.ReLU()]
    layers.extend(
        nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU())
        for _ in range(max(fc_num_layers - 1, 0))
    )
    flat = []
    for blk in layers:
        if isinstance(blk, nn.Sequential):
            flat.extend(list(blk))
        else:
            flat.append(blk)
    flat.append(nn.Linear(hidden_dim, out_dim))
    return nn.Sequential(*flat)


class BaseModule(pl.LightningModule):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__()
        self.save_hyperparameters()
        if hasattr(self.hparams, "model"):
            self._hparams = self.hparams.model

    def configure_optimizers(self):
        opt = hydra.utils.instantiate(
            self.hparams.optim.optimizer, params=self.parameters(), _convert_="partial"
        )
        if not self.hparams.optim.use_lr_scheduler:
            return [opt]
        sched = hydra.utils.instantiate(self.hparams.optim.lr_scheduler, optimizer=opt)
        return {"optimizer": opt, "lr_scheduler": sched, "monitor": "val_loss"}


class CrystGNN_Supervise(BaseModule):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.encoder = hydra.utils.instantiate(self.hparams.encoder)

    def forward(self, batch) -> Dict[str, torch.Tensor]:
        return self.encoder(batch)

    def training_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
        preds = self(batch)
        loss = F.mse_loss(preds, batch.y)
        self.log_dict({"train_loss": loss}, on_step=True, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
        preds = self(batch)
        log_dict, loss = self.compute_stats(batch, preds, prefix="val")
        self.log_dict(log_dict, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def test_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
        preds = self(batch)
        log_dict, loss = self.compute_stats(batch, preds, prefix="test")
        self.log_dict(log_dict)
        return loss

    def compute_stats(self, batch, preds: torch.Tensor, prefix: str):
        loss = F.mse_loss(preds, batch.y)

        self.scaler.match_device(preds)
        y_hat = self.scaler.inverse_transform(preds)
        y_true = self.scaler.inverse_transform(batch.y)
        mae = (y_hat - y_true).abs().mean()

        log_dict = {f"{prefix}_loss": loss, f"{prefix}_mae": mae}

        if self.hparams.data.prop != "scaled_lattice":
            return log_dict, loss

        pred_lengths, pred_angles = y_hat[:, :3], y_hat[:, 3:]
        if self.hparams.data.lattice_scale_method == "scale_length":
            pred_lengths = pred_lengths * batch.num_atoms.view(-1, 1).float().pow(1 / 3)

        lengths_mae = (pred_lengths - batch.lengths).abs().mean()
        angles_mae = (pred_angles - batch.angles).abs().mean()

        lengths_mard = mard(batch.lengths, pred_lengths)
        angles_mard = mard(batch.angles, pred_angles)

        pred_vol = lengths_angles_to_volume(pred_lengths, pred_angles)
        true_vol = lengths_angles_to_volume(batch.lengths, batch.angles)
        vol_mard = mard(true_vol, pred_vol)

        log_dict.update(
            {
                f"{prefix}_lengths_mae": lengths_mae,
                f"{prefix}_angles_mae": angles_mae,
                f"{prefix}_lengths_mard": lengths_mard,
                f"{prefix}_angles_mard": angles_mard,
                f"{prefix}_volumes_mard": vol_mard,
            }
        )
        return log_dict, loss


@hydra.main(config_path=str(PROJECT_ROOT / "conf"), config_name="default")
def main(cfg: omegaconf.DictConfig):
    return hydra.utils.instantiate(
        cfg.model,
        optim=cfg.optim,
        data=cfg.data,
        logging=cfg.logging,
        _recursive_=False,
    )


if __name__ == "__main__":
    main()
