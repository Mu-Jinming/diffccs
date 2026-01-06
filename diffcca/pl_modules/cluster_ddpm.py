from __future__ import annotations

from typing import Any, Dict, Optional

import hydra
import pytorch_lightning as pl
import torch
import torch.nn.functional as F
from torch_scatter import scatter

from diffcca.pl_modules.cluster_denoiser import ClusterDenoiser


def _center_per_graph(x: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
    mean = scatter(x, batch, dim=0, reduce="mean")
    return x - mean[batch]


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


class ClusterDDPM(BaseModule):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        self.beta_scheduler = hydra.utils.instantiate(self.hparams.beta_scheduler)
        self.timesteps = int(self.beta_scheduler.timesteps)

        self.denoiser: ClusterDenoiser = hydra.utils.instantiate(self.hparams.denoiser)

        self.ccs_scaler = None

    def _scale_ccs(self, ccs: torch.Tensor) -> torch.Tensor:
        if self.ccs_scaler is None:
            return ccs
        self.ccs_scaler.match_device(ccs)
        return self.ccs_scaler.transform(ccs)

    def forward(self, batch) -> Dict[str, torch.Tensor]:
        bsz = int(batch.num_graphs)
        t = self.beta_scheduler.uniform_sample_t(bsz, self.device)

        x0 = batch.cart_coords.float()
        x0 = _center_per_graph(x0, batch.batch)

        eps = torch.randn_like(x0)

        a_bar = self.beta_scheduler.alphas_cumprod[t]
        a_bar_nodes = a_bar.repeat_interleave(batch.num_atoms)[:, None]

        x_t = torch.sqrt(a_bar_nodes) * x0 + torch.sqrt(1.0 - a_bar_nodes) * eps

        ccs = self._scale_ccs(batch.ccs.float())
        eps_hat = self.denoiser(
            x_t=x_t,
            atom_types=batch.atom_types,
            edge_index=batch.edge_index,
            batch=batch.batch,
            t=t.float(),
            ccs=ccs,
        )

        loss = F.mse_loss(eps_hat, eps)
        return {"loss": loss}

    @torch.no_grad()
    def sample(self, batch, num_steps: Optional[int] = None) -> Dict[str, torch.Tensor]:
        num_steps = int(self.timesteps if num_steps is None else num_steps)

        betas = self.beta_scheduler.betas
        alphas = self.beta_scheduler.alphas
        a_bars = self.beta_scheduler.alphas_cumprod

        x = torch.randn((batch.num_nodes, 3), device=self.device)
        x = _center_per_graph(x, batch.batch)

        ccs = self._scale_ccs(batch.ccs.float())

        for t in range(num_steps, 0, -1):
            tt = torch.full((batch.num_graphs,), t, device=self.device, dtype=torch.long)

            eps_hat = self.denoiser(
                x_t=x,
                atom_types=batch.atom_types,
                edge_index=batch.edge_index,
                batch=batch.batch,
                t=tt.float(),
                ccs=ccs,
            )

            beta_t = betas[t]
            alpha_t = alphas[t]
            a_bar_t = a_bars[t]
            a_bar_prev = a_bars[t - 1] if t > 1 else torch.tensor(1.0, device=self.device)

            beta_t = beta_t.to(self.device)
            alpha_t = alpha_t.to(self.device)
            a_bar_t = a_bar_t.to(self.device)
            a_bar_prev = a_bar_prev.to(self.device)

            coef = beta_t / torch.sqrt(1.0 - a_bar_t)
            mean = (1.0 / torch.sqrt(alpha_t)) * (x - coef * eps_hat)

            var = beta_t * (1.0 - a_bar_prev) / (1.0 - a_bar_t)
            if t > 1:
                x = mean + torch.sqrt(var) * torch.randn_like(x)
            else:
                x = mean

            x = _center_per_graph(x, batch.batch)

        return {
            "cart_coords": x.detach(),
            "num_atoms": batch.num_atoms.detach(),
            "atom_types": batch.atom_types.detach(),
            "ccs": batch.ccs.detach(),
        }

    def training_step(self, batch: Any, batch_idx: int):
        out = self(batch)
        loss = out["loss"]
        self.log_dict({"train_loss": loss}, on_step=True, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch: Any, batch_idx: int):
        out = self(batch)
        loss = out["loss"]
        self.log_dict({"val_loss": loss}, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def test_step(self, batch: Any, batch_idx: int):
        out = self(batch)
        loss = out["loss"]
        self.log_dict({"test_loss": loss})
        return loss
