import math
from typing import Any, Tuple

import hydra
import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from diffcca.common.data_utils import lattice_params_to_matrix_torch
from diffcca.pl_modules.diff_utils import d_log_p_wrapped_normal

MAX_ATOMIC_NUM = 100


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


class SinusoidalTimeEmbeddings(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, time: torch.Tensor) -> torch.Tensor:
        device = time.device
        half = self.dim // 2
        scale = math.log(10000) / (half - 1)
        freqs = torch.exp(torch.arange(half, device=device) * -scale)
        args = time[:, None] * freqs[None, :]
        return torch.cat((args.sin(), args.cos()), dim=-1)


class CSPDiffusion(BaseModule):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        td = self.hparams.time_dim
        self.time_dim = td
        self.time_embedding = SinusoidalTimeEmbeddings(td)

        self.decoder = hydra.utils.instantiate(
            self.hparams.decoder,
            latent_dim=self.hparams.latent_dim + td,
            _recursive_=False,
        )
        self.beta_scheduler = hydra.utils.instantiate(self.hparams.beta_scheduler)
        self.sigma_scheduler = hydra.utils.instantiate(self.hparams.sigma_scheduler)

        self.keep_lattice = self.hparams.cost_lattice < 1e-5
        self.keep_coords = self.hparams.cost_coord < 1e-5

    def forward(self, batch):
        bsz = batch.num_graphs
        times = self.beta_scheduler.uniform_sample_t(bsz, self.device)
        time_emb = self.time_embedding(times)

        a_bar = self.beta_scheduler.alphas_cumprod[times]
        c0 = torch.sqrt(a_bar)
        c1 = torch.sqrt(1.0 - a_bar)

        sigmas = self.sigma_scheduler.sigmas[times]
        sigmas_norm = self.sigma_scheduler.sigmas_norm[times]

        lattices = lattice_params_to_matrix_torch(batch.lengths, batch.angles)
        frac_coords = batch.frac_coords

        eps_l = torch.randn_like(lattices)
        eps_x = torch.randn_like(frac_coords)

        input_lattice = c0[:, None, None] * lattices + c1[:, None, None] * eps_l

        sig_per_atom = sigmas.repeat_interleave(batch.num_atoms)[:, None]
        sig_norm_per_atom = sigmas_norm.repeat_interleave(batch.num_atoms)[:, None]
        input_frac = (frac_coords + sig_per_atom * eps_x) % 1.0

        if self.keep_coords:
            input_frac = frac_coords
        if self.keep_lattice:
            input_lattice = lattices

        pred_l, pred_x = self.decoder(
            time_emb,
            batch.atom_types,
            input_frac,
            input_lattice,
            batch.num_atoms,
            batch.batch,
        )

        target_x = d_log_p_wrapped_normal(sig_per_atom * eps_x, sig_per_atom) / torch.sqrt(
            sig_norm_per_atom
        )

        loss_lattice = F.mse_loss(pred_l, eps_l)
        loss_coord = F.mse_loss(pred_x, target_x)
        loss = self.hparams.cost_lattice * loss_lattice + self.hparams.cost_coord * loss_coord

        return {"loss": loss, "loss_lattice": loss_lattice, "loss_coord": loss_coord}

    @torch.no_grad()
    def sample(self, batch, step_lr: float = 1e-5):
        device = self.device
        bsz = batch.num_graphs
        t_start = self.beta_scheduler.timesteps

        l0 = torch.randn((bsz, 3, 3), device=device)
        x0 = torch.rand((batch.num_nodes, 3), device=device)

        if self.keep_coords:
            x0 = batch.frac_coords
        if self.keep_lattice:
            l0 = lattice_params_to_matrix_torch(batch.lengths, batch.angles)

        traj = {
            t_start: {
                "num_atoms": batch.num_atoms,
                "atom_types": batch.atom_types,
                "frac_coords": x0 % 1.0,
                "lattices": l0,
            }
        }

        def noise_like(t: int) -> Tuple[torch.Tensor, torch.Tensor]:
            if t > 1:
                return torch.randn_like(l0), torch.randn_like(x0)
            return torch.zeros_like(l0), torch.zeros_like(x0)

        for t in tqdm(range(t_start, 0, -1)):
            times = torch.full((bsz,), t, device=device)
            time_emb = self.time_embedding(times)

            alphas = self.beta_scheduler.alphas[t]
            a_bar = self.beta_scheduler.alphas_cumprod[t]
            sig_l = self.beta_scheduler.sigmas[t]
            sigma_x = self.sigma_scheduler.sigmas[t]
            sigma_norm = self.sigma_scheduler.sigmas_norm[t]

            c0 = 1.0 / torch.sqrt(alphas)
            c1 = (1.0 - alphas) / torch.sqrt(1.0 - a_bar)

            x_t = traj[t]["frac_coords"]
            l_t = traj[t]["lattices"]
            if self.keep_coords:
                x_t = x0
            if self.keep_lattice:
                l_t = l0

            rand_l, rand_x = noise_like(t)
            step_size = step_lr * (sigma_x / self.sigma_scheduler.sigma_begin) ** 2
            std_x = torch.sqrt(2.0 * step_size)

            pred_l, pred_x = self.decoder(
                time_emb, batch.atom_types, x_t, l_t, batch.num_atoms, batch.batch
            )
            pred_x = pred_x * torch.sqrt(sigma_norm)

            x_half = x_t if self.keep_coords else (x_t - step_size * pred_x + std_x * rand_x)
            l_half = l_t

            rand_l, rand_x = noise_like(t)
            adj_sigma_x = self.sigma_scheduler.sigmas[t - 1]
            step_size = sigma_x**2 - adj_sigma_x**2
            std_x = torch.sqrt((adj_sigma_x**2 * (sigma_x**2 - adj_sigma_x**2)) / (sigma_x**2))

            pred_l, pred_x = self.decoder(
                time_emb, batch.atom_types, x_half, l_half, batch.num_atoms, batch.batch
            )
            pred_x = pred_x * torch.sqrt(sigma_norm)

            x_prev = x_t if self.keep_coords else (x_half - step_size * pred_x + std_x * rand_x)
            l_prev = (
                l_t
                if self.keep_lattice
                else (c0 * (l_half - c1 * pred_l) + sig_l * rand_l)
            )

            traj[t - 1] = {
                "num_atoms": batch.num_atoms,
                "atom_types": batch.atom_types,
                "frac_coords": x_prev % 1.0,
                "lattices": l_prev,
            }

        traj_stack = {
            "num_atoms": batch.num_atoms,
            "atom_types": batch.atom_types,
            "all_frac_coords": torch.stack([traj[i]["frac_coords"] for i in range(t_start, -1, -1)]),
            "all_lattices": torch.stack([traj[i]["lattices"] for i in range(t_start, -1, -1)]),
        }
        return traj[0], traj_stack

    def training_step(self, batch: Any, batch_idx: int):
        out = self(batch)
        loss = out["loss"]

        self.log_dict(
            {
                "train_loss": loss,
                "lattice_loss": out["loss_lattice"],
                "coord_loss": out["loss_coord"],
            },
            on_step=True,
            on_epoch=True,
            prog_bar=True,
        )
        return None if loss.isnan() else loss

    def validation_step(self, batch: Any, batch_idx: int):
        out = self(batch)
        log_dict, loss = self.compute_stats(out, prefix="val")
        self.log_dict(log_dict, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def test_step(self, batch: Any, batch_idx: int):
        out = self(batch)
        log_dict, loss = self.compute_stats(out, prefix="test")
        self.log_dict(log_dict)
        return loss

    def compute_stats(self, output_dict, prefix: str):
        loss = output_dict["loss"]
        return (
            {
                f"{prefix}_loss": loss,
                f"{prefix}_lattice_loss": output_dict["loss_lattice"],
                f"{prefix}_coord_loss": output_dict["loss_coord"],
            },
            loss,
        )
