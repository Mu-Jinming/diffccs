from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch

from eval_utils import load_model


def _as_dir(p: Path) -> Path:
    return p if p.is_dir() else p.parent


def _kabsch_align(P: torch.Tensor, Q: torch.Tensor) -> torch.Tensor:
    # TODO
    pass



def _rmsd(P: torch.Tensor, Q: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    d2 = (P - Q).pow(2).sum(dim=-1).mean()
    return torch.sqrt(d2 + eps)


def _kabsch_rmsd(P: torch.Tensor, Q: torch.Tensor) -> torch.Tensor:
    n = int(P.shape[0])
    if n <= 1:
        return torch.zeros((), device=P.device, dtype=P.dtype)
    Pc = P - P.mean(dim=0, keepdim=True)
    Qc = Q - Q.mean(dim=0, keepdim=True)
    Palign = _kabsch_align(Pc, Qc)
    return _rmsd(Palign, Qc)


@torch.no_grad()
def evaluate(
    loader,
    model,
    num_evals: int,
    num_steps: int,
    rmsd_thresh: float,
    device: torch.device,
    save_samples: bool,
) -> Dict:
    per_mol: List[Dict] = []
    best_rmsds: List[float] = []
    match_flags: List[int] = []
    all_rmsds_flat: List[float] = []

    for batch in loader:
        batch = batch.to(device)
        out_ref = batch.cart_coords
        atom_types = batch.atom_types
        ptr = batch.ptr
        B = int(batch.num_graphs)

        mol_ids = list(batch.mol_id) if hasattr(batch, "mol_id") else [""] * B
        smiles = list(batch.smiles) if hasattr(batch, "smiles") else [""] * B
        ccs = batch.ccs.view(-1).detach() if hasattr(batch, "ccs") else torch.full((B,), float("nan"), device=device)

        samples_k = []
        for _ in range(int(num_evals)):
            out = model.sample(batch, num_steps=int(num_steps))
            samples_k.append(out["cart_coords"].detach())

        for g in range(B):
            s = int(ptr[g].item())
            e = int(ptr[g + 1].item())
            ref = out_ref[s:e]
            z = atom_types[s:e].detach()

            rmsds_g = []
            for k in range(int(num_evals)):
                gen = samples_k[k][s:e]
                r = _kabsch_rmsd(gen, ref)
                rmsds_g.append(float(r.detach().cpu().item()))

            best = min(rmsds_g) if len(rmsds_g) > 0 else float("inf")
            match = 1 if best < float(rmsd_thresh) else 0

            rec = {
                "mol_id": mol_ids[g],
                "smiles": smiles[g],
                "ccs": float(ccs[g].detach().cpu().item()) if torch.isfinite(ccs[g]) else float("nan"),
                "num_atoms": int(e - s),
                "atom_types": z.detach().cpu(),
                "rmsd_all": rmsds_g,
                "rmsd_best": best,
                "match": match,
            }

            if save_samples:
                rec["ref_coords"] = ref.detach().cpu()
                rec["samples"] = torch.stack([samples_k[k][s:e].detach().cpu() for k in range(int(num_evals))], dim=0)

            per_mol.append(rec)
            best_rmsds.append(best)
            match_flags.append(match)
            all_rmsds_flat.extend(rmsds_g)

    t_best = torch.tensor(best_rmsds, dtype=torch.float64)
    t_match = torch.tensor(match_flags, dtype=torch.float64)
    t_all = torch.tensor(all_rmsds_flat, dtype=torch.float64) if len(all_rmsds_flat) else torch.tensor([], dtype=torch.float64)

    metrics = {
        "num_mols": int(len(per_mol)),
        "num_evals": int(num_evals),
        "num_steps": int(num_steps),
        "rmsd_thresh": float(rmsd_thresh),
        "matching_rate_best_of_k": float(t_match.mean().item()) if t_match.numel() else 0.0,
        "best_rmsd_mean": float(t_best.mean().item()) if t_best.numel() else float("nan"),
        "best_rmsd_median": float(t_best.median().item()) if t_best.numel() else float("nan"),
        "all_rmsd_mean": float(t_all.mean().item()) if t_all.numel() else float("nan"),
        "all_rmsd_median": float(t_all.median().item()) if t_all.numel() else float("nan"),
    }

    return {"metrics": metrics, "per_mol": per_mol}


def main(args):
    model_path = Path(args.model_path)
    save_dir = _as_dir(model_path)

    model, test_loader, _ = load_model(model_path, load_data=True, testing=True)

    device = torch.device("cuda") if torch.cuda.is_available() and not args.cpu else torch.device("cpu")
    model = model.to(device)
    model.eval()

    t0 = time.time()
    out = evaluate(
        test_loader,
        model,
        num_evals=args.num_evals,
        num_steps=args.num_steps,
        rmsd_thresh=args.rmsd_thresh,
        device=device,
        save_samples=args.save_samples,
    )
    out["time_sec"] = time.time() - t0
    out["eval_setting"] = vars(args)

    name = "eval_cluster_ddpm.pt" if args.label == "" else f"eval_cluster_ddpm_{args.label}.pt"
    torch.save(out, save_dir / name)

    m = out["metrics"]
    print(f"Saved to: {save_dir / name}")
    print(
        f"num_mols={m['num_mols']}  K={m['num_evals']}  steps={m['num_steps']}  "
        f"thr={m['rmsd_thresh']}  matching_rate(best-of-K)={m['matching_rate_best_of_k']:.4f}  "
        f"best_rmsd_mean={m['best_rmsd_mean']:.4f}  best_rmsd_median={m['best_rmsd_median']:.4f}"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", required=True, help="ckpt path or directory")
    p.add_argument("--num_evals", type=int, default=1)
    p.add_argument("--num_steps", type=int, default=1000)
    p.add_argument("--rmsd_thresh", type=float, default=0.5)
    p.add_argument("--save_samples", action="store_true")
    p.add_argument("--label", default="")
    p.add_argument("--cpu", action="store_true")
    main(p.parse_args())
