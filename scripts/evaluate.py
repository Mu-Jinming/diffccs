import argparse
import time
from pathlib import Path

import torch
from torch_geometric.data import Batch

from eval_utils import lattices_to_params_shape, load_model, recommand_step_lr


def diffusion(loader, model, num_evals: int, step_lr: float = 1e-5):
    frac_coords_chunks = []
    num_atoms_chunks = []
    atom_types_chunks = []
    lattices_chunks = []
    input_data_list = []

    use_cuda = torch.cuda.is_available()

    for batch_idx, batch in enumerate(loader):
        if use_cuda:
            batch = batch.cuda()

        per_eval_frac = []
        per_eval_num_atoms = []
        per_eval_atom_types = []
        per_eval_lattices = []

        for eval_idx in range(num_evals):
            print(f"batch {batch_idx} / {len(loader)}, sample {eval_idx} / {num_evals}")
            outputs, _ = model.sample(batch, step_lr=step_lr)

            per_eval_frac.append(outputs["frac_coords"].detach().cpu())
            per_eval_num_atoms.append(outputs["num_atoms"].detach().cpu())
            per_eval_atom_types.append(outputs["atom_types"].detach().cpu())
            per_eval_lattices.append(outputs["lattices"].detach().cpu())

        frac_coords_chunks.append(torch.stack(per_eval_frac, dim=0))
        num_atoms_chunks.append(torch.stack(per_eval_num_atoms, dim=0))
        atom_types_chunks.append(torch.stack(per_eval_atom_types, dim=0))
        lattices_chunks.append(torch.stack(per_eval_lattices, dim=0))

        input_data_list.extend(batch.to_data_list())

    frac_coords = torch.cat(frac_coords_chunks, dim=1)
    num_atoms = torch.cat(num_atoms_chunks, dim=1)
    atom_types = torch.cat(atom_types_chunks, dim=1)
    lattices = torch.cat(lattices_chunks, dim=1)

    lengths, angles = lattices_to_params_shape(lattices)
    input_data_batch = Batch.from_data_list(input_data_list)

    return frac_coords, atom_types, lattices, lengths, angles, num_atoms, input_data_batch


def main(args):
    model_path = Path(args.model_path)
    model, test_loader, _ = load_model(model_path, load_data=True)

    if torch.cuda.is_available():
        model = model.to("cuda")

    print("Evaluate the diffusion model.")

    if args.step_lr >= 0:
        step_lr = args.step_lr
    else:
        key = "csp" if args.num_evals == 1 else "csp_multi"
        step_lr = recommand_step_lr[key][args.dataset]

    start_time = time.time()
    (
        frac_coords,
        atom_types,
        lattices,
        lengths,
        angles,
        num_atoms,
        input_data_batch,
    ) = diffusion(test_loader, model, args.num_evals, step_lr)

    diff_out_name = "eval_diff.pt" if args.label == "" else f"eval_diff_{args.label}.pt"

    torch.save(
        {
            "eval_setting": args,
            "input_data_batch": input_data_batch,
            "frac_coords": frac_coords,
            "num_atoms": num_atoms,
            "atom_types": atom_types,
            "lattices": lattices,
            "lengths": lengths,
            "angles": angles,
            "time": time.time() - start_time,
        },
        model_path / diff_out_name,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--step_lr", default=-1, type=float)
    parser.add_argument("--num_evals", default=1, type=int)
    parser.add_argument("--label", default="")
    main(parser.parse_args())
