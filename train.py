"""Train and evaluate StepMIL or a MIL baseline on one dataset.

Training uses bag labels only. The checkpoint is selected by validation bag mAP, and timestep
labels are read once, to evaluate the selected checkpoint on the test split.

    python train.py --dataset hapt --data_root /path/to/hapt
    python train.py --dataset opportunity --data_root /path/to/OpportunityUCIDataset --fold 0
    python train.py --dataset dodh --data_root /path/to/dodh --scorer 0
    python train.py --dataset hapt --data_root /path/to/hapt --model millet
"""
import argparse
import copy
import json
import os
import random
import time
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataloaders import BATCH_SIZES, DATASETS, build_dataset
from lookahead import Lookahead
from metrics import evaluate_bag, evaluate_instances, is_better
from models import MODELS, POOLINGS, build_model
from models.lstp import lstp_loss


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def gap_to_edge_mask(gap: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    """[B, T] gap mask -> [B, T - 1] edge mask that is zero on every edge touching a gap."""
    if gap is None:
        return None
    return (~(gap[:, :-1] | gap[:, 1:])).to(torch.float32)


def run_name(args: argparse.Namespace) -> str:
    name = f"{args.dataset}_{args.model}_s{args.seed}"
    if args.dataset == "opportunity":
        name += f"_f{args.fold}"
    if args.dataset == "dodh":
        name += f"_sc{args.scorer}"
    return name + (f"_{args.tag}" if args.tag else "")


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")

    train_ds, val_ds, test_ds, meta = build_dataset(args.dataset, args.data_root,
                                                    fold=args.fold, scorer=args.scorer)
    model = build_model(args.model, meta["n_channels"], meta["n_classes"], args.embed_dim,
                        pooling=args.pooling, topk_ratio=args.topk_ratio).to(device)
    opt = Lookahead(torch.optim.AdamW(model.parameters(), lr=args.lr,
                                      weight_decay=args.weight_decay))

    train_bs, eval_bs = BATCH_SIZES[args.dataset]
    kw = dict(num_workers=args.num_workers, pin_memory=True)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size or train_bs, shuffle=True, **kw)
    val_loader = DataLoader(val_ds, batch_size=args.eval_batch_size or eval_bs, **kw)
    test_loader = DataLoader(test_ds, batch_size=args.eval_batch_size or eval_bs, **kw)

    run_dir = os.path.join(args.out_dir, run_name(args))
    os.makedirs(run_dir, exist_ok=True)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[{args.model}] {args.dataset} | C={meta['n_classes']} D={meta['n_channels']} "
          f"T={meta['seq_len']} | {len(train_ds)}/{len(val_ds)}/{len(test_ds)} bags | "
          f"{n_params / 1e6:.2f}M params", flush=True)

    use_lstp = args.model == "stepmil" and args.lambda_lstp > 0
    best_state, best_bag, best_epoch = None, None, -1
    history = []
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        if args.model == "timemil":
            model.warmup = epoch <= args.warmup_epochs
        total, n_batches = 0.0, 0
        for batch in train_loader:
            x, y_bag = batch["x"].to(device), batch["y_bag"].to(device)
            out = model(x)
            loss = F.binary_cross_entropy_with_logits(out["bag_logits"], y_bag)
            if use_lstp:
                edge_mask = gap_to_edge_mask(batch.get("gap"))
                if edge_mask is not None:
                    edge_mask = edge_mask.to(device)
                loss = loss + args.lambda_lstp * lstp_loss(
                    out["features"], out["inst_logits"], y_bag,
                    reliability_gate=not args.no_reliability_gate,
                    affinity_gate=not args.no_affinity_gate,
                    neighbors=not args.no_neighbors, edge_mask=edge_mask)

            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            total += float(loss.detach())
            n_batches += 1

        if epoch % args.eval_every == 0 or epoch == args.epochs:
            bag = evaluate_bag(model, val_loader, device)
            history.append({"epoch": epoch, "train_loss": total / max(n_batches, 1), **bag})
            if epoch >= args.min_select_epoch and is_better(bag, best_bag):
                best_bag, best_epoch = bag, epoch
                best_state = copy.deepcopy(model.state_dict())
            print(f"  ep{epoch:>4} loss={total / max(n_batches, 1):.4f} "
                  f"val mAP={bag['bag_mAP']:.4f} f1={bag['bag_macro_f1']:.4f}"
                  + ("  *" if best_epoch == epoch else ""), flush=True)

    if best_state is not None:
        model.load_state_dict(best_state)
    test = evaluate_bag(model, test_loader, device)
    test.update(evaluate_instances(model, test_loader, device, meta["n_classes"],
                                   background=meta["background"]))

    torch.save(model.state_dict(), os.path.join(run_dir, "best.pth"))
    record = {"args": vars(args), "dataset": meta, "n_parameters": n_params,
              "train_seconds": time.time() - t0, "selected_epoch": best_epoch,
              "val": best_bag, "test": test, "history": history}
    with open(os.path.join(run_dir, "result.json"), "w") as f:
        json.dump(record, f, indent=2, default=str)

    print(f"\nselected epoch {best_epoch} | test " +
          " ".join(f"{k}={v:.4f}" for k, v in test.items()))
    print(f"saved to {run_dir}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, choices=DATASETS)
    p.add_argument("--data_root", required=True, help="dataset directory, see README")
    p.add_argument("--model", default="stepmil", choices=MODELS)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fold", type=int, default=0, choices=[0, 1, 2, 3],
                   help="OPPORTUNITY: leave-one-subject-out fold")
    p.add_argument("--scorer", type=int, default=0, choices=[0, 1, 2, 3, 4],
                   help="DOD-H: scorer who supplies the bag labels")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--out_dir", default="./runs")
    p.add_argument("--tag", default="", help="suffix appended to the run name")

    # StepMIL
    p.add_argument("--topk_ratio", type=float, default=0.125,
                   help="evidence budget k as a fraction of the bag length")
    p.add_argument("--lambda_lstp", type=float, default=0.5, help="weight of the LSTP loss")
    p.add_argument("--pooling", default="sparse", choices=POOLINGS,
                   help="bag pooling; values other than 'sparse' are the ablations of Table 2")
    p.add_argument("--no_reliability_gate", action="store_true",
                   help="ablation (Table 3): disable the source reliability gate r")
    p.add_argument("--no_affinity_gate", action="store_true",
                   help="ablation (Table 3): disable the edge affinity gate e")
    p.add_argument("--no_neighbors", action="store_true",
                   help="ablation (Table 3): supervise each timestep with its own target only")

    # optimisation, shared by all methods
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--lr", type=float, default=5e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--grad_clip", type=float, default=2.0)
    p.add_argument("--embed_dim", type=int, default=128)
    p.add_argument("--batch_size", type=int, default=None, help="defaults to Table 5")
    p.add_argument("--eval_batch_size", type=int, default=None)
    p.add_argument("--eval_every", type=int, default=5)
    p.add_argument("--min_select_epoch", type=int, default=20,
                   help="first epoch at which a checkpoint can be selected")
    p.add_argument("--warmup_epochs", type=int, default=20, help="TimeMIL warm-up")
    p.add_argument("--num_workers", type=int, default=4)
    return p.parse_args()


if __name__ == "__main__":
    main()
