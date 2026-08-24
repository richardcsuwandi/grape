"""Compare GRAPE and baselines on black-box adversarial attacks.

Examples:
    python exp_attack.py --dataset mnist --n-images 5
    python exp_attack.py --dataset cifar10 --methods grape gibo random --n-images 3
    python exp_attack.py --single-image --dataset mnist --method GRAPE --image-index 0
"""
import argparse
import csv
import os
import time

import torch

from benchmark import (
    DATASETS,
    sample_correctly_classified,
    load_model,
    AttackObjective,
    DomainRescaler,
)
from utils import (
    get_device,
    LocalBOAttack,
    OPTIMIZERS,
    build_attack_optimizer,
    ATTACK_OPTIMIZER_CONFIGS,
)


def build_local_bo_optimizer(name, n_init):
    """Build a LocalBOAttack wrapper from the shared OPTIMIZERS registry."""
    spec = OPTIMIZERS[name]
    params = dict(spec["params"])
    batch_size = params.pop("batch_size", 1)
    return LocalBOAttack(
        spec["class"],
        name,
        n_init=n_init,
        batch_size=batch_size,
        **params,
    )


def print_summary(rows, methods, query_budget):
    import numpy as np

    print("\n=== Summary (# queries for successful attack) ===")
    print(f"{'Method':<12}{'# Queries (mean +/- std)':<30}{'Success rate':<15}")
    for method in methods:
        m_rows = [r for r in rows if r["method"] == method]
        successes = [r for r in m_rows if r["success"]]
        succ_rate = len(successes) / len(m_rows) if m_rows else 0.0
        if successes:
            queries = np.array([r["queries_used"] for r in successes])
            summary = f"{queries.mean():.0f} +/- {queries.std():.0f}"
        else:
            summary = "n/a (no successes)"
        print(f"{method:<12}{summary:<30}{succ_rate * 100:.0f}%")


def run_sweep(args):
    ds_cfg = DATASETS[args.dataset]
    query_budget = args.query_budget or ds_cfg.query_budget
    eps = args.eps or ds_cfg.eps
    methods = args.methods or list(OPTIMIZERS)
    out_path = args.out or f"results/{args.dataset}_attack.csv"
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    model = load_model(args.dataset, ds_cfg.checkpoint, device=args.device)
    samples = sample_correctly_classified(
        args.dataset, model, device=args.device,
        n_samples=args.n_images, seed=args.seed,
    )
    print(
        f"attacking {len(samples)} correctly-classified {args.dataset} images, "
        f"eps={eps}, budget={query_budget}, methods={methods}"
    )

    rows = []
    for method in methods:
        for run_idx, (img_idx, image, label) in enumerate(samples):
            seed = args.seed + run_idx
            torch.manual_seed(seed)
            objective = AttackObjective(model, image, label, eps, device=args.device)
            rescaler = DomainRescaler(eps, objective.d)
            optimizer = build_local_bo_optimizer(method, args.n_init)

            print(
                f"\n[{method}] starting image #{img_idx} "
                f"({run_idx + 1}/{len(samples)})",
                flush=True,
            )
            t0 = time.time()
            result = optimizer.run(objective, rescaler, query_budget, seed=seed)
            elapsed = time.time() - t0

            print(
                f"[{method}] image #{img_idx}  success={result.success}  "
                f"queries={result.queries_used}/{query_budget}  "
                f"({elapsed:.1f}s)"
            )
            rows.append({
                "dataset": args.dataset,
                "method": method,
                "image_index": img_idx,
                "success": result.success,
                "queries_used": result.queries_used,
                "query_budget": query_budget,
                "best_loss": result.best_loss,
            })

    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote per-run results to {out_path}")
    print_summary(rows, methods, query_budget)


def run_single_image(args):
    ds_cfg = DATASETS[args.dataset]
    query_budget = args.query_budget or ds_cfg.query_budget
    eps = args.eps or ds_cfg.eps
    method = args.method

    torch.manual_seed(args.seed)
    model = load_model(args.dataset, ds_cfg.checkpoint, device=args.device)
    samples = sample_correctly_classified(
        args.dataset, model, device=args.device,
        n_samples=args.image_index + 1, seed=args.seed,
    )
    idx, image, label = samples[args.image_index]
    print(
        f"attacking {args.dataset} test image #{idx} (true label={label}), "
        f"eps={eps}, budget={query_budget}, method={method}"
    )

    objective = AttackObjective(model, image, label, eps, device=args.device)
    rescaler = DomainRescaler(eps, objective.d)

    # Prefer attack-native factory when available; else local BO registry.
    if method in ATTACK_OPTIMIZER_CONFIGS:
        optimizer = build_attack_optimizer(method)
    elif method.lower() in OPTIMIZERS:
        optimizer = build_local_bo_optimizer(method.lower(), args.n_init)
    else:
        raise ValueError(
            f"unknown method '{method}'. "
            f"local BO: {list(OPTIMIZERS)}; attack: {list(ATTACK_OPTIMIZER_CONFIGS)}"
        )

    result = optimizer.run(objective, rescaler, query_budget, seed=args.seed)
    print(
        f"method={result.method}  success={result.success}  "
        f"queries_used={result.queries_used}/{result.query_budget}  "
        f"best_loss={result.best_loss:.4f}"
    )


def main():
    p = argparse.ArgumentParser(description="Black-box adversarial attack experiments")
    p.add_argument("--dataset", choices=["mnist", "cifar10"], default="mnist")
    p.add_argument(
        "--methods", nargs="+", choices=list(OPTIMIZERS), default=None,
        help="subset of local BO methods for the sweep (default: all)",
    )
    p.add_argument("--n-images", type=int, default=5)
    p.add_argument("--n-init", type=int, default=10)
    p.add_argument("--query-budget", type=int, default=None)
    p.add_argument("--eps", type=float, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default=get_device())
    p.add_argument(
        "--out", type=str, default=None,
        help="CSV path for per-run results (default: results/<dataset>_attack.csv)",
    )
    # Single-image mode (formerly run_attack.py)
    p.add_argument(
        "--single-image", action="store_true",
        help="run one optimizer on one image (debug mode)",
    )
    p.add_argument(
        "--method", type=str, default="GRAPE",
        help="method name for --single-image (local BO or ZO attack baseline)",
    )
    p.add_argument("--image-index", type=int, default=0)
    args = p.parse_args()

    if args.single_image:
        run_single_image(args)
    else:
        run_sweep(args)


if __name__ == "__main__":
    main()
