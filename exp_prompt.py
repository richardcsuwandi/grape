"""Run GRAPE vs. baselines on BOLT prompt-optimization (PO) tasks.

Examples:
    python exp_prompt.py --quick
    python exp_prompt.py --dry-run
    python exp_prompt.py --n-trials 10 --n-iterations 100
    python exp_prompt.py --dims 128 256 --exclude vbo minucb
"""
import argparse
import csv
import json
import os
import time
from datetime import datetime

import numpy as np
import torch

from benchmark import build_bolt_task
from utils import OPTIMIZERS, calculate_statistics

PO_DIMS = [128, 256, 512, 768]
RESULTS_DIR = "results/prompt_opt"


def run_trial(objective, bounds, optimal_value, opt_class, opt_params,
              n_iterations, n_init, trial_seed, device):
    """Run a single (task, optimizer) trial with a freshly-seeded RNG."""
    torch.manual_seed(trial_seed)
    np.random.seed(trial_seed)

    optimizer = opt_class(
        objective=objective,
        bounds=bounds,
        n_init=n_init,
        random_state=trial_seed,
        device=device,
        optimal_value=optimal_value,
        **opt_params,
    )

    t0 = time.time()
    try:
        _, best_value, gap_values, regret_values = optimizer.optimize(n_iterations)
        if torch.is_tensor(best_value):
            best_value = best_value.item()
        failed = False
    except Exception as e:
        print(f"    [warn] trial failed: {e}")
        best_value, gap_values, regret_values = float("nan"), [], []
        failed = True
    elapsed = time.time() - t0

    regret_values = [r.item() if torch.is_tensor(r) else r for r in regret_values]
    gap_values = [g.item() if torch.is_tensor(g) else g for g in gap_values]

    return {
        "best_value": best_value,
        "final_regret": regret_values[-1] if regret_values else float("nan"),
        "gap_values": gap_values,
        "regret_values": regret_values,
        "elapsed": elapsed,
        "failed": failed,
    }


def run_task(task_name, optimizer_names, n_trials, n_iterations, n_init, base_seed, device):
    objective, bounds, optimal_value, dim = build_bolt_task(task_name, device=device)
    print(f"\n{'=' * 70}\nBOLT task: {task_name}  (dim={dim}, optimal_value={optimal_value})\n{'=' * 70}")

    task_results = {}
    for opt_name in optimizer_names:
        opt_class = OPTIMIZERS[opt_name]["class"]
        opt_params = OPTIMIZERS[opt_name]["params"]
        print(f"\n--- optimizer: {opt_name} ---")

        trials = []
        for trial in range(n_trials):
            trial_seed = base_seed + trial
            trial_result = run_trial(
                objective, bounds, optimal_value, opt_class, opt_params,
                n_iterations, n_init, trial_seed, device,
            )
            trials.append(trial_result)
            print(
                f"  trial {trial + 1}/{n_trials}: best={trial_result['best_value']:.4f}  "
                f"regret={trial_result['final_regret']:.4f}  ({trial_result['elapsed']:.1f}s)"
            )

        values = np.array([t["best_value"] for t in trials])
        regrets = np.array([t["final_regret"] for t in trials])
        times = np.array([t["elapsed"] for t in trials])
        value_mean, value_std = calculate_statistics(values)
        regret_mean, regret_std = calculate_statistics(regrets)

        task_results[opt_name] = {
            "trials": trials,
            "value_mean": value_mean, "value_std": value_std,
            "regret_mean": regret_mean, "regret_std": regret_std,
            "time_mean": float(times.mean()) if len(times) else float("nan"),
        }
        print(
            f"  => {opt_name}: value={value_mean:.4f}+/-{value_std:.4f}  "
            f"regret={regret_mean:.4f}+/-{regret_std:.4f}  "
            f"time/trial={task_results[opt_name]['time_mean']:.1f}s"
        )

    return task_results, dim, optimal_value


def dry_run(task_names, optimizer_names, n_iterations, n_trials, n_init, base_seed, device,
            probe_iterations=5):
    print(
        f"--- dry run: {probe_iterations} iterations/trial, extrapolating to "
        f"{n_iterations} iterations x {n_trials} trials ---\n"
    )
    total_est = 0.0
    rows = []
    for task_name in task_names:
        objective, bounds, optimal_value, dim = build_bolt_task(task_name, device=device)
        for opt_name in optimizer_names:
            opt_class = OPTIMIZERS[opt_name]["class"]
            opt_params = OPTIMIZERS[opt_name]["params"]
            probe = run_trial(
                objective, bounds, optimal_value, opt_class, opt_params,
                probe_iterations, n_init, base_seed, device,
            )
            per_iter = probe["elapsed"] / max(probe_iterations, 1)
            est_trial = probe["elapsed"] + per_iter * max(n_iterations - probe_iterations, 0)
            est_total = est_trial * n_trials
            total_est += est_total
            rows.append((task_name, dim, opt_name, probe["elapsed"], est_trial, est_total))
            print(
                f"  {task_name:<8} dim={dim:<4} {opt_name:<8} "
                f"probe={probe['elapsed']:6.1f}s  est/trial={est_trial:7.1f}s  "
                f"est total={est_total:8.1f}s"
            )

    print(
        f"\nestimated total wall time for the full sweep: {total_est / 60:.1f} min "
        f"({total_est / 3600:.2f} hr)"
    )
    return rows


def save_results(all_results, args):
    os.makedirs(args.out_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    json_payload = {
        "timestamp": timestamp,
        "config": {
            "n_trials": args.n_trials, "n_iterations": args.n_iterations,
            "n_init": args.n_init, "seed": args.seed,
            "optimizers": args.optimizers,
            "optimizer_params": {n: OPTIMIZERS[n]["params"] for n in args.optimizers},
        },
        "tasks": {},
    }

    csv_rows = []
    for task_name, (task_results, dim, optimal_value) in all_results.items():
        json_payload["tasks"][task_name] = {
            "dim": dim, "optimal_value": optimal_value,
            "results": task_results,
        }
        for opt_name, r in task_results.items():
            csv_rows.append({
                "task": task_name, "dim": dim, "optimizer": opt_name,
                "n_trials": args.n_trials, "n_iterations": args.n_iterations,
                "n_init": args.n_init,
                "value_mean": r["value_mean"], "value_std": r["value_std"],
                "regret_mean": r["regret_mean"], "regret_std": r["regret_std"],
                "time_per_trial_s": r["time_mean"],
            })

    json_path = os.path.join(args.out_dir, f"prompt_opt_{timestamp}.json")
    with open(json_path, "w") as f:
        json.dump(
            json_payload, f, indent=2,
            default=lambda x: x.item() if isinstance(x, np.generic) else x,
        )
    print(f"\nwrote detailed results to {json_path}")

    csv_path = os.path.join(args.out_dir, f"prompt_opt_{timestamp}_summary.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_rows[0].keys())
        writer.writeheader()
        writer.writerows(csv_rows)
    print(f"wrote summary table to {csv_path}")
    return csv_rows


def print_summary_table(csv_rows):
    print(f"\n{'=' * 90}\nsummary: final value and simple regret (mean +/- std), by task x optimizer\n{'=' * 90}")
    print(f"{'Task':<8}{'Optimizer':<12}{'Value':<20}{'Regret':<20}{'Time/trial':<12}")
    for row in csv_rows:
        value_str = f"{row['value_mean']:.4f}+/-{row['value_std']:.4f}"
        regret_str = f"{row['regret_mean']:.4f}+/-{row['regret_std']:.4f}"
        print(
            f"{row['task']:<8}{row['optimizer']:<12}{value_str:<20}{regret_str:<20}"
            f"{row['time_per_trial_s']:.1f}s"
        )


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark GRAPE and baselines on BOLT prompt-optimization tasks"
    )
    parser.add_argument(
        "--dims", type=int, nargs="+", default=PO_DIMS, choices=PO_DIMS,
        help="which PO embedding dims to run (default: all of po128/256/512/768)",
    )
    parser.add_argument(
        "--optimizers", nargs="+", default=None,
        help=f"optimizers to run (default: all). choices: {list(OPTIMIZERS.keys())}",
    )
    parser.add_argument(
        "--exclude", nargs="+", default=[],
        help="optimizers to drop from the default/--optimizers list",
    )
    parser.add_argument("--n-trials", type=int, default=5)
    parser.add_argument("--n-iterations", type=int, default=100)
    parser.add_argument("--n-init", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--quick", action="store_true",
        help="fast sanity-check config (n_trials=2, n_iterations=20, n_init=3)",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="estimate wall-clock time only; do not run full-length trials",
    )
    parser.add_argument("--out-dir", type=str, default=RESULTS_DIR)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    if args.quick:
        args.n_trials, args.n_iterations, args.n_init = 2, 20, 3

    optimizer_names = args.optimizers if args.optimizers else list(OPTIMIZERS.keys())
    for name in optimizer_names:
        if name not in OPTIMIZERS:
            raise ValueError(f"unknown optimizer '{name}'. available: {list(OPTIMIZERS.keys())}")
    optimizer_names = [n for n in optimizer_names if n not in args.exclude]
    if not optimizer_names:
        raise ValueError("no optimizers left to run after applying --exclude")
    args.optimizers = optimizer_names

    task_names = [f"po{d}" for d in args.dims]

    device = torch.device(args.device) if args.device else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"device: {device}")
    print(f"tasks: {task_names}")
    print(f"optimizers: {optimizer_names}")
    print(f"budget: n_init={args.n_init}, n_iterations={args.n_iterations}, n_trials={args.n_trials}")

    if args.dry_run:
        dry_run(
            task_names, optimizer_names, args.n_iterations, args.n_trials,
            args.n_init, args.seed, device,
        )
        return

    all_results = {}
    for task_name in task_names:
        task_results, dim, optimal_value = run_task(
            task_name, optimizer_names, args.n_trials, args.n_iterations,
            args.n_init, args.seed, device,
        )
        all_results[task_name] = (task_results, dim, optimal_value)

    csv_rows = save_results(all_results, args)
    print_summary_table(csv_rows)


if __name__ == "__main__":
    main()
