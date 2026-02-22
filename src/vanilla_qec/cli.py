from __future__ import annotations

import argparse
import json

from .experiments import run_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description="vanilla-QEC: QUBO+QAOA repetition-code decoding benchmark")
    parser.add_argument("--n", type=int, default=5, help="Repetition code length (odd integer >=3)")
    parser.add_argument("--shots", type=int, default=200, help="Monte Carlo trials per p")
    parser.add_argument("--lam", type=float, default=5.0, help="Syndrome penalty strength")
    parser.add_argument("--reps", type=int, default=1, help="QAOA depth (p parameter)")
    parser.add_argument("--maxiter", type=int, default=30, help="COBYLA max iterations")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--p-values",
        type=float,
        nargs="+",
        default=[0.01, 0.03, 0.05, 0.07, 0.10],
        help="List of physical error rates",
    )
    parser.add_argument("--no-exact", action="store_true", help="Disable exact baseline")

    args = parser.parse_args()

    res = run_experiment(
        n=args.n,
        p_values=args.p_values,
        shots=args.shots,
        lam=args.lam,
        reps=args.reps,
        maxiter=args.maxiter,
        seed=args.seed,
        use_exact=not args.no_exact,
    )

    for row in res:
        print(json.dumps(row))


if __name__ == "__main__":
    main()
