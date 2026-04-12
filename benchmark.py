"""
Benchmark script for GBFSGS molecular generation.

Runs the search for a fixed set of constraints and a fixed number of iterations
across a range of temperatures and saves one CSV per temperature under:

    results/benchmark-<timestamp>/molecular_generation_temperature_<T>.csv

Usage:
    python benchmark.py [--iterations N] [--temps T1 T2 ...]

Examples:
    python benchmark.py
    python benchmark.py --iterations 500 --temps 0.1 0.5 1.0 2.0
"""
import argparse
import csv
import math
import os
from datetime import datetime

from evaluator import MolecularConstraintEvaluator
from llm_interface import LLMInterface
from search import GBFSGSSearch


# ---------------------------------------------------------------------------
# Fixed benchmark configuration
# ---------------------------------------------------------------------------
CONSTRAINTS = {
    'min_aromatic_rings': 2,
    'min_h_acceptors': 2,
    'min_h_donors': 2,
    'max_h_acceptors': 10,
    'max_h_donors': 5,
    'max_logp': 5,
    'max_molecular_weight': 400,
}
DEFAULT_TEMPERATURES = [0.1, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0]
DEFAULT_ITERATIONS = 500
CSV_FIELDNAMES = [
    'smiles', 'raw_log_prob', 'aligned_log_prob', 'root_c_score',
    'aromatic_rings', 'h_acceptors', 'h_donors',
    'molecular_weight', 'logp', 'valid_molecule',
]


def run_one(search, llm, evaluator, temperature, iterations, out_dir):
    """Run a single search and save results to a CSV."""
    print(f"\n{'=' * 60}")
    print(f"  Temperature: {temperature}  |  Iterations: {iterations}")
    print(f"{'=' * 60}")

    valid_smiles, root = search.search(
        initial_prompt="C",
        num_iterations=iterations,
        top_k=5,
        temperature=temperature,
    )

    print(f"  → Found {len(valid_smiles)} valid molecule(s)")

    # Post-analysis
    results = []
    root_c_score = root.c_score
    log_root_c = math.log(root_c_score) if root_c_score > 0 else None

    for smiles in valid_smiles:
        raw_lp = llm.compute_sequence_log_prob(smiles)
        aligned_lp = (raw_lp - log_root_c) if log_root_c is not None else float('nan')
        properties = evaluator.get_molecular_properties(smiles)
        results.append({
            'smiles': smiles,
            'raw_log_prob': raw_lp,
            'aligned_log_prob': aligned_lp,
            'root_c_score': root_c_score,
            **properties,
        })

    # Save CSV
    temp_tag = f"{temperature:.4f}".rstrip('0').rstrip('.')
    csv_path = os.path.join(out_dir, f"molecular_generation_temperature_{temp_tag}.csv")
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
        writer.writeheader()
        f.write(f"# Constraints: {CONSTRAINTS}\n")
        f.write(f"# Temperature: {temperature}  Iterations: {iterations}\n")
        for row in results:
            writer.writerow(row)

    print(f"  → Saved: {csv_path}")
    return len(valid_smiles)


def main():
    parser = argparse.ArgumentParser(description="GBFSGS benchmark across temperatures")
    parser.add_argument("--iterations", type=int, default=DEFAULT_ITERATIONS,
                        help=f"Iterations per run (default: {DEFAULT_ITERATIONS})")
    parser.add_argument("--temps", type=float, nargs='+', default=DEFAULT_TEMPERATURES,
                        help="List of temperatures to benchmark")
    args = parser.parse_args()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = f"results/benchmark-{timestamp}"
    os.makedirs(out_dir)
    print(f"Output directory: {out_dir}")
    print(f"Constraints: {CONSTRAINTS}")
    print(f"Temperatures: {args.temps}")
    print(f"Iterations per run: {args.iterations}")

    # Initialise once, reuse across all runs
    evaluator = MolecularConstraintEvaluator(target_constraints=CONSTRAINTS)
    llm = LLMInterface(model_name="entropy/gpt2_zinc_87m")
    search = GBFSGSSearch(llm=llm, evaluator=evaluator)
    print("✓ Components initialised")

    summary = []
    for temp in args.temps:
        n = run_one(search, llm, evaluator, temp, args.iterations, out_dir)
        summary.append((temp, n))

    # Print summary table
    print(f"\n{'=' * 40}")
    print(f"{'Temperature':>12}  {'Valid molecules':>15}")
    print(f"{'-' * 40}")
    for temp, n in summary:
        print(f"{temp:>12.4g}  {n:>15}")
    print(f"{'=' * 40}")
    print(f"\nAll results saved in: {out_dir}/")


if __name__ == '__main__':
    main()
