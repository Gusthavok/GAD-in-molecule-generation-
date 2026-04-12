"""
Main orchestration script for GBFSGS molecular generation.
"""
import argparse
import csv
import math
import os
from datetime import datetime

from evaluator import MolecularConstraintEvaluator
from llm_interface import LLMInterface
from search import GBFSGSSearch


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GBFSGS molecular generation")
    parser.add_argument("--temp", type=float, default=0.7,
                        help="Traversal temperature (default: 0.7; lower = greedier)")
    parser.add_argument("--iterations", type=int, default=500,
                        help="Number of search iterations (default: 500)")
    args = parser.parse_args()
    # Define molecular constraints
    constraints = {
        'min_aromatic_rings': 2,
        'min_h_acceptors': 2,
        'min_h_donors': 2,
        'max_h_acceptors': 10,
        'max_h_donors': 5,
        'max_logp': 5,
        'max_molecular_weight': 400,
    }

    # Initialize components
    print("Initializing GBFSGS molecular generation system...")
    print(f"Target constraints: {constraints}")
    print(f"Traversal temperature: {args.temp}")
    print(f"Iterations: {args.iterations}")

    evaluator = MolecularConstraintEvaluator(target_constraints=constraints)
    print("✓ Molecular constraint evaluator initialized")

    llm = LLMInterface(model_name="entropy/gpt2_zinc_87m")
    print("✓ LLM interface initialized")

    search = GBFSGSSearch(llm=llm, evaluator=evaluator)
    print("✓ GBFSGS search algorithm initialized")

    # Run search
    print("\nStarting molecular generation search...")
    print("=" * 60)

    valid_smiles, final_root = search.search(
        initial_prompt="C",
        num_iterations=args.iterations,
        top_k=5,
        temperature=args.temp
    )

    # Print results
    print("=" * 60)
    print(f"\nSearch complete! Found {len(valid_smiles)} valid molecules:")
    if valid_smiles:
        for i, smiles in enumerate(sorted(valid_smiles), 1):
            print(f"  {i}. {smiles}")
    else:
        print("  No valid molecules found in this search run.")

    # Post-analysis: aligned probabilities
    print("\n--- Final Aligned Probabilities ---")
    root_c_score = final_root.c_score
    results_data = []

    if root_c_score <= 0:
        print("Search failed to find any meaningful grammatical alignment (root c_score is 0).")
    else:
        log_root_c = math.log(root_c_score)
        print(f"Converged Root Expected Grammaticality: {root_c_score:.4f}")

        for smiles in valid_smiles:
            raw_log_prob = llm.compute_sequence_log_prob(smiles)
            aligned_log_prob = raw_log_prob - log_root_c
            properties = evaluator.get_molecular_properties(smiles)

            results_data.append({
                'smiles': smiles,
                'raw_log_prob': raw_log_prob,
                'aligned_log_prob': aligned_log_prob,
                'root_c_score': root_c_score,
                **properties
            })

            print(f"SMILES: {smiles}")
            print(f"  -> Raw LLM Log-Prob:     {raw_log_prob:.4f}")
            print(f"  -> Aligned Log-Prob:     {aligned_log_prob:.4f}\n")

    # Save results to CSV
    if results_data:
        os.makedirs("results", exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_filename = os.path.join("results", f"molecular_generation_{timestamp}.csv")

        with open(csv_filename, 'w', newline='') as csvfile:
            fieldnames = [
                'smiles', 'raw_log_prob', 'aligned_log_prob', 'root_c_score',
                'aromatic_rings', 'h_acceptors', 'h_donors',
                'molecular_weight', 'logp', 'valid_molecule'
            ]
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            csvfile.write(f"# Target Constraints: {constraints}\n")
            for result in results_data:
                writer.writerow(result)

        print(f"\n✓ Results saved to: {csv_filename}")
