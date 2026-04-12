# Temperature-Scaled GBFSGS for Constrained Molecular Generation

This repository implements a modified **Greedy Best First Search with Greedy Sampling (GBFSGS)** algorithm to tackle constrained de novo molecular generation. 

By wrapping a language model trained on chemical structures (`entropy/gpt2_zinc_87m`) in a dynamically updated search tree, this pipeline actively forces the model to generate valid SMILES strings that adhere to strict user-defined heuristic constraints (e.g., specific numbers of aromatic rings, hydrogen bond acceptors, RDKit graph validity).

## The Core Concept: Stochastic Traversal for Rapid Discovery

The foundational algorithm, GBFSGS, is designed to align a Large Language Model's output with strict structural constraints by progressively building an approximation of the true Grammar-Aligned Decoding (GAD) distribution. It does this by updating the "expected future grammaticality" (the $c$-score) of nodes via fast, deterministic greedy rollouts.

**The Innovation:**
Pure GBFSGS relies on a strict `argmax` selection to traverse the search tree. In complex, jagged probability landscapes like chemical space, this can cause the algorithm to get stuck exhaustively exploring the slightly-more-probable sub-branches of a local maximum (a "dead end") before it is allowed to backtrack.

To overcome this "exploration vs. exploitation" bottleneck, this repository introduces **temperature-scaled stochastic traversal** during the leaf selection phase. 

* **Exploitation:** The search remains heavily guided by the LLM's learned chemical priors ($P^\theta$) and the backpropagated success/failure constraints ($\tilde{c}$).
* **Exploration:** By injecting a temperature parameter ($\tau$) at every routing junction down the tree, the algorithm occasionally bypasses rigid local maxima to explore secondary, highly-ranked branches. 
* **The Result:** The pipeline rapidly discovers a massive, diverse volume of valid molecular candidates that satisfy hard semantic constraints without losing the $O(k)$ memory efficiency of the original greedy rollouts.

## Repository Structure

The codebase is modular and split into model I/O, constraint evaluation, and search orchestration:

* `main.py`: Entry point. Parses CLI arguments (`--temp`, `--iterations`), defines constraints, runs search, and writes post-analysis CSV files into `results/`.
* `search.py`: Core Temperature-Scaled GBFSGS loop (leaf selection, expansion, greedy rollout, evaluation, backpropagation).
* `gbfsgs_tree.py`: Tree node data structure (`GBFSGSNode`) and c-score update logic.
* `llm_interface.py`: Hugging Face model wrapper (`entropy/gpt2_zinc_87m`) for top-k next-token probabilities, greedy rollout, and sequence log-probabilities.
* `evaluator.py`: RDKit-based hard-constraint evaluator and molecular property extraction.
* `generate_tree_graph.py`: Builds a compressed SMILES-prefix tree from a result CSV and renders it as an image using Graphviz.
* `graphs/`: Output directory for generated tree visualizations.
* `results/`: Output directory for CSV files produced by generation runs.

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/Gusthavok/GAD-in-molecule-generation.git
   cd GAD-in-molecule-generation
   ```

2. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use: venv\Scripts\activate
   ```

3. Install system Graphviz (required by `generate_tree_graph.py`):
   ```bash
   sudo apt-get update && sudo apt-get install -y graphviz
   ```

4. Install Python dependencies from `requirements.txt`:
   ```bash
   pip install -r requirements.txt
   ```
   *(Note: Ensure your PyTorch installation matches your CUDA version if you intend to run the LLM on a GPU.)*

## Usage

### 1. Define Constraints
In `main.py`, you can define your target chemical profile using the `MolecularConstraintEvaluator`. For example:
```python
constraints = {
    'min_aromatic_rings': 2,
   'min_h_acceptors': 2,
   'min_h_donors': 2,
   'max_h_acceptors': 10,
   'max_h_donors': 5,
   'max_logp': 5,
   'max_molecular_weight': 400,
}
```

### 2. Run the Search
Execute the main orchestration script to begin building the tree and discovering molecules. 

```bash
python main.py --temp 0.6 --iterations 1000
```

Argument reference:

* `--temp` (float, default: `0.7`): traversal temperature. Lower values are greedier (more exploitation), higher values increase exploration.
* `--iterations` (int, default: `500`): number of GBFSGS iterations.

### 3. Post-Analysis
Once the run is complete, `main.py` writes a CSV in `results/` containing:

* valid SMILES
* raw LLM log-probability
* aligned log-probability
* molecular descriptors used in filtering

You can then render a tree graph from a results CSV:

```bash
python generate_tree_graph.py results/molecular_generation_YYYYMMDD_HHMMSS.csv graphs/tree.png
```

Use one of your real CSV files from `results/` (for example `results/molecular_generation_20260412_194050.csv`).

## References

1. **GBFSGS:** Killian Susini, Tristan Cazenave (2026). *Improving Grammar Constraints Generation Alignment by Sampling Highly Probable Playouts.*
2. **GAD:** Park, K.; Wang, J.; Berg-Kirkpatrick, T.; Polikarpova, N.; and D’ Antoni, L. (2024). *Grammar-Aligned Decoding.*