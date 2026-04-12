# Temperature-Scaled GBFSGS for Constrained Molecular Generation
### Temperature boosts search in highly gramarly constrained problems. 

This repository implements a modified **Greedy Best First Search with Greedy Sampling (GBFSGS)** algorithm for constrained de novo molecular generation.

By wrapping a language model trained on chemical structures (`entropy/gpt2_zinc_87m`) in a dynamically updated search tree, the pipeline forces the model to generate valid SMILES strings that satisfy strict user-defined constraints (e.g., number of aromatic rings, hydrogen-bond donors/acceptors, LogP, molecular weight).

This is a toy environment to explore the impact of temperature in the GBFSGS algorithm, a sort of Temperature Based Search with Greedy Sampling. 

## The Core Concept: Stochastic Traversal for Rapid Discovery

GBFSGS approximates the true Grammar-Aligned Decoding (GAD) distribution by progressively updating an "expected future grammaticality" score (the $c$-score) at each tree node via fast, deterministic greedy rollouts.

**The Innovation — Temperature-Scaled Traversal:**
Pure GBFSGS uses strict `argmax` selection to traverse the tree and find the next leave that will the source of the next rollout. This procedure can trap the search in local maxima, with a too high number of branches to explore. To tackle this issue, this repository injects a temperature parameter $\tau$ at every routing junction:

$$w_i = \bigl(P^\theta_i \cdot \tilde{c}_i\bigr)^{1/\tau}$$

- $\tau \to 0$: pure argmax (greedy / maximum exploitation)
- $\tau = 1$: sampling proportional to the joint score
- $\tau > 1$: increased exploration of lower-ranked branches

*Note: When $\tau < 10^{-3}$ the implementation falls back to a direct argmax to avoid numerical overflow.*

**The Result:** When addind some temperature, the pipeline rapidly discovers a diverse set of valid molecular candidates while retaining the $O(k)$ memory efficiency of the original greedy rollouts.

## Repository Structure

| File | Purpose |
|---|---|
| `single_run.py` | Single-run entry point: CLI args, search, post-analysis CSV, diversity metrics |
| `benchmark.py` | Multi-temperature sweep: runs the search for each $\tau$, saves per-temperature CSVs under `results/benchmark-<timestamp>/`, prints a summary table |
| `search.py` | Temperature-scaled GBFSGS loop (leaf selection, expansion, rollout, backpropagation) |
| `gbfsgs_tree.py` | `GBFSGSNode` data structure and $c$-score update logic |
| `llm_interface.py` | Hugging Face wrapper for `entropy/gpt2_zinc_87m`: top-$k$ next-token probabilities, greedy rollout, sequence log-probabilities |
| `evaluator.py` | RDKit-based hard-constraint evaluator and molecular property extraction |
| `metrics.py` | Pairwise diversity metrics: Tanimoto similarity and $D_\text{LCA}$ distance (with random sampling for large sets) |
| `generate_tree_graph.py` | Renders a compressed SMILES-prefix tree from a result CSV using Graphviz |
| `results/` | Output directory for CSV files |
| `graphs/` | Output directory for tree visualisations |

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/Gusthavok/GAD-in-molecule-generation.git
   cd GAD-in-molecule-generation
   ```

2. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. Install system Graphviz (required to generate the graphs plot, in the file `generate_tree_graph.py`):
   ```bash
   sudo apt-get update && sudo apt-get install -y graphviz
   ```

4. Install Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```
   *(Ensure your PyTorch installation matches your CUDA version if running on GPU.)*

## Usage

### Single run

```bash
python single_run.py --temp 0.6 --iterations 1000
```

| Argument | Type | Default | Description |
|---|---|---|---|
| `--temp` | float | `0.7` | Traversal temperature $\tau$. `0` = pure argmax, higher = more exploration. |
| `--iterations` | int | `500` | Number of GBFSGS iterations. |

Output is written to `results/molecular_generation_<timestamp>.csv` containing valid SMILES, raw and aligned LLM log-probabilities, and molecular descriptors. Diversity metrics are printed to stdout and appended as `#`-comment lines at the end of the CSV.

### Multi-temperature benchmark

```bash
python benchmark.py --iterations 300 --temps 0.0 0.3 0.6 1.0
```

| Argument | Type | Default | Description |
|---|---|---|---|
| `--iterations` | int | `500` | Iterations per temperature. |
| `--temps` | float list | `0.1 0.3 0.5 0.7 1.0 1.5 2.0` | Space-separated list of temperatures to sweep. |

Results are saved under `results/benchmark-<timestamp>/`, one CSV per temperature. After all runs, a summary table is printed:

```
================================================================================
  Temp   Valid  Tanimoto mean±std (low=diverse)   D_LCA mean±std (high=diverse)
--------------------------------------------------------------------------------
     0      20                     0.532±0.090                   22.574±10.118
   0.3      38                     0.437±0.144                   39.882±17.772
   0.6      30                     0.426±0.152                   40.800±18.412
     1      14                     0.436±0.206                   49.407±22.454
================================================================================
```

### Tree visualisation

```bash
python generate_tree_graph.py results/molecular_generation_<timestamp>.csv graphs/tree.png
```

Prefix nodes are rendered as small grey boxes labelled with the SMILES delta; leaf nodes (valid molecules) are shown in green with the full SMILES string.

## Diversity Metrics

`metrics.py` provides two pairwise diversity metrics computed over the set of valid SMILES:

**Tanimoto similarity** (lower = more diverse)
Mean pairwise Tanimoto similarity over Morgan fingerprints (radius 2, 2048 bits). A value near 0 means the molecules are structurally dissimilar; near 1 means near-duplicate scaffolds.

This metric measure the diversity in terms of molecules. It is then a diversity metric specific to Molecular Generation. 

**$D_\text{LCA}$ distance** (higher = more diverse)
Character-level trie distance via the longest common prefix:

$$D_\text{LCA}(A, B) = |A| + |B| - 2 \cdot |\text{LCP}(A, B)|$$

A larger value means the SMILES strings diverge early in the trie, indicating broader structural coverage.

This metric measure the diversity Token wise. Therefore, it is a diversity analysis from a LLM generation point of vue. 


Both metrics use random pair sampling (default cap: 5 000 pairs, seed 42) when the full $\binom{n}{2}$ would exceed the cap, and clearly label such estimates. When fewer than 2 molecules are found, worst-case values are reported (Tanimoto = 1.0, $D_\text{LCA}$ = 0.0).

## Orifinal Paper

**GBFSGS:** Killian Susini, Tristan Cazenave (2026). *Improving Grammar Constraints Generation Alignment by Sampling Highly Probable Playouts.*
