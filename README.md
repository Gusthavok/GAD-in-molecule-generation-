# Temperature-Scaled GBFSGS for Constrained Molecular Generation
**Temperature boosts search in highly grammatically constrained problems.**

*This README first presents the motivation and main results, then describes the code structure, and finally explains how to set up the repository for further experiments.*


This repository implements a modified **Greedy Best First Search with Greedy Sampling** (GBFSGS, from the paper *Improving Grammar Constraints Generation Alignment by Sampling Highly Probable Playouts*) algorithm for constrained de novo molecular generation.

By wrapping a language model trained on chemical structures (`entropy/gpt2_zinc_87m`) in a dynamically updated search tree, the pipeline forces the model to generate valid SMILES strings that satisfy strict user-defined constraints (e.g., number of aromatic rings, hydrogen-bond donors/acceptors, LogP, molecular weight).

This is a toy environment to explore the impact of temperature in the GBFSGS algorithm, a sort of Temperature Based Search with Greedy Sampling. 

## The Core Concept: Stochastic Traversal for Rapid Discovery

GBFSGS approximates the true Grammar-Aligned Decoding (GAD) distribution by progressively updating an "expected future grammaticality" score (the $c$-score) at each tree node via fast, deterministic greedy rollouts.

**The Innovation — Temperature-Scaled Traversal:**
Pure GBFSGS uses strict `argmax` selection to traverse the tree and find the next leaf that will be the source of the next rollout. This procedure can trap the search in local maxima, with a too high number of branches to explore. To tackle this issue, this repository injects a temperature parameter $\tau$ at every routing junction:

$$w_i = \bigl(P^\theta_i \cdot \tilde{c}_i\bigr)^{1/\tau}$$

- $\tau \to 0$: pure argmax (greedy / maximum exploitation)
- $\tau = 1$: sampling proportional to the joint score
- $\tau > 1$: increased exploration of lower-ranked branches

*Note: When $\tau < 10^{-3}$ the implementation falls back to a direct argmax to avoid numerical overflow.*

**The Result:** When adding some temperature, the pipeline rapidly discovers a diverse set of valid molecular candidates while retaining the $O(k)$ memory efficiency of the original greedy rollouts.

## Diversity Metrics

Two metrics are considered to analyse the diversity over the set of valid SMILES:

**Tanimoto similarity** (lower = more diverse)
Mean pairwise Tanimoto similarity over Morgan fingerprints (radius 2, 2048 bits). A value near 0 means the molecules are structurally dissimilar; near 1 means near-duplicate scaffolds.

This metric measures the diversity in terms of molecules. It is then a diversity metric specific to Molecular Generation. 

**$D_\text{LCA}$ distance** (higher = more diverse)
Character-level trie distance via the longest common prefix:

$$D_\text{LCA}(A, B) = |A| + |B| - 2 \cdot |\text{LCP}(A, B)|$$

A larger value means the SMILES strings diverge early in the trie, indicating broader structural coverage.

This metric measures the diversity token-wise. Therefore, it is a diversity analysis from an LLM generation point of view. 


Both metrics use random pair sampling (default cap: 5 000 pairs, seed 42) when the full $\binom{n}{2}$ would exceed the cap, and clearly label such estimates. When fewer than 2 molecules are found, worst-case values are reported (Tanimoto = 1.0, $D_\text{LCA}$ = 0.0).

## Results

All experiments use the default configuration (`config.py`) and the temperature sweep `[0.0, 0.3, 0.6, 1.0, 1.5, 2.0]`. **Valid** counts the molecules that satisfy all hard constraints defined in `config.py`.

### Experiment 1 — 400 iterations (`results/experiment-1/`)

```
================================================================================
  Temp   Valid  Tanimoto mean±std (low=diverse)   D_LCA mean±std (high=diverse)
--------------------------------------------------------------------------------
     0      20                     0.532±0.090                   22.574±10.118
   0.3      66                     0.439±0.125                   38.897±15.407
   0.6      54                     0.421±0.144                   39.844±18.567
     1      33                     0.404±0.161                   45.098±17.115
   1.5      17                     0.387±0.212                   57.000±17.766
     2      11                     0.344±0.242                   74.727±17.394
================================================================================
```

### Experiment 2 — 800 iterations (`results/experiment-2/`)

```
================================================================================
  Temp   Valid  Tanimoto mean±std (low=diverse)   D_LCA mean±std (high=diverse)
--------------------------------------------------------------------------------
     0      20                     0.532±0.090                   22.574±10.118
   0.3     137                     0.437±0.117                   36.629±14.805
   0.6     161                     0.417±0.121                   39.219±14.909
     1     124                     0.398±0.117                   41.170±14.729
   1.5      82                     0.366±0.132                   45.038±16.950
     2      34                     0.322±0.176                   56.927±20.681
================================================================================
```

### Key observations

**Diversity vs. temperature:** Both metrics improve monotonically with temperature. Higher $\tau$ pushes the search toward less probable but structurally distinct branches, reducing Tanimoto similarity and increasing $D_\text{LCA}$.

**Valid molecules vs. temperature — a sweet spot:** The count of valid molecules is not monotone. Mid-range temperatures (~0.3–0.6) consistently yield the most discoveries:
- *Too low ($\tau \approx 0$)*: the search gets trapped near the argmax path. Unexplored leaves always carry an optimistic $c$-score of 1, so the algorithm must exhaust all dead-end branches before backtracking. The problem is compounded by the extremely low base rate of grammatically valid SMILES (estimated ~$10^{-4}$): it takes a very long time to demote bad branches.
- *Too high ($\tau > 1.2$)*: sampling is nearly uniform, so the search wastes iterations on highly improbable token sequences that virtually never produce valid molecules.

**Effect of more iterations:** Doubling iterations from 400 → 800 roughly doubles the valid count at all temperatures (except for $\tau=0$), and slightly narrows the gap between temperatures — all runs begin to cover a larger fraction of the tree, diluting the temperature effect.

**Experiment 3 — 10 000 iterations (`results/experiment-3/`):** Running GBFSGS for 10 000 iterations at the default temperature yields no new valid molecules after iteration 177. The LLM tree is exhausted: every reachable leaf within the top-$k$ branching factor has been visited and scored, leaving no unexpanded node that the $c$-score can route toward.

### Tree visualisations (400 iterations)

The prefix trees below make the temperature effect immediately visible. Each grey box is a shared SMILES prefix; green leaves are valid molecules.

**$\tau = 0.0$ (pure argmax)** — the search locks onto a single deep branch. All valid discovered molecules share the long common prefix `CCC(=NCC(=S)Nc1ccc(C)cc1`:

![Tree at τ=0.0](graphs/iteration400-temp0.0.png)

**$\tau = 0.3$** — the common prefix shrinks to just `CCC`, and the tree fans out into many independent branches:

![Tree at τ=0.3](graphs/iteration400-temp0.3.png)

**$\tau = 0.6$** — similar observations to $\tau = 0.3$

![Tree at τ=0.6](graphs/iteration400-temp0.6.png)

The graphs for other temperatures are available in graphs/

## Conclusion

Temperature-scaled traversal is a simple but effective modification to GBFSGS for constrained molecular generation. Injecting $\tau$ at every routing junction breaks the greedy lock-in that pure argmax suffers from, enabling the search to cover structurally diverse regions of chemical space without sacrificing the $O(k)$ memory efficiency of the original algorithm.

The experiments confirm a clear three-regime behaviour:

- **$\tau \to 0$ (argmax):** fast initial convergence to a narrow cluster of molecules, then near-complete stagnation as the algorithm is forced to exhaustively demote dead-end branches before backtracking.
- **$\tau \approx 0.3$–$0.6$ (moderate):** the best balance — the search escapes local maxima early enough to find the largest number of valid, chemically diverse molecules within a fixed iteration budget.
- **$\tau > 1.2$ (high exploration):** good structural diversity but diminishing yield, as sampling becomes closer to uniform and most visited sequences are too improbable to satisfy the hard constraints.

A fundamental bottleneck remains: because the base rate of grammatically valid SMILES is extremely low (~$10^{-4}$), unexplored leaves always carry an optimistic $c$-score of 1, making it slow to prune bad branches regardless of temperature. This suggests that significant imporvement could be made by predicting a tighter prior estimates for unexplored nodes.

## Repository Structure

| File | Purpose |
|---|---|
| `config.py` | Central configuration: constraints, model name, default temperatures and iterations |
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

# Implementation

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

### Configuring constraints

All search parameters and molecular constraints live in **`config.py`** — this is the only file you need to edit before running experiments:

```python
# config.py
CONSTRAINTS = {
    'min_aromatic_rings': 2,
    'min_h_acceptors': 2,
    'min_h_donors': 2,
    'max_h_acceptors': 10,
    'max_h_donors': 5,
    'max_logp': 5,
    'max_molecular_weight': 400,
}
MODEL_NAME          = "entropy/gpt2_zinc_87m"
DEFAULT_TEMPERATURE = 0.7
DEFAULT_ITERATIONS  = 500
DEFAULT_TEMPERATURES = [0.1, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0]  # benchmark sweep
```

Constraint keys follow the convention `min_<property>` / `max_<property>`. Supported properties are `aromatic_rings`, `h_acceptors`, `h_donors`, `logp`, and `molecular_weight`.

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

## Original Paper

**GBFSGS:** Killian Susini, Tristan Cazenave (2026). *Improving Grammar Constraints Generation Alignment by Sampling Highly Probable Playouts.*
