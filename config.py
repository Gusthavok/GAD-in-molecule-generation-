"""
Central configuration for GBFSGS molecular generation.

Edit this file to change constraints, model, or default search parameters.
Both single_run.py and benchmark.py read their defaults from here.
"""

# ---------------------------------------------------------------------------
# Molecular constraints
# Keys prefixed with 'min_' are lower bounds; 'max_' are upper bounds.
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

# ---------------------------------------------------------------------------
# LLM settings
# ---------------------------------------------------------------------------
MODEL_NAME = "entropy/gpt2_zinc_87m"
INITIAL_PROMPT = "C"
TOP_K = 5

# ---------------------------------------------------------------------------
# Search defaults (overridable via CLI)
# ---------------------------------------------------------------------------
DEFAULT_TEMPERATURE = 0.7       # single_run.py --temp
DEFAULT_ITERATIONS = 500        # both scripts --iterations

# ---------------------------------------------------------------------------
# Benchmark defaults (overridable via CLI)
# ---------------------------------------------------------------------------
DEFAULT_TEMPERATURES = [0.1, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0]  # benchmark.py --temps
