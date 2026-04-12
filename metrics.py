"""
Diversity metrics for a set of generated SMILES.

  tanimoto_diversity  - mean pairwise Tanimoto similarity (Morgan fps)
  dlca_diversity      - mean pairwise D_LCA distance in the SMILES trie
                        D_LCA(A,B) = len(A) + len(B) - 2*len(LCP(A,B))

Both functions sample randomly when the number of pairs exceeds `max_pairs`
and report an uncertainty estimate (±std over sampled pairs).
"""
import math
import random
from itertools import combinations


# ---------------------------------------------------------------------------
# Tanimoto similarity
# ---------------------------------------------------------------------------

def tanimoto_diversity(smiles_list: list[str],
                       max_pairs: int = 5000,
                       seed: int = 42) -> dict:
    """
    Compute mean pairwise Tanimoto similarity over Morgan fingerprints.

    Returns a dict with keys:
        mean, std, q25, median, q75, n_pairs, sampled (bool)
    Returns None if fewer than 2 valid molecules.
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem, DataStructs

    fps = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            fps.append(AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048))

    if len(fps) < 2:
        # Worst case: maximum similarity (= zero diversity)
        return {'mean': 1.0, 'std': 0.0, 'q25': 1.0, 'median': 1.0, 'q75': 1.0,
                'n_pairs': 0, 'sampled': False}

    all_pairs = list(combinations(range(len(fps)), 2))
    sampled = len(all_pairs) > max_pairs

    rng = random.Random(seed)
    pairs = rng.sample(all_pairs, max_pairs) if sampled else all_pairs

    sims = [DataStructs.TanimotoSimilarity(fps[i], fps[j]) for i, j in pairs]
    return _stats(sims, sampled)


# ---------------------------------------------------------------------------
# D_LCA distance
# ---------------------------------------------------------------------------

def _lcp_len(a: str, b: str) -> int:
    """Length of the longest common prefix of two strings."""
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


def dlca_diversity(smiles_list: list[str],
                   max_pairs: int = 5000,
                   seed: int = 42) -> dict:
    """
    Compute mean pairwise D_LCA distance.

    D_LCA(A, B) = len(A) + len(B) - 2 * len(LCP(A, B))
    This is the sum of trie-edge distances from each molecule to their
    lowest common ancestor in the SMILES trie.

    Returns a dict with keys:
        mean, std, q25, median, q75, n_pairs, sampled (bool)
    Returns None if fewer than 2 molecules.
    """
    mols = [s for s in smiles_list if s]
    if len(mols) < 2:
        # Worst case: zero distance (= zero diversity)
        return {'mean': 0.0, 'std': 0.0, 'q25': 0.0, 'median': 0.0, 'q75': 0.0,
                'n_pairs': 0, 'sampled': False}

    all_pairs = list(combinations(range(len(mols)), 2))
    sampled = len(all_pairs) > max_pairs

    rng = random.Random(seed)
    pairs = rng.sample(all_pairs, max_pairs) if sampled else all_pairs

    dists = [
        len(mols[i]) + len(mols[j]) - 2 * _lcp_len(mols[i], mols[j])
        for i, j in pairs
    ]
    return _stats(dists, sampled)


# ---------------------------------------------------------------------------
# Shared stats helper
# ---------------------------------------------------------------------------

def _stats(values: list, sampled: bool) -> dict:
    n = len(values)
    mean = sum(values) / n
    variance = sum((x - mean) ** 2 for x in values) / n
    std = math.sqrt(variance)
    sorted_v = sorted(values)
    q25    = sorted_v[int(0.25 * n)]
    median = sorted_v[int(0.50 * n)]
    q75    = sorted_v[int(0.75 * n)]
    return {
        'mean': mean,
        'std': std,
        'q25': q25,
        'median': median,
        'q75': q75,
        'n_pairs': n,
        'sampled': sampled,
    }


def print_metrics(smiles_list: list[str], label: str = "") -> dict:
    """Compute and pretty-print both metrics. Returns {'tanimoto': ..., 'dlca': ...}."""
    header = f"--- Diversity Metrics{' (' + label + ')' if label else ''} ---"
    print(header)

    tan = tanimoto_diversity(smiles_list)
    dlca = dlca_diversity(smiles_list)

    def fmt(d, name):
        if d['n_pairs'] == 0:
            tag = " [worst-case, < 2 molecules]"
        elif d['sampled']:
            tag = " [estimated]"
        else:
            tag = f" [{d['n_pairs']} pairs]"
        print(f"  {name}{tag}")
        print(f"    mean ± std : {d['mean']:.4f} ± {d['std']:.4f}")
        print(f"    Q25 / med / Q75 : {d['q25']:.4f} / {d['median']:.4f} / {d['q75']:.4f}")

    fmt(tan,  "Tanimoto similarity (lower = more diverse)")
    fmt(dlca, "D_LCA distance      (higher = more diverse)")

    return {'tanimoto': tan, 'dlca': dlca}
