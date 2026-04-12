"""
Generate a tree graph from a molecular generation CSV and save it as a PNG.
Uses graphviz (dot layout) for proper node sizing and text fitting.

Usage:
    python generate_tree_graph.py <input.csv> <output.png>
"""
import csv
import os
import sys

import graphviz


# --- Data loading ---

def load_csv(csv_file: str) -> list:
    with open(csv_file, 'r') as f:
        lines = [line for line in f if not line.startswith('#')]
    return list(csv.DictReader(lines))


# --- Trie building ---

def build_trie(smiles_list: list) -> dict:
    trie = {}
    for smiles in smiles_list:
        node = trie
        for char in smiles:
            node = node.setdefault(char, {})
        node['__end__'] = smiles
    return trie


def find_branching_nodes(trie: dict) -> list:
    """
    Compress single-child chains into a single prefix node.
    Returns list of {label, parent, smiles}.
    """
    results = [{'label': 'ROOT', 'parent': None, 'smiles': None}]

    def walk(node, current_prefix, parent_label):
        children = {k: v for k, v in node.items() if k != '__end__'}
        smiles = node.get('__end__')

        if len(children) == 1 and smiles is None:
            char, child = next(iter(children.items()))
            walk(child, current_prefix + char, parent_label)
            return

        label = current_prefix if current_prefix else 'ROOT'
        if label != 'ROOT':
            results.append({'label': label, 'parent': parent_label, 'smiles': smiles})

        for char, child in sorted(children.items()):
            walk(child, current_prefix + char, label)

    walk(trie, '', 'ROOT')
    return results


# --- Graph rendering ---

LEAF_FILL  = '#85c1a3'   # uniform green for all molecule leaves
PREFIX_FILL = '#eeeeee'  # light grey for prefix/branching nodes
ROOT_FILL   = '#dddddd'

def build_graph(nodes: list, csv_basename: str) -> graphviz.Digraph:
    parent_of = {n['label']: n['parent'] for n in nodes}

    dot = graphviz.Digraph(
        name='molecular_tree',
        comment=csv_basename,
        graph_attr={
            'rankdir': 'TB',
            'splines': 'ortho',
            'nodesep': '0.4',
            'ranksep': '0.6',
            'fontname': 'Helvetica',
            'label': f'Molecular Generation Tree\n{csv_basename}',
            'labelloc': 't',
            'fontsize': '16',
        },
        node_attr={
            'fontname': 'Courier',
            'fontsize': '11',
            'style': 'filled,rounded',
            'shape': 'box',
            'margin': '0.12,0.06',
        },
        edge_attr={
            'color': '#aaaaaa',
            'arrowsize': '0.6',
        },
    )

    for n in nodes:
        label = n['label']
        is_leaf = n['smiles'] is not None
        is_root = label == 'ROOT'

        # Display text: leaves show full SMILES, prefix nodes show delta only
        if is_root:
            display = 'ROOT'
        elif is_leaf:
            display = label  # full SMILES
        else:
            parent = parent_of.get(label)
            display = label if parent in (None, 'ROOT') else label[len(parent):]

        fill = LEAF_FILL if is_leaf else (ROOT_FILL if is_root else PREFIX_FILL)
        color = '#1a5c34' if is_leaf else '#555555'
        penwidth = '1.5' if is_leaf else '0.8'
        fontsize = '10' if is_leaf else ('12' if is_root else '11')

        dot.node(
            label,          # unique id = full prefix/smiles string
            label=display,
            fillcolor=fill,
            color=color,
            penwidth=penwidth,
            fontsize=fontsize,
        )

    for n in nodes:
        if n['parent'] is not None:
            dot.edge(n['parent'], n['label'])

    return dot


# --- Entry point ---

def main():
    if len(sys.argv) < 3:
        print("Usage: python generate_tree_graph.py <input.csv> <output.png>")
        sys.exit(1)

    csv_file, output_file = sys.argv[1], sys.argv[2]
    os.makedirs(os.path.dirname(output_file) or '.', exist_ok=True)

    # graphviz renders to <stem>.<fmt>; strip extension for the output path
    stem, fmt = os.path.splitext(output_file)
    fmt = fmt.lstrip('.') or 'png'

    data = load_csv(csv_file)
    smiles_list = [row['smiles'] for row in data]

    trie = build_trie(smiles_list)
    nodes = find_branching_nodes(trie)

    dot = build_graph(nodes, os.path.basename(csv_file))
    dot.render(filename=stem, format=fmt, cleanup=True)
    print(f"✓ Saved: {stem}.{fmt}")


if __name__ == '__main__':
    main()
