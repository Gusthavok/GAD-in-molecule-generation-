"""
Generate a tree graph from a molecular generation CSV and save it as a PNG.
Uses graphviz (dot layout) for proper node sizing and text fitting.

Usage:
    python generate_tree_graph.py <input.csv> <output.png>
"""
import csv
import ast
import os
import sys

import graphviz


# --- Data loading ---

def load_csv(csv_file: str) -> tuple[list, str | None]:
    constraints_text = None
    marker = '# Target Constraints:'

    with open(csv_file, 'r') as f:
        lines = []
        for line in f:
            if line.startswith('#'):
                if line.startswith(marker):
                    constraints_text = line[len(marker):].strip()
                continue
            lines.append(line)
    return list(csv.DictReader(lines)), constraints_text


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


def color_for_probability(prob: float, min_prob: float, max_prob: float) -> str:
    if max_prob <= min_prob:
        return LEAF_FILL

    t = (prob - min_prob) / (max_prob - min_prob)
    t = max(0.0, min(1.0, t))

    # Low probability -> red, high probability -> green.
    red = (210, 70, 70)
    green = (65, 170, 90)

    r = int(red[0] + (green[0] - red[0]) * t)
    g = int(red[1] + (green[1] - red[1]) * t)
    b = int(red[2] + (green[2] - red[2]) * t)
    return f'#{r:02x}{g:02x}{b:02x}'


def format_constraint_name(name: str) -> str:
    cleaned = name.replace('_', ' ').strip()
    return cleaned.capitalize() if cleaned else name


def constraints_rows(constraints_text: str | None) -> list[tuple[str, str]]:
    if not constraints_text:
        return []

    try:
        parsed = ast.literal_eval(constraints_text)
    except (SyntaxError, ValueError):
        return []

    if not isinstance(parsed, dict):
        return []

    rows = []
    for key, value in parsed.items():
        rows.append((format_constraint_name(str(key)), str(value)))
    return rows


def build_graph(
    nodes: list,
    csv_basename: str,
    aligned_prob_by_smiles: dict,
    constraints_text: str | None,
) -> graphviz.Digraph:
    parent_of = {n['label']: n['parent'] for n in nodes}
    leaf_labels = [n['label'] for n in nodes if n['smiles'] is not None]
    valid_probs = list(aligned_prob_by_smiles.values())
    min_prob = min(valid_probs) if valid_probs else 0.0
    max_prob = max(valid_probs) if valid_probs else 0.0
    constraints = constraints_rows(constraints_text)

    dot = graphviz.Digraph(
        name='molecular_tree',
        comment=csv_basename,
        graph_attr={
            'rankdir': 'TB',
            'splines': 'polyline',
            'outputorder': 'nodesfirst',
            'nodesep': '0.4',
            'ranksep': '0.6',
            'fontname': 'Helvetica',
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
            # Render each character on its own line to make leaf labels vertical.
            display = '\n'.join(label)
        else:
            parent = parent_of.get(label)
            display = label if parent in (None, 'ROOT') else label[len(parent):]

        if is_leaf:
            prob = aligned_prob_by_smiles.get(label)
            fill = LEAF_FILL if prob is None else color_for_probability(prob, min_prob, max_prob)
        else:
            fill = ROOT_FILL if is_root else PREFIX_FILL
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
            # Force edge attachment at parent bottom-center -> child top-center.
            dot.edge(f"{n['parent']}:s", f"{n['label']}:n")

    # Force all molecule leaves to align on the same bottom rank.
    if leaf_labels:
        with dot.subgraph() as leaves_rank:
            leaves_rank.attr(rank='same')
            for leaf in leaf_labels:
                leaves_rank.node(leaf)

    legend_colors = [
        color_for_probability(min_prob + (max_prob - min_prob) * i / 5, min_prob, max_prob)
        for i in range(6)
    ]
    colors_row = ''.join(f'<TD BGCOLOR="{c}"> </TD>' for c in legend_colors)

    constraints_html = ''
    if constraints:
        for key, value in constraints:
            constraints_html += (
                f'<TR><TD ALIGN="LEFT">{key}</TD><TD ALIGN="RIGHT">{value}</TD></TR>'
            )
    else:
        constraints_html = '<TR><TD COLSPAN="2" ALIGN="LEFT">N/A</TD></TR>'

    legend_table = (
        '<<TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0" CELLPADDING="4">'
        '<TR><TD COLSPAN="6"><B>Likelihood (aligned_log_prob)</B></TD></TR>'
        f'<TR>{colors_row}</TR>'
        f'<TR><TD COLSPAN="3">Less likely ({min_prob:.2f})</TD>'
        f'<TD COLSPAN="3">More likely ({max_prob:.2f})</TD></TR>'
        '<TR><TD COLSPAN="6"><B>Target constraints</B></TD></TR>'
        f'<TR><TD COLSPAN="6" CELLPADDING="0"><TABLE BORDER="0" CELLBORDER="0" CELLSPACING="0" CELLPADDING="3">{constraints_html}</TABLE></TD></TR>'
        '</TABLE>>'
    )

    dot.node('__legend__', label=legend_table, shape='plain', fontname='Helvetica')

    # Keep legend in a top corner while preserving ROOT near top-center.
    dot.node(
        '__top_spacer__',
        label='',
        shape='box',
        style='invis',
        width='2.8',
        height='0.1',
        fixedsize='true',
    )
    with dot.subgraph(name='top_row') as top_row:
        top_row.attr(rank='same')
        top_row.node('__top_spacer__')
        top_row.node('ROOT')
        top_row.node('__legend__')

    dot.edge('__top_spacer__', 'ROOT', style='invis', weight='3')
    dot.edge('ROOT', '__legend__', style='invis', weight='3')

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

    data, constraints_text = load_csv(csv_file)
    smiles_list = [row['smiles'] for row in data]
    aligned_prob_by_smiles = {}
    for row in data:
        smiles = row.get('smiles')
        if not smiles:
            continue

        try:
            prob = float(row['aligned_log_prob'])
        except (KeyError, TypeError, ValueError):
            continue

        # Keep the best observed aligned log-probability per sequence.
        previous = aligned_prob_by_smiles.get(smiles)
        if previous is None or prob > previous:
            aligned_prob_by_smiles[smiles] = prob

    trie = build_trie(smiles_list)
    nodes = find_branching_nodes(trie)

    dot = build_graph(
        nodes,
        os.path.basename(csv_file),
        aligned_prob_by_smiles,
        constraints_text,
    )
    dot.render(filename=stem, format=fmt, cleanup=True)
    print(f"✓ Saved: {stem}.{fmt}")


if __name__ == '__main__':
    main()
