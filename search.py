"""
GBFSGS Search Algorithm Implementation
"""
import random
from typing import List, Tuple
from tqdm import tqdm
from gbfsgs_tree import GBFSGSNode
from llm_interface import LLMInterface
from evaluator import MolecularConstraintEvaluator


class GBFSGSSearch:
    """
    Greedy Best-First Search with Grammar-based Scoring for molecular generation.
    """
    
    def __init__(self, llm: LLMInterface, evaluator: MolecularConstraintEvaluator):
        """
        Initialize the GBFSGS search algorithm.
        
        Args:
            llm: LLM interface for generating tokens and rollouts.
            evaluator: Molecular constraint evaluator for scoring SMILES strings.
        """
        self.llm = llm
        self.evaluator = evaluator
    
    def _select_best_leaf(self, root: GBFSGSNode, temperature: float = 1.0) -> tuple[GBFSGSNode, float]:
        """
        Select an unexpanded leaf node via temperature-scaled stochastic traversal.

        Args:
            root: The root node of the search tree.
            temperature: Softmax temperature; lower values are greedier.

        Returns:
            Tuple of (selected leaf node, accumulated sequence p_theta).
        """
        current_node = root
        current_seq_p_theta = 1.0

        while current_node.is_expanded and len(current_node.children) > 0:
            children_list = list(current_node.children.values())

            if temperature < 1e-3:
                # Near-zero temperature: pure argmax to avoid overflow
                best_child = max(
                    children_list,
                    key=lambda c: c.p_theta * c.c_score if c.c_score > 0.0 else 0.0
                )
                if best_child.c_score == 0.0:
                    # All paths are dead ends
                    break
            else:
                weights = []
                for child in children_list:
                    if child.c_score == 0.0:
                        weights.append(0.0)
                    else:
                        base_score = child.p_theta * child.c_score
                        weights.append(base_score ** (1.0 / temperature))

                if sum(weights) == 0:
                    # All paths are dead ends; return current node so it can be pruned
                    break

                best_child = random.choices(population=children_list, weights=weights, k=1)[0]

            current_seq_p_theta *= best_child.p_theta
            current_node = best_child

        return current_node, current_seq_p_theta
    
    def _backpropagate(self, node: GBFSGSNode) -> None:
        """
        Backpropagate c_scores up the tree from the given node to the root.
        
        Args:
            node: The node to start backpropagation from.
        """
        while node is not None:
            node.update_c_score()
            node = node.parent
    
    def search(
        self,
        initial_prompt: str = "C",
        num_iterations: int = 50,
        top_k: int = 5,
        temperature: float = 0.7
    ) -> tuple:
        """
        Execute the GBFSGS search algorithm to find valid molecules.
        
        Args:
            initial_prompt: The initial SMILES prefix to start from.
            num_iterations: Number of search iterations to perform.
            top_k: Number of top-k tokens to consider at each expansion.
        
        Returns:
            Tuple of (set of valid SMILES strings, root node of the search tree).
        """
        # Encode the initial prompt
        base_input_ids = self.llm.tokenizer.encode(initial_prompt)
        
        # Create the root node using the last token
        root = GBFSGSNode(token_id=base_input_ids[-1], parent=None, p_theta=1.0)
        
        # Track valid SMILES found
        valid_smiles = set()
        
        # Main search loop
        for iteration in tqdm(range(num_iterations), desc="Search", unit="iter"):
            # Select the best leaf node via stochastic traversal
            leaf_node, _ = self._select_best_leaf(root, temperature=temperature)
            
            # Reconstruct the prefix sequence
            prefix_ids = base_input_ids[:-1] + leaf_node.get_sequence_ids()
            
            # The model's max position embeddings is 256. Prevent CUDA out-of-bounds.
            if len(prefix_ids) >= 200:
                leaf_node.is_expanded = True
                leaf_node.c_score = 0.0  # Mathematically kill this runaway branch
                self._backpropagate(leaf_node)
                continue
            
            # Get next token probabilities
            probs = self.llm.get_next_token_probabilities(prefix_ids, top_k=top_k)
            
            # Mark this leaf as expanded
            leaf_node.is_expanded = True
            
            # Expand the leaf by creating children
            for token_id, p_theta in probs.items():
                child_node = GBFSGSNode(
                    token_id=token_id,
                    parent=leaf_node,
                    p_theta=p_theta
                )
                leaf_node.children[token_id] = child_node
            
            # Find the greedy child (highest p_theta)
            greedy_child = max(
                leaf_node.children.values(),
                key=lambda child: child.p_theta
            )
            
            # Create the sequence for rollout
            greedy_prefix_ids = prefix_ids + [greedy_child.token_id]
            
            # Execute greedy rollout
            smiles_str = self.llm.greedy_rollout(greedy_prefix_ids)
            
            # Evaluate the generated SMILES
            eval_score = self.evaluator.evaluate(smiles_str)
            
            # Check if valid molecule found
            if eval_score == 1.0:
                if smiles_str not in valid_smiles:
                    valid_smiles.add(smiles_str)
                    print(f"✓ Iteration {iteration + 1}: Found new valid SMILES: {smiles_str}")
            
            # Set the c_score for the greedy child
            greedy_child.c_score = eval_score
            
            # Backpropagate the scores up the tree
            self._backpropagate(leaf_node)
        
        return valid_smiles, root
