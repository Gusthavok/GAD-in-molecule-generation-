"""
GBFSGS Tree Node Implementation
"""
from typing import Optional, Dict, List


class GBFSGSNode:
    """
    Represents a node in the GBFSGS search tree.
    
    Attributes:
        token_id (int): The vocabulary ID of the token.
        parent (GBFSGSNode): Reference to the parent node (None for root).
        children (dict): Dictionary mapping token_id to GBFSGSNode instances.
        p_theta (float): The LLM's transition probability of generating this token from its parent.
        c_score (float): The approximated "expected future grammaticality" score.
    """
    
    def __init__(
        self,
        token_id: int,
        parent: Optional['GBFSGSNode'] = None,
        p_theta: float = 1.0
    ):
        """
        Initialize a GBFSGS tree node.
        
        Args:
            token_id: The vocabulary ID of the token.
            parent: Reference to the parent node (None for root).
            p_theta: The LLM's transition probability (default: 1.0).
        """
        self.token_id = token_id
        self.parent = parent
        self.children: Dict[int, 'GBFSGSNode'] = {}
        self.p_theta = p_theta
        self.c_score = 1.0
        self.is_expanded = False
    
    def get_sequence_ids(self) -> List[int]:
        """
        Traverse up to the root and return the list of token IDs (prefix).
        
        Returns:
            List of token IDs from root to this node.
        """
        sequence = []
        current = self
        
        while current is not None:
            sequence.append(current.token_id)
            current = current.parent
        
        # Reverse to get root-to-current order
        sequence.reverse()
        return sequence
    
    def update_c_score(self) -> None:
        """
        Recalculate c_score as the sum of (child.p_theta * child.c_score) 
        for all children.
        """
        if not self.children:
            # Leaf node keeps its current c_score
            return
        
        self.c_score = sum(
            child.p_theta * child.c_score 
            for child in self.children.values()
        )
