"""
Molecular Constraint Evaluator
"""
from typing import Dict
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

# Disable RDKit logging
RDLogger.DisableLog('rdApp.*')


class MolecularConstraintEvaluator:
    """
    Evaluates whether a SMILES string satisfies specified molecular constraints.
    """
    
    def __init__(self, target_constraints: Dict[str, float]):
        """
        Initialize the evaluator with target constraints.
        
        Args:
            target_constraints: Dictionary mapping constraint names to target values.
                Examples: {'min_aromatic_rings': 2, 'min_h_acceptors': 3}
        """
        self.target_constraints = target_constraints
    
    def evaluate(self, smiles: str) -> float:
        """
        Evaluate whether a SMILES string satisfies all target constraints.
        
        Args:
            smiles: SMILES string representation of a molecule.
        
        Returns:
            1.0 if the molecule passes all constraints, 0.0 otherwise.
        """
        # Attempt to parse the SMILES string
        mol = Chem.MolFromSmiles(smiles)
        
        # Return 0.0 if parsing fails
        if mol is None:
            return 0.0
        
        # Check each constraint
        for constraint_name, target_value in self.target_constraints.items():
            if not self._check_constraint(mol, constraint_name, target_value):
                return 0.0
        
        # All constraints passed
        return 1.0
    
    def _check_constraint(self, mol: Chem.Mol, constraint_name: str, target_value: float) -> bool:
        """
        Check if a molecule satisfies a specific constraint.
        
        Args:
            mol: RDKit Mol object.
            constraint_name: Name of the constraint to check.
            target_value: Target value for the constraint.
        
        Returns:
            True if the constraint is satisfied, False otherwise.
        """
        # Map constraint names to RDKit descriptor functions
        if constraint_name == 'min_aromatic_rings':
            actual_value = Descriptors.NumAromaticRings(mol)
            return actual_value >= target_value
        
        elif constraint_name == 'min_h_acceptors':
            actual_value = Descriptors.NumHAcceptors(mol)
            return actual_value >= target_value
        
        elif constraint_name == 'max_h_acceptors':
            actual_value = Descriptors.NumHAcceptors(mol)
            return actual_value <= target_value
        
        elif constraint_name == 'min_h_donors':
            actual_value = Descriptors.NumHDonors(mol)
            return actual_value >= target_value
        
        elif constraint_name == 'max_h_donors':
            actual_value = Descriptors.NumHDonors(mol)
            return actual_value <= target_value
        
        elif constraint_name == 'min_molecular_weight':
            actual_value = Descriptors.MolWt(mol)
            return actual_value >= target_value
        
        elif constraint_name == 'max_molecular_weight':
            actual_value = Descriptors.MolWt(mol)
            return actual_value <= target_value
        
        elif constraint_name == 'min_logp':
            actual_value = Descriptors.MolLogP(mol)
            return actual_value >= target_value
        
        elif constraint_name == 'max_logp':
            actual_value = Descriptors.MolLogP(mol)
            return actual_value <= target_value
        
        # Unknown constraint defaults to passing
        return True
    
    def get_molecular_properties(self, smiles: str) -> Dict[str, float]:
        """
        Extract all molecular properties for a given SMILES string.
        
        Args:
            smiles: SMILES string representation of a molecule.
        
        Returns:
            Dictionary mapping property names to their values.
            Returns None values if parsing fails.
        """
        mol = Chem.MolFromSmiles(smiles)
        
        if mol is None:
            return {
                'aromatic_rings': None,
                'h_acceptors': None,
                'h_donors': None,
                'molecular_weight': None,
                'logp': None,
                'valid_molecule': False
            }
        
        return {
            'aromatic_rings': Descriptors.NumAromaticRings(mol),
            'h_acceptors': Descriptors.NumHAcceptors(mol),
            'h_donors': Descriptors.NumHDonors(mol),
            'molecular_weight': Descriptors.MolWt(mol),
            'logp': Descriptors.MolLogP(mol),
            'valid_molecule': True
        }
