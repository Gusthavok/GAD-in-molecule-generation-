"""
LLM Interface for molecular generation using Hugging Face transformers.
"""
from typing import List, Dict
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class LLMInterface:
    """
    Wraps a Hugging Face causal language model to provide token probabilities
    and greedy rollouts for molecular generation search.
    """
    
    def __init__(self, model_name: str = "entropy/gpt2_zinc_87m"):
        """
        Initialize the LLM interface with a pretrained model.
        
        Args:
            model_name: Name or path of the Hugging Face model to load.
        """
        # Load tokenizer and model
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name)
        
        # Set device (GPU if available, else CPU)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        
        # Set model to evaluation mode
        self.model.eval()
    
    def get_next_token_probabilities(
        self, 
        input_ids: List[int], 
        top_k: int = 10
    ) -> Dict[int, float]:
        """
        Get the probability distribution over the top-k next tokens.
        
        Args:
            input_ids: List of token IDs representing the current sequence.
            top_k: Number of top tokens to return probabilities for.
        
        Returns:
            Dictionary mapping token_id to probability p_theta.
        """
        # Convert input_ids to tensor and move to device
        input_tensor = torch.tensor([input_ids], dtype=torch.long, device=self.device)
        
        with torch.no_grad():
            # Run forward pass
            outputs = self.model(input_tensor)
            logits = outputs.logits
            
            # Extract logits for the last token in the sequence
            last_token_logits = logits[0, -1, :]
            
            # Get top-k logits and their token IDs
            top_k_logits, top_k_indices = torch.topk(last_token_logits, top_k)
            
            # Apply softmax to get normalized probabilities
            top_k_probs = torch.softmax(top_k_logits, dim=0)
            
            # Build dictionary mapping token_id to probability
            result = {
                int(top_k_indices[i]): float(top_k_probs[i])
                for i in range(top_k)
            }
            
            return result
    
    def greedy_rollout(
        self, 
        input_ids: List[int], 
        max_new_tokens: int = 100
    ) -> str:
        """
        Perform a greedy (deterministic) rollout from the current sequence.
        
        Args:
            input_ids: List of token IDs representing the current sequence.
            max_new_tokens: Maximum number of new tokens to generate.
        
        Returns:
            The generated SMILES string.
        """
        # Convert input_ids to tensor and move to device
        input_tensor = torch.tensor([input_ids], dtype=torch.long, device=self.device)
        
        with torch.no_grad():
            # Generate sequence greedily
            generated_ids = self.model.generate(
                input_tensor,
                do_sample=False,  # Greedy generation
                max_new_tokens=max_new_tokens,
                pad_token_id=self.tokenizer.eos_token_id
            )
            
            # Decode to string, skipping special tokens
            generated_text = self.tokenizer.decode(
                generated_ids[0], 
                skip_special_tokens=True
            )
            
            # Strip whitespace and return
            return generated_text.strip()
    
    def compute_sequence_log_prob(self, sequence: str) -> float:
        """
        Compute the exact raw LLM log-probability of a sequence for post-analysis.
        
        Args:
            sequence: The SMILES string or text sequence to evaluate.
        
        Returns:
            The total log-probability of the sequence.
        """
        # Tokenize the sequence into input_ids tensor
        input_ids = self.tokenizer.encode(sequence, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            # Run forward pass
            outputs = self.model(input_ids)
            logits = outputs.logits
            
            # Extract logits (all steps except the last)
            logits = logits[0, :-1, :]
            
            # Extract target token IDs (all tokens except the first)
            target_ids = input_ids[0, 1:]
            
            # Compute log-softmax on the logits
            log_probs = torch.nn.functional.log_softmax(logits, dim=-1)
            
            # Gather the log-probabilities of the actual target_ids
            # log_probs: [seq_len-1, vocab_size]
            # target_ids: [seq_len-1]
            # We need to gather along dim=1 (vocab dimension)
            gathered_log_probs = log_probs.gather(
                dim=1, 
                index=target_ids.unsqueeze(1)
            ).squeeze(1)
            
            # Sum them up and return the scalar float value
            total_log_prob = gathered_log_probs.sum().item()
            
            return total_log_prob
