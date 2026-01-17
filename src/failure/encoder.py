"""
Failure Encoder

Failure summary → embedding (경량 모델 사용)
"""

import numpy as np
from typing import List
from transformers import AutoTokenizer, AutoModel
import torch


class FailureEncoder:
    """
    Failure summary를 임베딩으로 인코딩.
    
    경량 모델 사용 (예: all-MiniLM-L6-v2)
    """
    
    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    ):
        """
        Args:
            model_name: Sentence embedding 모델
        """
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        
        # GPU 사용 가능하면 GPU로
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cpu" and torch.backends.mps.is_available():
            self.device = "mps"
        
        self.model.to(self.device)
        self.model.eval()
        
        print(f"✅ FailureEncoder initialized: {model_name} on {self.device}")
    
    def mean_pooling(self, token_embeddings: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Mean pooling."""
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, 1)
        sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
        return sum_embeddings / sum_mask
    
    def encode(self, text: str) -> np.ndarray:
        """
        텍스트를 임베딩으로 인코딩.
        
        Args:
            text: failure summary 텍스트
        
        Returns:
            embedding vector (numpy array)
        """
        inputs = self.tokenizer(
            text,
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors="pt"
        ).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(**inputs)
        
        embedding = self.mean_pooling(outputs.last_hidden_state, inputs["attention_mask"])
        embedding = embedding.cpu().numpy()[0]
        
        # L2 normalize
        embedding = embedding / (np.linalg.norm(embedding) + 1e-8)
        
        return embedding
    
    def encode_batch(self, texts: List[str]) -> np.ndarray:
        """
        배치 인코딩.
        
        Args:
            texts: failure summary 리스트
        
        Returns:
            embeddings (batch_size, embedding_dim)
        """
        inputs = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors="pt"
        ).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(**inputs)
        
        embeddings = self.mean_pooling(outputs.last_hidden_state, inputs["attention_mask"])
        embeddings = embeddings.cpu().numpy()
        
        # L2 normalize
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        embeddings = embeddings / (norms + 1e-8)
        
        return embeddings




