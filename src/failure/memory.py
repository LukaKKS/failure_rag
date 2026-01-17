"""
Failure Memory

Failure 사례를 저장하고 유사 검색 제공
"""

import numpy as np
import pickle
from pathlib import Path
from typing import List, Dict, Optional
from datetime import datetime


class FailureMemory:
    """
    Failure 사례 메모리.
    
    구조:
    - buffer: List[{
        "query": str,
        "failure_modes": List[str],
        "failure_summary": str,
        "risk_score": float,
        "embedding": np.ndarray,
        "timestamp": str
      }]
    - stats: 최근 K개 risk score의 μ/σ
    """
    
    def __init__(
        self,
        max_size: int = 1000,
        save_path: Optional[str] = None
    ):
        """
        Args:
            max_size: 최대 메모리 크기
            save_path: 저장 경로 (자동 저장/로드)
        """
        self.max_size = max_size
        self.save_path = Path(save_path) if save_path else None
        
        self.buffer: List[Dict] = []
        
        # 저장 경로가 있으면 로드 시도
        if self.save_path and self.save_path.exists():
            self.load()
        else:
            print("✅ FailureMemory initialized (empty)")
    
    def add(
        self,
        query: str,
        failure_modes: List[str],
        failure_summary: str,
        risk_score: float,
        embedding: np.ndarray
    ):
        """
        Failure 사례 추가.
        
        Args:
            query: 질문
            failure_modes: failure mode 리스트
            failure_summary: failure 요약
            risk_score: risk score
            embedding: failure summary의 임베딩
        """
        entry = {
            "query": query,
            "failure_modes": failure_modes,
            "failure_summary": failure_summary,
            "risk_score": risk_score,
            "embedding": embedding,
            "timestamp": datetime.now().isoformat()
        }
        
        self.buffer.append(entry)
        
        # 최대 크기 초과 시 오래된 것 제거 (FIFO)
        if len(self.buffer) > self.max_size:
            self.buffer.pop(0)
        
        # 자동 저장
        if self.save_path:
            self.save()
    
    def search(self, query_embedding: np.ndarray, top_k: int = 3) -> List[Dict]:
        """
        유사한 failure 사례 검색 (cosine similarity).
        
        Args:
            query_embedding: 현재 failure summary의 임베딩
            top_k: 반환할 사례 수
        
        Returns:
            유사한 failure 사례 리스트 (similarity 포함)
        """
        if not self.buffer:
            return []
        
        # 모든 임베딩 추출
        embeddings = np.array([entry["embedding"] for entry in self.buffer])
        
        # Cosine similarity 계산
        query_embedding = query_embedding / (np.linalg.norm(query_embedding) + 1e-8)
        similarities = embeddings @ query_embedding
        
        # Top-k 인덱스
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        # 결과 구성
        results = []
        for idx in top_indices:
            entry = self.buffer[int(idx)].copy()
            entry["similarity"] = float(similarities[idx])
            results.append(entry)
        
        return results
    
    def get_stats(self) -> Dict:
        """
        최근 failure 통계 반환.
        
        Returns:
            {
                "count": int,
                "mean_risk": float,
                "std_risk": float,
                "common_modes": List[str]
            }
        """
        if not self.buffer:
            return {
                "count": 0,
                "mean_risk": 0.0,
                "std_risk": 0.0,
                "common_modes": []
            }
        
        risk_scores = [entry["risk_score"] for entry in self.buffer]
        
        # 가장 흔한 failure mode
        mode_counts = {}
        for entry in self.buffer:
            for mode in entry["failure_modes"]:
                mode_counts[mode] = mode_counts.get(mode, 0) + 1
        
        common_modes = sorted(mode_counts.items(), key=lambda x: x[1], reverse=True)[:3]
        common_modes = [mode for mode, _ in common_modes]
        
        return {
            "count": len(self.buffer),
            "mean_risk": float(np.mean(risk_scores)),
            "std_risk": float(np.std(risk_scores)),
            "common_modes": common_modes
        }
    
    def save(self):
        """메모리를 파일로 저장."""
        if not self.save_path:
            return
        
        self.save_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(self.save_path, "wb") as f:
            pickle.dump(self.buffer, f)
    
    def load(self):
        """파일에서 메모리 로드."""
        if not self.save_path or not self.save_path.exists():
            return
        
        with open(self.save_path, "rb") as f:
            self.buffer = pickle.load(f)
        
        print(f"✅ FailureMemory loaded: {len(self.buffer)} entries")




