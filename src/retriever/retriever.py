"""
Retriever 모듈

FAISS 인덱스를 로드하여 query에 대한 top-k 문서를 검색합니다.

사용법:
    from retriever import Retriever
    
    retriever = Retriever(index_dir="./faiss_index")
    docs = retriever.retrieve("Where was Marie Curie born?", top_k=5)
"""

import os
# macOS OpenMP 중복 로딩 이슈 회피
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from pathlib import Path
from typing import List, Dict
import json
import pickle
import numpy as np
import torch
import faiss
from transformers import AutoTokenizer, AutoModel

from .contriever_encode import get_device, MODEL_ID


def mean_pooling(token_embeddings: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Attention mask를 적용한 mean pooling."""
    token_embeddings = token_embeddings.masked_fill(~mask[..., None].bool(), 0.0)
    return token_embeddings.sum(dim=1) / mask.sum(dim=1)[..., None]


def normalize_embeddings(embeddings: np.ndarray) -> np.ndarray:
    """L2 normalize."""
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    return embeddings / (norms + 1e-8)


class Retriever:
    """FAISS 기반 문서 검색기."""
    
    def __init__(self, index_dir: str):
        """
        Args:
            index_dir: FAISS 인덱스가 저장된 디렉토리
        """
        self.index_dir = Path(index_dir)
        
        # FAISS 인덱스 로드
        index_path = self.index_dir / "index.faiss"
        print(f"📂 FAISS 인덱스 로드: {index_path}")
        self.index = faiss.read_index(str(index_path))
        print(f"   문서 수: {self.index.ntotal:,}")
        
        # Docstore 로드 (JSONL 우선, 없으면 PKL fallback)
        docstore_jsonl = self.index_dir / "docstore.jsonl"
        docstore_pkl = self.index_dir / "docstore.pkl"
        self.docstore = {}
        if docstore_jsonl.exists():
            print(f"📂 Docstore 로드: {docstore_jsonl}")
            with open(docstore_jsonl, "r", encoding="utf-8") as f:
                for i, line in enumerate(f):
                    line = line.strip()
                    if not line:
                        continue
                    self.docstore[i] = json.loads(line)
        elif docstore_pkl.exists():
            print(f"📂 Docstore 로드: {docstore_pkl}")
            with open(docstore_pkl, "rb") as f:
                self.docstore = pickle.load(f)
        else:
            raise FileNotFoundError("docstore.jsonl 또는 docstore.pkl을 찾을 수 없습니다.")
        print(f"   문서 수: {len(self.docstore):,}\n")
        
        # 모델 로드
        self.device = get_device()
        print(f"🔧 디바이스: {self.device}")
        print(f"🔧 모델 로드 중: {MODEL_ID}")
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
        self.model = AutoModel.from_pretrained(MODEL_ID).to(self.device)
        self.model.eval()
        print("✅ 모델 로드 완료\n")
    
    def encode_query(self, query: str) -> np.ndarray:
        """Query를 임베딩으로 변환."""
        inputs = self.tokenizer(
            query,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt"
        ).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(**inputs)
        
        embedding = mean_pooling(outputs.last_hidden_state, inputs["attention_mask"])
        embedding = embedding.cpu().numpy().astype(np.float32)
        embedding = normalize_embeddings(embedding)
        
        return embedding
    
    def retrieve(self, query: str, top_k: int = 5) -> List[Dict]:
        """
        Query에 대한 top-k 문서 검색.
        
        Args:
            query: 검색 쿼리
            top_k: 반환할 문서 수
        
        Returns:
            문서 리스트 [{"id", "title", "text", "score"}, ...]
            score는 cosine similarity (높을수록 유사)
        """
        # Query 임베딩
        query_embedding = self.encode_query(query)
        
        # FAISS 검색
        scores, indices = self.index.search(query_embedding, top_k)
        
        # 결과 정리
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:  # 유효하지 않은 인덱스
                continue
            
            doc = self.docstore[int(idx)]
            results.append({
                "doc_index": doc.get("doc_index", int(idx)),
                "id": doc["id"],
                "title": doc["title"],
                "text": doc["text"],
                "score": float(score)
            })
        
        return results


def main():
    """테스트용 메인 함수."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Retriever 테스트")
    parser.add_argument(
        "--index_dir",
        type=str,
        default="./faiss_index",
        help="FAISS 인덱스 디렉토리"
    )
    parser.add_argument(
        "--query",
        type=str,
        default="Where was Marie Curie born?",
        help="테스트 쿼리"
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=5,
        help="검색할 문서 수"
    )
    
    args = parser.parse_args()
    
    # Retriever 초기화
    retriever = Retriever(args.index_dir)
    
    # 검색
    print("="*80)
    print(f"🔍 Query: {args.query}")
    print("="*80)
    print()
    
    docs = retriever.retrieve(args.query, args.top_k)
    
    print(f"📝 검색 결과 (top-{args.top_k}):\n")
    for i, doc in enumerate(docs, 1):
        print(f"[{i}] Score: {doc['score']:.4f}")
        print(f"    Title: {doc['title']}")
        print(f"    Text: {doc['text'][:200]}...")
        print()


if __name__ == "__main__":
    main()

