"""
RAG Pipeline: Retrieve → Generate → Evaluate → (Failure) → Distillation

전체 흐름을 오케스트레이션
"""

from typing import Dict, Optional
from retriever.retriever import Retriever
from generator.generator import Generator
from evaluator.evaluator import Evaluator
from failure.identifier import FailureIdentifier
from failure.encoder import FailureEncoder
from failure.memory import FailureMemory
from distillation.prompt_builder import build_distillation_message, should_use_distillation


class RAGPipeline:
    """
    Failure-Aware Multi-Agent RAG 파이프라인.
    
    흐름:
    1. Retrieve: query → top-k docs
    2. (Distillation): memory에서 유사 failure 검색 → prompt 가이드 생성
    3. Generate: query + docs (+ distill) → answer, reasoning
    4. Evaluate: risk_signals + trigger 결정
    5. (Conditional) Failure Analysis: failure modes 식별
    6. (Conditional) Memory Update: failure 인코딩 + 저장
    """
    
    def __init__(
        self,
        index_dir: str,
        memory_path: Optional[str] = None,
        failure_mode: str = "hybrid",  # "llm", "rule", "hybrid"
        generator_model: str = "gpt-3.5-turbo",
        failure_model: str = "gpt-3.5-turbo",
        top_k: int = 5,
        enable_distillation: bool = True
    ):
        """
        Args:
            index_dir: FAISS 인덱스 디렉토리
            memory_path: Failure memory 저장 경로
            failure_mode: Failure identifier 모드
            generator_model: Generator LLM 모델
            failure_model: Failure identifier LLM 모델
            top_k: 검색할 문서 수
            enable_distillation: Distillation 사용 여부
        """
        print("="*80)
        print("RAG Pipeline 초기화 중...")
        print("="*80)
        
        # Components
        self.retriever = Retriever(index_dir)
        self.generator = Generator(model=generator_model)
        self.evaluator = Evaluator()
        self.failure_identifier = FailureIdentifier(mode=failure_mode, model=failure_model)
        self.failure_encoder = FailureEncoder()
        self.failure_memory = FailureMemory(save_path=memory_path)
        
        self.top_k = top_k
        self.enable_distillation = enable_distillation
        
        print("✅ RAG Pipeline 초기화 완료\n")
    
    def run(self, query: str, verbose: bool = True) -> Dict:
        """
        단일 쿼리에 대한 전체 파이프라인 실행.
        
        Args:
            query: 사용자 질문
            verbose: 로그 출력 여부
        
        Returns:
            {
                "query": str,
                "docs": List[Dict],
                "answer": str,
                "reasoning": str,
                "risk_signals": Dict,
                "risk_score": float,
                "threshold": float,
                "triggered": bool,
                "failure_modes": List[str] (if triggered),
                "failure_summary": str (if triggered)
            }
        """
        if verbose:
            print("="*80)
            print(f"Query: {query}")
            print("="*80)
        
        # 1. Retrieve
        if verbose:
            print("\n🔍 STEP 1: Retrieval")
        docs = self.retriever.retrieve(query, self.top_k)
        if verbose:
            print(f"   검색 완료: {len(docs)}개 문서")
        
        # 2. Distillation (optional)
        distill_message = None
        if self.enable_distillation and len(self.failure_memory.buffer) > 0:
            if verbose:
                print("\n🧠 STEP 2: Distillation")
            
            # 현재 쿼리 임베딩
            query_embedding = self.failure_encoder.encode(query)
            
            # 유사 failure 검색
            similar_failures = self.failure_memory.search(query_embedding, top_k=3)
            
            # Distillation 메시지 생성
            if should_use_distillation(similar_failures, similarity_threshold=0.7):
                distill_message = build_distillation_message(similar_failures, max_examples=2)
                if verbose:
                    print(f"   Distillation 적용: {len(similar_failures)}개 유사 사례 발견")
            else:
                if verbose:
                    print("   Distillation 스킵: 유사도 낮음")
        
        # 3. Generate
        if verbose:
            print("\n🤖 STEP 3: Generation")
        result = self.generator.generate(query, docs, distill_message)
        answer = result["answer"]
        reasoning = result["reasoning"]
        if verbose:
            print(f"   생성 완료")
        
        # 4. Evaluate (항상 실행)
        if verbose:
            print("\n📊 STEP 4: Evaluation")
        risk_signals, triggered, risk_score, threshold = self.evaluator.evaluate(
            query, docs, answer, reasoning
        )
        if verbose:
            print(f"   Risk Score: {risk_score:.3f}")
            print(f"   Threshold: {threshold:.3f}")
            print(f"   Triggered: {triggered}")
        
        # 결과 구성
        output = {
            "query": query,
            "docs": docs,
            "answer": answer,
            "reasoning": reasoning,
            "risk_signals": risk_signals,
            "risk_score": risk_score,
            "threshold": threshold,
            "triggered": triggered
        }
        
        # 5. Failure Analysis (trigger ON일 때만)
        if triggered:
            if verbose:
                print("\n⚠️ STEP 5: Failure Analysis (TRIGGERED)")
            
            failure_result = self.failure_identifier.identify(
                query, docs, answer, reasoning, risk_signals
            )
            
            failure_modes = failure_result["failure_modes"]
            failure_summary = failure_result["failure_summary"]
            
            if verbose:
                print(f"   Failure Modes: {', '.join(failure_modes)}")
                print(f"   Summary: {failure_summary[:100]}...")
            
            # 6. Memory Update
            if verbose:
                print("\n💾 STEP 6: Memory Update")
            
            # Failure 인코딩
            failure_embedding = self.failure_encoder.encode(failure_summary)
            
            # Memory에 추가
            self.failure_memory.add(
                query=query,
                failure_modes=failure_modes,
                failure_summary=failure_summary,
                risk_score=risk_score,
                embedding=failure_embedding
            )
            
            if verbose:
                print(f"   Memory 업데이트 완료 (총 {len(self.failure_memory.buffer)}개 사례)")
            
            # 결과에 추가
            output["failure_modes"] = failure_modes
            output["failure_summary"] = failure_summary
        
        if verbose:
            print("\n" + "="*80)
            print("✅ 파이프라인 완료")
            print("="*80)
        
        return output
    
    def get_memory_stats(self) -> Dict:
        """Failure memory 통계 반환."""
        return self.failure_memory.get_stats()




