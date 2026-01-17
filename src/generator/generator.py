"""
Generator 모듈: LLM 기반 답변 생성 (Distillation 지원)

Answer-centric 방식: query + filtered_docs → single answer
"""

import json
from typing import List, Dict, Optional
from .llm_client import generate
from .prompts import build_generation_prompt


class Generator:
    """문서 기반 답변 생성기 (Distillation 지원)."""
    
    def __init__(
        self,
        max_context_length: int = 2000,
        max_tokens: int = 256,
        temperature: float = 0.7,
        model: str = "gpt-3.5-turbo"
    ):
        """
        Args:
            max_context_length: 컨텍스트 최대 문자 수
            max_tokens: LLM 생성 최대 토큰 수
            temperature: 샘플링 온도
            model: LLM 모델 이름
        """
        self.max_context_length = max_context_length
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.model = model
    
    def parse_response(self, response: str) -> Dict[str, str]:
        """
        LLM 응답을 파싱합니다.
        
        Args:
            response: LLM 응답 텍스트
        
        Returns:
            {"answer": str, "reasoning": str}
        """
        try:
            # JSON 파싱 시도
            result = json.loads(response)
            return {
                "answer": result.get("answer", ""),
                "reasoning": result.get("reasoning", "")
            }
        except json.JSONDecodeError:
            # JSON 파싱 실패 시 전체를 answer로
            return {
                "answer": response.strip(),
                "reasoning": ""
            }
    
    def generate(
        self,
        query: str,
        docs: List[Dict],
        distill_message: Optional[str] = None
    ) -> Dict[str, str]:
        """
        Query와 검색된 문서로부터 답변 생성.
        
        Args:
            query: 사용자 질문
            docs: 검색된 문서 리스트
            distill_message: Distillation 가이드 (optional)
        
        Returns:
            {"answer": str, "reasoning": str}
        """
        # 프롬프트 생성 (distill_message 주입)
        prompt = build_generation_prompt(
            query=query,
            docs=docs,
            distill_message=distill_message,
            max_context_length=self.max_context_length
        )
        
        # LLM 호출
        response = generate(
            prompt=prompt,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            model=self.model
        )
        
        # 응답 파싱
        result = self.parse_response(response)
        
        return result
