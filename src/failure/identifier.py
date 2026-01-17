"""
Failure Mode Identifier

LLM 또는 규칙 기반으로 failure mode 분류
"""

import json
from typing import Dict, List
from generator.llm_client import generate
from generator.prompts import build_failure_analysis_prompt


class FailureIdentifier:
    """
    Failure mode를 식별하고 분류.
    
    LLM 기반 또는 규칙 기반 (하이브리드 가능)
    """
    
    def __init__(
        self,
        mode: str = "llm",  # "llm" or "rule" or "hybrid"
        model: str = "gpt-3.5-turbo",
        max_tokens: int = 256
    ):
        """
        Args:
            mode: "llm", "rule", "hybrid"
            model: LLM 모델 (mode="llm"일 때)
            max_tokens: LLM 최대 토큰
        """
        self.mode = mode
        self.model = model
        self.max_tokens = max_tokens
    
    def identify_llm(
        self,
        query: str,
        docs: List[Dict],
        answer: str,
        reasoning: str,
        risk_signals: Dict
    ) -> Dict:
        """
        LLM 기반 failure mode 식별.
        
        Returns:
            {
                "failure_modes": List[str],
                "failure_summary": str,
                "failure_span": str (optional)
            }
        """
        # Failure analysis 프롬프트 생성
        prompt = build_failure_analysis_prompt(
            query, docs, answer, reasoning, risk_signals
        )
        
        # LLM 호출
        response = generate(
            prompt=prompt,
            max_tokens=self.max_tokens,
            temperature=0.3,
            model=self.model
        )
        
        # 응답 파싱
        try:
            result = json.loads(response)
            return {
                "failure_modes": result.get("failure_modes", []),
                "failure_summary": result.get("failure_summary", ""),
                "failure_span": result.get("failure_span", "")
            }
        except json.JSONDecodeError:
            # 파싱 실패 시 기본값
            return {
                "failure_modes": ["unknown"],
                "failure_summary": response[:200],
                "failure_span": ""
            }
    
    def identify_rule(
        self,
        query: str,
        docs: List[Dict],
        answer: str,
        reasoning: str,
        risk_signals: Dict
    ) -> Dict:
        """
        규칙 기반 failure mode 식별.
        
        간단한 휴리스틱:
        - low confidence → ambiguity
        - low consistency → hallucination or retrieval_failure
        - high doc_conflict → doc_conflict
        """
        failure_modes = []
        
        conf = risk_signals.get("confidence", 0.5)
        consistency = risk_signals.get("consistency", 0.5)
        conflict = risk_signals.get("doc_conflict", 0.0)
        
        if conf < 0.5:
            failure_modes.append("ambiguity")
        
        if consistency < 0.5:
            failure_modes.append("hallucination")
        
        if conflict > 0.5:
            failure_modes.append("doc_conflict")
        
        if len(docs) == 0 or (docs and docs[0].get("score", 0) < 0.5):
            failure_modes.append("retrieval_failure")
        
        if not failure_modes:
            failure_modes.append("unknown")
        
        return {
            "failure_modes": failure_modes,
            "failure_summary": f"Rule-based: {', '.join(failure_modes)}",
            "failure_span": ""
        }
    
    def identify(
        self,
        query: str,
        docs: List[Dict],
        answer: str,
        reasoning: str,
        risk_signals: Dict
    ) -> Dict:
        """
        Failure mode 식별 (mode에 따라 LLM or 규칙 선택).
        
        Returns:
            {
                "failure_modes": List[str],
                "failure_summary": str,
                "failure_span": str
            }
        """
        if self.mode == "llm":
            return self.identify_llm(query, docs, answer, reasoning, risk_signals)
        elif self.mode == "rule":
            return self.identify_rule(query, docs, answer, reasoning, risk_signals)
        elif self.mode == "hybrid":
            # 하이브리드: 규칙으로 먼저 체크, 필요시 LLM
            rule_result = self.identify_rule(query, docs, answer, reasoning, risk_signals)
            
            # unknown이면 LLM 호출
            if "unknown" in rule_result["failure_modes"]:
                return self.identify_llm(query, docs, answer, reasoning, risk_signals)
            else:
                return rule_result
        else:
            raise ValueError(f"Unknown mode: {self.mode}")




