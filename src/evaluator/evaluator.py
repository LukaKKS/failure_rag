"""
Evaluator: Risk Signal 계산 및 Trigger 결정

항상 실행되며, risk_signals와 trigger 여부를 반환
"""

from typing import Dict, Tuple
from .heuristics import compute_risk_signals
from .trigger import AdaptiveTrigger


class Evaluator:
    """
    답변 품질을 평가하고 failure analysis trigger를 결정.
    """
    
    def __init__(
        self,
        alpha: float = 0.4,
        beta: float = 0.3,
        gamma: float = 0.3,
        m: float = 1.0,
        history_size: int = 100
    ):
        """
        Args:
            alpha, beta, gamma: risk_score 가중치
            m: adaptive threshold의 표준편차 multiplier
            history_size: risk history 크기
        """
        self.trigger = AdaptiveTrigger(
            alpha=alpha,
            beta=beta,
            gamma=gamma,
            m=m,
            history_size=history_size
        )
    
    def evaluate(
        self,
        query: str,
        docs: list,
        answer: str,
        reasoning: str
    ) -> Tuple[Dict, bool, float, float]:
        """
        답변을 평가하고 failure analysis 필요 여부 결정.
        
        Args:
            query: 질문
            docs: 검색된 문서
            answer: 생성된 답변
            reasoning: 생성된 reasoning
        
        Returns:
            (risk_signals, should_trigger, risk_score, threshold)
        """
        # 1. Risk signals 계산 (휴리스틱)
        risk_signals = compute_risk_signals(query, docs, answer, reasoning)
        
        # 2. Trigger 결정
        should_trigger, risk_score, threshold = self.trigger.should_analyze_failure(risk_signals)
        
        # 3. Risk signals에 risk_score 추가
        risk_signals["risk_score"] = risk_score
        risk_signals["threshold"] = threshold
        
        return risk_signals, should_trigger, risk_score, threshold




