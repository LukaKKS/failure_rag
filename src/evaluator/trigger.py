"""
Adaptive Trigger 계산

risk_score 기반으로 failure analysis 실행 여부 결정
"""

from typing import Dict, List
import numpy as np


class AdaptiveTrigger:
    """
    Adaptive threshold 기반 trigger.
    
    최근 K개 risk score의 평균/표준편차로 τ_fail 계산:
    τ_fail = μ + m·σ
    
    risk_score >= τ_fail이면 failure analysis 실행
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
            alpha: confidence 가중치
            beta: consistency 가중치
            gamma: doc_conflict 가중치
            m: 표준편차 multiplier (유일 하이퍼파라미터)
            history_size: 최근 몇 개의 risk score를 추적할지
        """
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.m = m
        self.history_size = history_size
        
        # Risk score history
        self.risk_history: List[float] = []
    
    def compute_risk_score(self, risk_signals: Dict[str, float]) -> float:
        """
        Risk signals → single risk score.
        
        risk = α(1-conf) + β(1-consistency) + γ(doc_conflict)
        
        Returns:
            0.0 ~ 1.0 (높을수록 위험)
        """
        conf = risk_signals.get("confidence", 0.5)
        consistency = risk_signals.get("consistency", 0.5)
        conflict = risk_signals.get("doc_conflict", 0.0)
        
        risk = (
            self.alpha * (1 - conf) +
            self.beta * (1 - consistency) +
            self.gamma * conflict
        )
        
        return float(np.clip(risk, 0.0, 1.0))
    
    def compute_threshold(self) -> float:
        """
        Adaptive threshold 계산: τ_fail = μ + m·σ
        
        Returns:
            threshold 값
        """
        if len(self.risk_history) < 10:
            # 초기에는 고정 threshold
            return 0.6
        
        mu = np.mean(self.risk_history)
        sigma = np.std(self.risk_history)
        
        tau_fail = mu + self.m * sigma
        
        # Clipping
        tau_fail = float(np.clip(tau_fail, 0.3, 0.9))
        
        return tau_fail
    
    def should_analyze_failure(self, risk_signals: Dict[str, float]) -> tuple[bool, float, float]:
        """
        Failure analysis를 실행해야 하는지 결정.
        
        Args:
            risk_signals: heuristics에서 계산된 signals
        
        Returns:
            (should_trigger, risk_score, threshold)
        """
        risk_score = self.compute_risk_score(risk_signals)
        threshold = self.compute_threshold()
        
        # History 업데이트
        self.risk_history.append(risk_score)
        if len(self.risk_history) > self.history_size:
            self.risk_history.pop(0)
        
        should_trigger = risk_score >= threshold
        
        return should_trigger, risk_score, threshold




