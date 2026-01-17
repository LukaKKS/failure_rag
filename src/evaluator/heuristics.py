"""
Heuristic 기반 Risk Signal 계산

confidence, consistency, doc_conflict 등
"""

import re
from typing import List, Dict


def compute_confidence(answer: str, reasoning: str) -> float:
    """
    답변의 confidence 추정 (휴리스틱).
    
    낮은 confidence 신호:
    - "I don't know", "not sure", "unclear" 등 포함
    - 답변이 너무 짧음
    - Reasoning이 부족함
    
    Returns:
        0.0 ~ 1.0 (높을수록 confident)
    """
    low_conf_patterns = [
        r"i don't know",
        r"not sure",
        r"unclear",
        r"cannot (determine|find|answer)",
        r"insufficient",
        r"no information"
    ]
    
    # 소문자 변환
    text = (answer + " " + reasoning).lower()
    
    # 패턴 매칭
    for pattern in low_conf_patterns:
        if re.search(pattern, text):
            return 0.3  # 낮은 confidence
    
    # 길이 기반
    if len(answer) < 10:
        return 0.5
    
    if len(reasoning) < 20:
        return 0.6
    
    # 기본값: 높은 confidence
    return 0.9


def compute_consistency(docs: List[Dict], answer: str) -> float:
    """
    답변과 문서 간 consistency 추정.
    
    간단한 방법: 답변의 주요 단어가 문서에 얼마나 나타나는지
    
    Returns:
        0.0 ~ 1.0 (높을수록 consistent)
    """
    if not docs or not answer:
        return 0.5
    
    # 답변에서 의미있는 단어 추출 (간단한 tokenize)
    answer_words = set(re.findall(r'\b\w{4,}\b', answer.lower()))
    
    if not answer_words:
        return 0.5
    
    # 문서 텍스트 결합
    doc_text = " ".join([doc.get("text", "") for doc in docs[:5]]).lower()
    
    # 겹치는 단어 비율
    matched = sum(1 for word in answer_words if word in doc_text)
    consistency = matched / len(answer_words)
    
    return consistency


def compute_doc_conflict(docs: List[Dict]) -> float:
    """
    문서 간 충돌 정도 추정.
    
    간단한 방법: 상위 문서들의 점수 분산이 크면 충돌 가능성
    
    Returns:
        0.0 ~ 1.0 (높을수록 충돌 가능성)
    """
    if len(docs) < 2:
        return 0.0
    
    scores = [doc.get("score", 0.0) for doc in docs[:5]]
    
    if not scores:
        return 0.0
    
    # 점수 분산 (간단한 추정)
    mean_score = sum(scores) / len(scores)
    variance = sum((s - mean_score) ** 2 for s in scores) / len(scores)
    
    # 분산이 크면 충돌 가능성
    # 정규화: variance는 보통 0~0.1 범위
    conflict = min(variance * 10, 1.0)
    
    return conflict


def compute_risk_signals(
    query: str,
    docs: List[Dict],
    answer: str,
    reasoning: str
) -> Dict[str, float]:
    """
    모든 risk signal 계산.
    
    Returns:
        {
            "confidence": float,
            "consistency": float,
            "doc_conflict": float
        }
    """
    return {
        "confidence": compute_confidence(answer, reasoning),
        "consistency": compute_consistency(docs, answer),
        "doc_conflict": compute_doc_conflict(docs)
    }




