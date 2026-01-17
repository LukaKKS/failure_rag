"""
Distillation Prompt Builder

Memory에서 유사 failure를 검색해 prompt에 주입할 가이드 생성
"""

from typing import List, Dict, Optional


def build_distillation_message(
    similar_failures: List[Dict],
    max_examples: int = 2
) -> str:
    """
    유사한 failure 사례로부터 distillation message 생성.
    
    Args:
        similar_failures: FailureMemory.search() 결과
        max_examples: 최대 포함할 예시 수
    
    Returns:
        Prompt에 주입할 가이드 메시지
    """
    if not similar_failures:
        return ""
    
    # 상위 N개만 사용
    examples = similar_failures[:max_examples]
    
    message_parts = [
        "⚠️ Based on previous similar failures, please be careful of:",
        ""
    ]
    
    for i, failure in enumerate(examples, 1):
        modes = ", ".join(failure.get("failure_modes", []))
        summary = failure.get("failure_summary", "")
        similarity = failure.get("similarity", 0.0)
        
        message_parts.append(f"[Example {i}] (Similarity: {similarity:.2f})")
        message_parts.append(f"  Failure Modes: {modes}")
        message_parts.append(f"  Issue: {summary[:150]}")
        message_parts.append("")
    
    message_parts.append("Please avoid these pitfalls in your answer.")
    
    return "\n".join(message_parts)


def should_use_distillation(
    similar_failures: List[Dict],
    similarity_threshold: float = 0.7
) -> bool:
    """
    Distillation을 사용할지 결정.
    
    유사도가 충분히 높은 failure가 있으면 사용.
    
    Args:
        similar_failures: FailureMemory.search() 결과
        similarity_threshold: 최소 유사도
    
    Returns:
        True if distillation should be used
    """
    if not similar_failures:
        return False
    
    # 가장 유사한 것의 유사도 체크
    max_sim = max(f.get("similarity", 0.0) for f in similar_failures)
    
    return max_sim >= similarity_threshold




